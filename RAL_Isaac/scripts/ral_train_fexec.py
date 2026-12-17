#!/usr/bin/env python3
"""Candidate-conditioned executable-grasp predictor (F_exec) development trainer.

Labels come only from physical candidate outcomes:
  positive: PHYSICAL_GRASP_SUCCESS (bilateral contact + lift + sustained hold)
  negative: APPROACH_DISPLACED, NO_BILATERAL_CONTACT, LIFT_OR_HOLD_FAILED
Tracking, IK, reset, observation and budget failures are excluded.

Inputs: target point cloud, surrounding-scene point cloud, current SR5 state,
and one candidate grasp expressed relative to the observed object.
This is a development model, not a deployment-ready collision checker.
"""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

POSITIVE_STATUS = "PHYSICAL_GRASP_SUCCESS"
NEGATIVE_STATUSES = {"APPROACH_DISPLACED", "NO_BILATERAL_CONTACT", "LIFT_OR_HOLD_FAILED"}
POINT_OFFSET = np.asarray([0.56, 0.0, 0.0], dtype=np.float32)
POINT_SCALE = 0.25
META_DIM = 54
SCHEMA = "ral_fexec_candidate_v1"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def resolve_path(root, value):
    p = Path(value)
    return p if p.is_absolute() else Path(root) / p


def quat_wxyz_to_matrix(q):
    q = np.asarray(q, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("invalid quaternion")
    w, x, y, z = q / norm
    return np.asarray([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float32)


def rot6d(R):
    R = np.asarray(R, dtype=np.float32).reshape(3, 3)
    return R[:, :2].reshape(6)


def pose_bin(state):
    pose = np.asarray(state["pose_local"], dtype=np.float64)
    q = pose[3:7].copy()
    if q[np.argmax(np.abs(q))] < 0:
        q = -q
    quantized = np.rint(np.r_[pose[:3] / 0.02, q / 0.087]).astype(np.int64)
    return (state["object_id"], *quantized.tolist())


def stable_split_key(key, seed):
    raw = json.dumps([seed, key], separators=(",", ":"), sort_keys=True).encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % 5 == 0


def sample_points(points, count, rng):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("point cloud must be Nx3")
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 32:
        raise ValueError("fewer than 32 valid points")
    idx = rng.choice(len(points), count, replace=len(points) < count)
    return ((points[idx] - POINT_OFFSET) / POINT_SCALE).astype(np.float32)


def load_clouds(root, state, count, rng):
    views = state.get("views", {})
    object_parts = []
    scene_parts = []
    for view in ("wrist", "external"):
        name = views.get(view)
        if not name:
            raise ValueError("missing " + view + " view archive")
        path = resolve_path(root, name)
        with np.load(path, allow_pickle=False) as data:
            if "target_points_local" not in data or "scene_points_local" not in data:
                raise ValueError("legacy archive has no scene_points_local; recollect with F_exec v1")
            object_parts.append(np.asarray(data["target_points_local"], dtype=np.float32))
            scene_parts.append(np.asarray(data["scene_points_local"], dtype=np.float32))
    object_cloud = np.concatenate(object_parts, axis=0)
    scene_cloud = np.concatenate(scene_parts, axis=0)
    return sample_points(object_cloud, count, rng), sample_points(scene_cloud, count, rng)


def candidate_meta(state, candidate):
    pose = np.asarray(state["pose_local"], dtype=np.float32).reshape(7)
    R_obj = quat_wxyz_to_matrix(pose[3:7])

    tcp_now = np.asarray(state["current_tcp_local"], dtype=np.float32).reshape(3)
    R_tcp = quat_wxyz_to_matrix(state["current_tcp_quaternion"])
    tcp_rel = R_obj.T @ (tcp_now - pose[:3])
    tcp_rot_rel = R_obj.T @ R_tcp

    tcp_goal = np.asarray(candidate["tcp_local"], dtype=np.float32).reshape(3)
    R_goal = np.asarray(candidate["rotation"], dtype=np.float32).reshape(3, 3)
    approach = np.asarray(candidate["approach"], dtype=np.float32).reshape(3)
    approach_norm = np.linalg.norm(approach)
    if approach_norm < 1e-8:
        raise ValueError("invalid candidate approach")
    approach = approach / approach_norm

    goal_rel = R_obj.T @ (tcp_goal - pose[:3])
    goal_rot_rel = R_obj.T @ R_goal
    approach_rel = R_obj.T @ approach

    object_velocity = np.asarray(state.get("object_velocity", np.zeros(6)), dtype=np.float32).reshape(-1)
    if len(object_velocity) < 6:
        raise ValueError("invalid object velocity")
    velocity_rel = np.r_[R_obj.T @ object_velocity[:3], R_obj.T @ object_velocity[3:6]]

    joints = np.asarray(state["joint_pos"], dtype=np.float32).reshape(-1)
    joint_vel = np.asarray(state["joint_velocity"], dtype=np.float32).reshape(-1)
    if len(joints) < 8 or len(joint_vel) < 6:
        raise ValueError("incomplete SR5 joint state")

    parts = [
        (pose[:3] - POINT_OFFSET) / POINT_SCALE,      # object position in environment
        rot6d(R_obj),                                 # object orientation
        velocity_rel[:3] / 0.5,                       # object linear velocity
        velocity_rel[3:] / 2.0,                       # object angular velocity
        joints[:6] / math.pi,                         # six arm joints
        joint_vel[:6] / 2.0,                          # six arm joint velocities
        joints[6:8] / 0.04,                            # gripper opening
        tcp_rel / POINT_SCALE,                         # current TCP relative to object
        rot6d(tcp_rot_rel),                            # current TCP orientation in object frame
        goal_rel / POINT_SCALE,                        # candidate TCP relative to object
        rot6d(goal_rot_rel),                            # candidate orientation in object frame
        approach_rel,                                  # approach direction in object frame
        np.asarray([float(candidate.get("width_m", 0.0)) / 0.10], dtype=np.float32),
        np.asarray([np.tanh(float(candidate.get("score", 0.0)))], dtype=np.float32),
        np.asarray([float(candidate.get("finger_clearance_m", 0.0)) / 0.10], dtype=np.float32),
        np.asarray([float(candidate.get("rank", 1)) / 10.0], dtype=np.float32),
    ]
    feature = np.concatenate(parts).astype(np.float32)
    if feature.shape != (META_DIM,) or not np.isfinite(feature).all():
        raise ValueError("invalid F_exec metadata feature vector")
    return feature


def discover_roots(path):
    path = Path(path).resolve()
    bank_names = ("positive_bank.json", "hard_state_bank.json", "unknown_bank.json")
    if any((path / name).is_file() for name in bank_names):
        return [path]
    roots = [p for p in sorted(path.glob("group_*"))
             if any((p / name).is_file() for name in bank_names)]
    if roots:
        return roots
    raise FileNotFoundError("No candidate-label banks under " + str(path))


def load_candidate_records(roots, points, seed):
    """Build labels per physically executed candidate, not per state-bank label.

    UNKNOWN states can still contain valid physical outcomes for individual
    candidates. Tracking/reset/budget failures remain excluded candidate by
    candidate; they do not invalidate other trials from the same state.
    """
    samples = []
    skipped = Counter()
    state_counts = Counter()
    cloud_cache = {}
    controller_revisions = set()

    bank_names = ("positive_bank.json", "hard_state_bank.json", "unknown_bank.json")
    expected_bank_labels = {
        "positive_bank.json": "POSITIVE",
        "hard_state_bank.json": "HARD_BOUNDED",
    }

    for root in roots:
        for bank_name in bank_names:
            bank_path = root / bank_name
            if not bank_path.is_file():
                skipped["missing_" + bank_name] += 1
                continue
            bank = read_json(bank_path)
            for state in bank.get("records", []):
                state_label = state.get("label")
                expected_label = expected_bank_labels.get(bank_name)
                if expected_label is not None and state_label != expected_label:
                    skipped["bank_label_mismatch"] += 1
                    continue
                if bank_name == "unknown_bank.json" and state_label in ("POSITIVE", "HARD_BOUNDED"):
                    skipped["bank_label_mismatch"] += 1
                    continue

                trials = state.get("trials", [])
                labelled_trials = []
                for trial_index, trial in enumerate(trials):
                    status = trial.get("status")
                    if status == POSITIVE_STATUS and trial.get("physical_success") is True:
                        labelled_trials.append((trial_index, trial, 1))
                    elif status in NEGATIVE_STATUSES and not trial.get("physical_success", False):
                        labelled_trials.append((trial_index, trial, 0))
                    else:
                        skipped["non_physical_or_unresolved_trial"] += 1
                if not labelled_trials:
                    skipped["state_without_candidate_physical_labels"] += 1
                    continue

                revision = state.get("grasp_controller_revision")
                if not revision:
                    skipped["missing_controller_revision"] += 1
                    continue
                controller_revisions.add(str(revision))
                sid = str(state.get("state_id", ""))
                if not sid:
                    skipped["missing_state_id"] += 1
                    continue

                cache_key = str(root) + "::" + sid
                if cache_key not in cloud_cache:
                    rng = np.random.default_rng(
                        int(hashlib.sha256((str(seed) + sid).encode()).hexdigest()[:8], 16)
                    )
                    try:
                        cloud_cache[cache_key] = load_clouds(root, state, points, rng)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        skipped["invalid_cloud:" + type(exc).__name__] += 1
                        continue
                object_cloud, scene_cloud = cloud_cache[cache_key]

                for trial_index, trial, label in labelled_trials:
                    candidate = trial.get("candidate") or {}
                    try:
                        meta = candidate_meta(state, candidate)
                    except (KeyError, TypeError, ValueError):
                        skipped["missing_or_invalid_candidate_features"] += 1
                        continue
                    samples.append(dict(
                        state_id=sid,
                        object_id=state["object_id"],
                        pose_group=pose_bin(state),
                        trial_index=trial_index,
                        status=trial.get("status"),
                        state_label=state_label,
                        label=label,
                        object_points=object_cloud,
                        scene_points=scene_cloud,
                        meta=meta,
                        source=str(root),
                    ))
                    state_counts[(state["object_id"], state_label)] += 1

    return samples, skipped, state_counts, sorted(controller_revisions)


class PointEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.point = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )

    def forward(self, points):
        feature = self.point(points)
        return torch.cat((feature.amax(dim=1), feature.mean(dim=1)), dim=1)


class FExecNet(nn.Module):
    def __init__(self, meta_dim=META_DIM):
        super().__init__()
        self.object_encoder = PointEncoder()
        self.scene_encoder = PointEncoder()
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 5, 256), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, object_points, scene_points, meta):
        obj = self.object_encoder(object_points)
        scene = self.scene_encoder(scene_points)
        state = self.meta_encoder(meta)
        return self.head(torch.cat((obj, scene, state), dim=1)).squeeze(-1)


def classification_metrics(logits, labels):
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    truth = labels.detach().cpu().numpy().astype(np.int64)
    pred = (probs >= 0.5).astype(np.int64)
    tp = int(((pred == 1) & (truth == 1)).sum())
    tn = int(((pred == 0) & (truth == 0)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum())
    fn = int(((pred == 0) & (truth == 1)).sum())
    pos_recall = tp / max(1, tp + fn)
    neg_recall = tn / max(1, tn + fp)
    return dict(
        count=int(len(truth)),
        accuracy=(tp + tn) / max(1, len(truth)),
        balanced_accuracy=(pos_recall + neg_recall) / 2.0,
        success_recall=pos_recall,
        failure_recall=neg_recall,
        precision=tp / max(1, tp + fp),
        brier=float(np.mean((probs - truth) ** 2)) if len(truth) else None,
        tp=tp, tn=tn, fp=fp, fn=fn,
    )


def evaluate(model, loader, device):
    model.eval()
    logits_all = []
    labels_all = []
    loss_sum = 0.0
    count = 0
    with torch.inference_mode():
        for obj, scene, meta, labels in loader:
            obj = obj.to(device)
            scene = scene.to(device)
            meta = meta.to(device)
            labels = labels.to(device)
            logits = model(obj, scene, meta)
            loss_sum += float(nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="sum"))
            count += len(labels)
            logits_all.append(logits.cpu())
            labels_all.append(labels.cpu())
    logits = torch.cat(logits_all) if logits_all else torch.zeros(0)
    labels = torch.cat(labels_all) if labels_all else torch.zeros(0)
    result = classification_metrics(logits, labels) if count else {}
    result["loss"] = loss_sum / max(1, count)
    return result


def load_fexec_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("unsupported F_exec checkpoint schema")
    model = FExecNet(checkpoint["meta_dim"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def predict_fexec(model, object_points, scene_points, meta, device=None):
    device = device or next(model.parameters()).device
    obj = torch.as_tensor(object_points, dtype=torch.float32, device=device).unsqueeze(0)
    scene = torch.as_tensor(scene_points, dtype=torch.float32, device=device).unsqueeze(0)
    feat = torch.as_tensor(meta, dtype=torch.float32, device=device).reshape(1, -1)
    return float(torch.sigmoid(model(obj, scene, feat))[0].cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--additional-dataset", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--points", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--min-per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if min(args.epochs, args.points, args.batch_size, args.min_per_class, args.threads) < 1:
        raise ValueError("invalid training budget")
    args.out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    roots = []
    for source in [args.dataset] + args.additional_dataset:
        for root in discover_roots(source):
            if root not in roots:
                roots.append(root)
    samples, skipped, state_counts, controller_revisions = load_candidate_records(roots, args.points, args.seed)

    train = []
    validation = []
    for sample in samples:
        if stable_split_key(sample["pose_group"], args.seed):
            validation.append(sample)
        else:
            train.append(sample)

    train_counts = Counter(s["label"] for s in train)
    val_counts = Counter(s["label"] for s in validation)
    by_object = defaultdict(lambda: Counter())
    for sample in samples:
        by_object[sample["object_id"]]["success" if sample["label"] else "failure"] += 1

    report = dict(
        status="DATA_GATE",
        schema=SCHEMA,
        controller_revision=controller_revisions[0] if controller_revisions else None,
        formal_ready=False,
        input="target point cloud + surrounding scene point cloud + SR5 state + candidate grasp",
        target="candidate physical lift-and-hold success probability",
        positive_definition=POSITIVE_STATUS,
        negative_definitions=sorted(NEGATIVE_STATUSES),
        excluded="IK/tracking/reset/observation/budget failures and unresolved labels",
        split="fixed hash of object_id + approximate 2cm XYZ/quaternion pose bin; no candidate from one pose bin crosses splits",
        evaluation_scope="same-object pose holdout; not unseen-object generalization",
        sources=[str(p) for p in roots],
        controller_revisions=controller_revisions,
        candidate_samples=len(samples),
        train_counts={str(k): train_counts[k] for k in (0, 1)},
        validation_counts={str(k): val_counts[k] for k in (0, 1)},
        by_object={k: dict(v) for k, v in sorted(by_object.items())},
        skipped=dict(skipped),
        points_per_cloud=args.points,
        meta_dim=META_DIM,
        device=args.device,
    )
    write_json(args.out / "data_audit.json", report)

    if len(controller_revisions) != 1:
        report["status"] = "MIXED_OR_MISSING_CONTROLLER_REVISION"
        report["note"] = "Train only on one fixed grasp-controller revision; do not mix replay labels from different controllers."
        write_json(args.out / "training_summary.json", report)
        print("RAL_FEXEC_DATA_GATE", json.dumps(report, ensure_ascii=False), flush=True)
        return 0

    val_min = max(2, args.min_per_class // 4)
    if min(train_counts[0], train_counts[1]) < args.min_per_class or min(val_counts[0], val_counts[1]) < val_min:
        report["status"] = "INSUFFICIENT_CANDIDATE_LABELS"
        report["required_train_per_class"] = args.min_per_class
        report["required_validation_per_class"] = val_min
        write_json(args.out / "training_summary.json", report)
        print("RAL_FEXEC_DATA_GATE", json.dumps(report, ensure_ascii=False), flush=True)
        return 0

    def tensors(records):
        return (
            torch.from_numpy(np.stack([x["object_points"] for x in records])),
            torch.from_numpy(np.stack([x["scene_points"] for x in records])),
            torch.from_numpy(np.stack([x["meta"] for x in records])),
            torch.tensor([x["label"] for x in records], dtype=torch.float32),
        )

    train_data = tensors(train)
    val_data = tensors(validation)
    train_set = TensorDataset(*train_data)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                               num_workers=0, generator=generator)
    val_loader = DataLoader(TensorDataset(*val_data), batch_size=args.batch_size,
                             shuffle=False, num_workers=0)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = FExecNet(META_DIM).to(device)
    pos_weight_value = min(max(train_counts[0] / max(1, train_counts[1]), 0.5), 5.0)
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    report["training_pos_weight"] = pos_weight_value
    best_score = -1.0
    best_loss = float("inf")
    history = []

    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []
        for obj, scene, meta, labels in train_loader:
            obj = obj.to(device)
            scene = scene.to(device)
            meta = meta.to(device)
            labels = labels.to(device)
            # Small point jitter only; no pose or candidate label-changing augmentation.
            obj = obj + torch.randn_like(obj) * 0.0015
            scene = scene + torch.randn_like(scene) * 0.0015
            logits = model(obj, scene, meta)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite F_exec loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))

        train_metrics = evaluate(model, DataLoader(TensorDataset(*train_data),
                                 batch_size=args.batch_size, shuffle=False, num_workers=0), device)
        val_metrics = evaluate(model, val_loader, device)
        row = dict(epoch=epoch + 1, mean_batch_loss=float(np.mean(epoch_losses)),
                   train=train_metrics, validation=val_metrics)
        history.append(row)
        score = val_metrics["balanced_accuracy"]
        if score > best_score or (score == best_score and val_metrics["loss"] < best_loss):
            best_score = score
            best_loss = val_metrics["loss"]
            checkpoint = dict(
                schema=SCHEMA,
                controller_revision=controller_revisions[0],
                meta_dim=META_DIM,
                points=args.points,
                model=model.state_dict(),
                epoch=epoch + 1,
                metrics=val_metrics,
                training_pos_weight=pos_weight_value,
                normalization=dict(point_offset=POINT_OFFSET.tolist(), point_scale=POINT_SCALE),
                formal_ready=False,
                training_scope="development only; same-object pose-bin holdout",
            )
            tmp = args.out / "best.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(args.out / "best.pt")
            report["best"] = row
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print("RAL_FEXEC_EPOCH", json.dumps(row), flush=True)

    report.update(
        status="DEV_TRAINING_COMPLETE",
        epochs=args.epochs,
        parameters=sum(p.numel() for p in model.parameters()),
        best_balanced_accuracy=best_score,
        history=history,
        checkpoint="best.pt",
        formal_ready=False,
        note="Not a full-arm collision checker; runtime must apply the verified IK/Cartesian path gate before using predicted probabilities.",
    )
    write_json(args.out / "training_summary.json", report)
    print("RAL_FEXEC_COMPLETE", json.dumps({k: v for k, v in report.items() if k != "history"}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
