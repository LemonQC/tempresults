#!/usr/bin/env python3
"""Create a provenance-checked first-positive reference from an existing state bank."""
import argparse
import json
from pathlib import Path


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--object-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--state-id", default=None)
    a = p.parse_args()

    root = a.dataset.resolve()
    config_path = root / "collection_config.json"
    bank_path = root / "positive_bank.json"
    if not config_path.is_file() or not bank_path.is_file():
        raise FileNotFoundError("Expected collection_config.json and positive_bank.json under " + str(root))
    config = read_json(config_path)
    bank = read_json(bank_path)

    if config.get("protocol") != "ral_state_bank_v1":
        raise ValueError("Unexpected collection protocol")
    if not config.get("manifest_sha256") or not config.get("contract_sha256"):
        raise ValueError("Collection provenance hashes are missing")
    assets = dict(zip(config.get("objects", []), config.get("asset_sha256", [])))
    if a.object_id not in assets:
        raise ValueError("Requested object is not part of this collection: " + a.object_id)

    matches = [
        state for state in bank.get("records", [])
        if state.get("object_id") == a.object_id
        and state.get("label") == "POSITIVE"
        and state.get("physical_success") is True
        and state.get("successful_grasp")
    ]
    if a.state_id:
        matches = [state for state in matches if state.get("state_id") == a.state_id]
    if not matches:
        raise ValueError("No verified physical positive found for " + a.object_id)

    state = sorted(matches, key=lambda x: x.get("state_id", ""))[0]
    if state.get("asset_sha256") != assets[a.object_id]:
        raise ValueError("Positive state's asset hash does not match collection manifest")
    if state.get("grasp_controller_revision") != config.get("grasp_controller_revision"):
        raise ValueError("Positive state's controller revision does not match collection config")

    views = state.get("views", {})
    for view in ("wrist", "external"):
        rel = views.get(view)
        if not rel or not (root / rel).is_file():
            raise FileNotFoundError(
                "Verified positive is missing its " + view + " cloud archive; "
                "choose a positive state with complete observations"
            )

    reference = dict(
        protocol="ral_first_positive_v1",
        manifest_sha256=config["manifest_sha256"],
        contract_sha256=config["contract_sha256"],
        controller_revision=config["grasp_controller_revision"],
        grasp_control_stride=config["grasp_control_stride"],
        round=0,
        state=state,
        config=config,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("RAL_POSITIVE_REFERENCE_READY", json.dumps({
        "object_id": state["object_id"],
        "state_id": state["state_id"],
        "controller_revision": config["grasp_controller_revision"],
        "reference": str(a.out.resolve()),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
