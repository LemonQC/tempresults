"""Build one-case recorded positive replay; no candidate regeneration."""
import math

def build_replay(template,state,reference,asset,config):
    assert state["label"]=="POSITIVE" and state["physical_success"] is True
    assert state["object_id"]==asset["object_id"] and state["asset_sha256"]==asset["source_sha256"]
    assert template["protocol"]=="ral_audited_candidate_replay_v1"
    for key,n in (("pose_local",7),("joint_pos",8)):
        assert len(state[key])==n and all(math.isfinite(x) for x in state[key]), key
    candidate=dict(state["successful_grasp"])
    assert len(candidate["tcp_local"])==3 and all(math.isfinite(x) for x in candidate["tcp_local"])
    assert len(candidate["rotation"])==3 and all(len(row)==3 and all(math.isfinite(x) for x in row) for row in candidate["rotation"])
    assert len(candidate["approach"])==3 and all(math.isfinite(x) for x in candidate["approach"])
    assert math.isfinite(candidate["width_m"]) and candidate["width_m"]>0
    return dict(protocol="ral_audited_candidate_replay_v1",formal_ready=False,
        object_id=state["object_id"],asset_sha256=state["asset_sha256"],
        manifest_sha256=config["manifest_sha256"],contract_sha256=config["contract_sha256"],
        source_archives={"positive_reference":str(reference)},case_count=1,
        positive_control_count=1,recorded_candidate_count=0,case_order="positive control only",
        replay_policy="Exact recorded state and candidate; no inference or physical interaction.",
        cases=[dict(case_id="positive_control",
            source=dict(kind="verified_positive_control",archive=str(reference),state_id=state["state_id"],env=state["env"]),
            old_status="PHYSICAL_GRASP_SUCCESS",pose_local=state["pose_local"],
            joint_pos=state["joint_pos"],candidate=candidate)])
