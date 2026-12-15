# V2.2 settled-state audit

Run against the V2.1 output (no new USD dependencies, no candidate generation, no simulator launch). It reads existing state-bank states.json records from outputs/datasets or explicitly selected directories. Existing Isaac state-bank source uses pose_local=[x,y,z,qw,qx,qy,qz]; table top assumed z=0 in environment-local coordinates. Only records with matching asset hash and settling.continuous_seconds >= 1 by default accepted. Localized hash accepted only when recorded by V2.1 cache metadata. Duplicate conflicting state IDs excluded. Visual-mesh support gap >5 mm is flagged separately; this may indicate rigid-root/frame mismatch, collision-vs-visual geometry, or settling above the table. Do not treat it as a physics failure.

Compare geometry to recorded successful lifts and finite-budget attempts without treating unsuccessful records as definitive negatives. The proxy library is finite and uncalibrated. Uniform sphere/hull results do not establish distribution over real stable poses. Orientation groups are descriptive, not independent samples. Same-parent records are not automatically paired physical transitions. Best candidate in states.csv is a geometric diagnostic, not a validated executable trajectory.

Run from existing RAL_Isaac:
```bash
python conflict_audit_v22/ral_conflict_settled.py --selftest --device cuda:0
python -u conflict_audit_v22/ral_conflict_settled.py --cache outputs/conflict_protocol_v21 --states-root datasets outputs --device cuda:0 --out outputs/conflict_settled_v22
```
If no matched historical records, specify the actual prior collection directories, e.g. another workstation's exported state bank. No need to generate artificial poses. Use a fresh --out. Return inventory.json, summary.json/csv and states.csv. No actual grasp replay is done by this script. Next experiment should use physical direct grasp replay of the exact cached candidate with calibrated jaw geometry. 
