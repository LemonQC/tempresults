# V24 fresh fixed-cache collection
Uses V23 collector/controller and exact V21 cache assets. Homogeneous object batches, up to 32 camera worlds; actual grasp execution and contact/lift/hold gates unchanged. No GraspNet, no PPO, no history labels. GPU swept geometry; diversified margin-based proposals; batched endpoint preflight then full existing executor path checks. Full-arm collision planning is NOT proven. Top-1/3/10/30 are nested selected-candidate attempt prefixes on identical initial states; not independent runs or equal search effort. Use --top-k 30 to report all four. Short pools are reported, not padded. Physics-only 128/512 real-asset validation is not implemented in this pilot.
 
Run from RAL_Isaac using the working leisaac Python:
 
    python conflict_collect_v24/run_v24.py --selftest
    python -u conflict_collect_v24/run_v24.py --envs 8 --rounds 2 --top-k 10 --out outputs/conflict_collect_v24_e8 --prepare-only
    python -u conflict_collect_v24/run_v24.py --out outputs/conflict_collect_v24_e8 --run-prepared
 
Then use new output paths for 32 worlds and top-k 30 after successful pilot. Never remove or modify V21 cache or historical evidence. Upload summary.json, plan.json, per-object v24_summary.json, v24_provenance.json, console.log, and batches/*/{states.json,settling.json,v24_geometry.json,trial_*.json}. This code requires workstation validation.
## V24.1 correction after first 8-world pilot

The first `conflict_collect_v24_e8_retry` pilot (commit before 2026-12-16 correction) is diagnostic only, not a valid candidate-budget comparison. The custom endpoint preflight called `TensorExecutor.choose_grasp_orientation` but discarded its returned quaternion. For candidates where the preflight selected the 180-degree parallel-jaw symmetry, the downstream executor therefore received the unflipped orientation. This made the preflight audit and executed orientation inconsistent.

The current branch fixes this: it propagates the returned quaternion into the world-frame grasp rotation, converts it back into object-local rotation for restore, rotates the cached swept proxy about the TCP, recomputes the proxy/table clearance, and only then admits the candidate. The old pilot files are retained as diagnostic evidence; do not overwrite or use them as formal ablation data.

Re-run the same small pilot into a new directory after fetching the latest branch:
```bash
python -u conflict_collect_v24/run_v24.py --envs 8 --rounds 2 --top-k 10 --search 64 --drop so3 --out outputs/conflict_collect_v24_e8_symfix 2>&1 | tee outputs/conflict_collect_v24_e8_symfix.log
```
Do not start the 32-world run until the corrected 8-world pilot completes and its endpoint-check orientation, restored proxy clearance, and actual executed rotation are consistent.

The V24.1 geometry audit additionally reports the number of fixed-valid cache entries and clearance counts at 0 mm, the configured threshold, and 10 mm, plus the maximum and 10/50/90-percentile proxy clearances. This distinguishes a severe table intersection from a near-threshold cache miss; neither is an ungraspability label.
