# V24 fresh fixed-cache collection
Uses V23 collector/controller and exact V21 cache assets. Homogeneous object batches, up to 32 camera worlds; actual grasp execution and contact/lift/hold gates unchanged. No GraspNet, no PPO, no history labels. GPU swept geometry; diversified margin-based proposals; batched endpoint preflight then full existing executor path checks. Full-arm collision planning is NOT proven. Top-1/3/10/30 are nested selected-candidate attempt prefixes on identical initial states; not independent runs or equal search effort. Use --top-k 30 to report all four. Short pools are reported, not padded. Physics-only 128/512 real-asset validation is not implemented in this pilot.
 
Run from RAL_Isaac using the working leisaac Python:
 
    python conflict_collect_v24/run_v24.py --selftest
    python -u conflict_collect_v24/run_v24.py --envs 8 --rounds 2 --top-k 10 --out outputs/conflict_collect_v24_e8 --prepare-only
    python -u conflict_collect_v24/run_v24.py --out outputs/conflict_collect_v24_e8 --run-prepared
 
Then use new output paths for 32 worlds and top-k 30 after successful pilot. Never remove or modify V21 cache or historical evidence. Upload summary.json, plan.json, per-object v24_summary.json, v24_provenance.json, console.log, and batches/*/{states.json,settling.json,v24_geometry.json,trial_*.json}. This code requires workstation validation.