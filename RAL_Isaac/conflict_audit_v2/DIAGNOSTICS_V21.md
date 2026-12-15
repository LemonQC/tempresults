# V2.1 asset and candidate diagnostics

This branch fixes the missing localized YCB asset integration. The original frozen manifest is still required. A localized manifest is optional (default assets/gomp_manifest_local_ycb.json). A localized override is used only if the original source SHA256, relative asset path and scale match the original row, and the localized file hash matches its own recorded hash. This verifies file identities, not every transitive dependency at audit time; the existing ral_localize_ycb.py validates dependencies when producing the localized manifest. The original USD remains untouched.

Use the existing localizer if needed (do not replace GOMP wrappers with other YCB meshes):

```bash
PYTHONPATH="$HOME/.cache/ral_usd_core:$PYTHONPATH" python scripts/ral_localize_ycb.py --asset-root ../RAL_MuJoCo/data/GOMP_USD --split pilot
```

The pilot processes six existing YCB assets and may need network access for missing dependencies. If a verified localized manifest already exists, reuse it.

New flag --pad-recenter adds an alternate candidate family when normal-ray proposals fail. It computes extrema over the entire finger slab and re-centers the jaw width, requires approximately aligned outward normals close to both extrema inside the finger pads, and applies the unchanged independent swept collision/containment checks. This is a proposal generator, not a force closure certificate. The 0.1 mm normal-support tolerance and 1 mm pad inset are explicit geometric proposal parameters. Gripper dimensions unchanged. The common fixed/adaptive opening comparison still uses the same candidate stream. Do not compare raw V2 and V2.1 coverage as if the libraries were identical.

New diagnostics in proposals.csv: family, fixed_palm_hit, fixed_approach_hit, fixed_closure_hit, rejection_reason, closure_cap_mm and opening_lower_mm. Counts in meta.json: rejection_counts, pad_screen_counts, family_counts, palm_hits, approach_hits, closure_hits. These overlap (multiple collisions in one candidate). The analytic reason is the first failing analytical constraint, not a proof of physical ungraspability. Zero candidates remains UNKNOWN. The 512 environment benchmark is a geometry kernel only.

Run the v2 selftest again (now includes a pad recenter fixture). V2.1 has not yet been executed on the workstation. Keep all previous runs. Use a new output directory. The underlying proxy jaw is still uncalibrated. 
