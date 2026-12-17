# GOMP seen002 support-transfer audit

This directory retains only the compact, replay-critical evidence from the independent Positive search.

- `first_positive.json`: verified physical Positive state, exact object asset hash, robot joint state, grasp evidence, and collection configuration.
- `summary.json`: compact search and previous action-sweep summary.
- `transfer_failure_audit.json`: diagnosis of the previous full-SE(3) transfer failure and the replacement method.

Raw point clouds, RGB-D arrays, converted SR5 USD, sanitized meshes, and redundant per-candidate archives are intentionally not copied into this development branch. The Positive reference is sufficient for the next physical action-transfer replay because the collector restores its recorded object pose and robot joint state; the next run regenerates observations in Isaac Sim.

Source evidence: `feat/fexec-independent-positive-seen002-v1`, commit `2cf1d80770cd814160000fbb5460bd9517dfbcdc`.
