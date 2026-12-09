# RAL push–grasp: frozen research plan (2026-12-09)

## Research question
Can physically verified positive grasp experiences generate a more effective
initial-state distribution for learning non-prehensile graspability recovery
than ordinary random initialization?

## Fixed principles
- Random object placement and physical settling; dual simulated RGB-D cameras;
  GraspNet Top-10 followed by independent physical SR5 attempts from the same state.
- Save the state BEFORE a successful grasp. A bounded failure is not proof of
  physical ungraspability. No negative labels are required by the learning method.
- Sample initialization perturbations from successful states, not reversed
  robot trajectories. Combine reverse and global random resets.
- Learn to reach any graspable state, not a prescribed source pose.
- Final evaluation: actual GraspNet+physical grasp, not just the pose-set proxy.
- Use existing ral environment, SR5 and one RTX 4090. No new environment.
- Treat geometric state observation, simulation segmentation, reset-only near
  initialization, and CPU terminal-state transfer as pilot limitations.

## Milestones and stop/go criteria
| Milestone | Work | Evidence / decision |
|---|---|---|
| M0 (initial done) | Collect successful grasp states | 460 placement attempts, 274 stable states, 98 train positives. 000 has no positive reference. |
| M1 (current) | Audit coverage and build one shared pool | Native coverage report, stable GPU references and pools, held-out source IDs, equal-budget coverage curves. No training before checking pool. |
| M2 | Matched random versus adaptive reverse PPO | Contact, actual object motion, proxy recovery, curriculum progression; identical steps, seeds, action space, and frozen test starts. Evaluate terminal poses physically with same Top-10 protocol. |
| M3 | Mechanism isolation | Synthetic reference/random initialization; verified reference/random initialization; verified reference/fixed mixed reverse; verified reference/adaptive mixed reverse. Also evaluate full GOMP separately, identify adaptation details. Equal interaction and collection budgets; multiple seeds, learning curves, confidence intervals. |
| M4 | Generalization | More objects, independent test layouts, withheld object groups, replace privileged pose by visual estimate or geometry-conditioned observation, avoid train/test leakage. |
| M5 | Real SR5 | Two RGB-D cameras, physical calibration, motion planning and independent safety validation, no force-sensor requirement; report complete approach/manipulation/grasp success and runtime. |

## M1 implementation
Use scripts/ral_positive_coverage.py to audit observed stable state distributions.
It measures held-out nearest pose coverage at multiple translation/rotation
tolerances, support-direction coverage, positive-reference coverage of held-out
successful states, and random/reverse/mixed coverage with equal sample counts.
No assumption of full continuous-state coverage or symmetry-aware orientation.
The existing independent split is for development; reserve new independent
test data for formal claims if it informs design changes.

Use scripts/ral_positive_steps.sh one stage at a time:
audit, prepare, train, verify. Start with 011 and later 007.
Prepare uses a common near-object reset for both methods and a frozen pool.
Current technical minimums: >=3 stable verified positives, >=4 valid starts per
training pool, >=3 test states. These are smoke-test minima, not sufficient
formal evaluation sizes. Review pool attrition, coverage, and direct grasp
failure representation before deciding whether to train. Do not relax physical
checks just to pass. Current proxy: 25 mm and 20 deg. Current reverse mixture:
70% reverse, 30% global random; adaptive thresholds 25/50/100% reverse pool
quantile, advance at >=60% proxy recovery in 80 episodes of current level.
These are provisional hyperparameters, not claims.

## Research distinction and falsification
GOMP derives reference states from generated object-relative grasps, while
this approach discovers positive states via executed grasps. Its verified
positive experience is used for both recovery objective and initial-state
generation. A nearest-reference reward alone is not a distinct innovation.
If identical-budget adaptive reverse initialization fails to improve learning
or held-out actual grasp results over ordinary random initialization, the
curriculum hypothesis is unsupported. If synthetic and verified references
perform equally, do not claim the verified reference advantage. Use actual
GOMP code as a strong baseline; do not call a modified variant official.

## Current next action
Run audit then prepare for 011; upload coverage.json, pool_report.json,
frozen_pool.npz and logs. Stop before training until pool analysis.
