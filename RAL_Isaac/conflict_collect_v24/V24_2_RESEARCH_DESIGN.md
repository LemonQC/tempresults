# V24.2 research direction and implementation design

> Status: supporting execution-validation design; not the authoritative primary research direction.
> **研究主线更正（2026-12-16）：** 本文最初将 execution-aware graspability 写成主创新，这与更早 V1–V2.1 的“桌面—夹爪扫掠空间冲突”主线不一致。当前权威主框架是 [CONFLICT_VOLUME_MAIN_FRAMEWORK.md](CONFLICT_VOLUME_MAIN_FRAMEWORK.md)。本文中的机器人状态、IK、轨迹和抬升保持评价应视为支撑执行验证的模块，而不是取代冲突场的主研究目标。另需注意，现有 V1 的 mean_intrusion_m 是平均侵入深度，并非严格的冲突体积；严格冲突体积仍需实现。

> Code branch: `v24.2-execution-aware`
> Baseline implementation: V24.1 fixed-cache, privileged-pose pilot on `gomp_seen_001/002/005`.

## 1. Research question

**How can a robot quantify the tabletop conflict created by the gripper's required grasp sweep, then learn physical pushes that reduce this conflict and create a verified grasp without prescribing one target object pose?**

The task is not to reach one prescribed object pose and not merely to add a push primitive before grasping. The objective is to discover an interaction that improves the existence and reliability of at least one executable grasp, then complete the physical grasp.

Working title:

**Conflict-Volume-Driven Push-to-Grasp without a Prescribed Target Object Pose**

The object may admit multiple acceptable post-interaction configurations. No single canonical upright pose is prescribed.

## 2. Related work boundary: GOMP (Zhong & Lee, ECCV 2026)

The relevant paper is:

- Licheng Zhong and Gim Hee Lee, *Grasp-Oriented Non-Prehensile Manipulation via Learning a Graspability Field*, arXiv:2606.30474, ECCV 2026.
- Paper: https://arxiv.org/abs/2606.30474
- Project: https://zlicheng.com/gomp_page/
- Code: https://github.com/Colmar-zlicheng/GOMP

GOMP already addresses several ideas that must **not** be claimed as new by this project:

- no predefined target object pose;
- multiple graspable object configurations;
- non-prehensile interaction to reconfigure the object;
- reinforcement learning of manipulation actions;
- a graspability field / distance to graspable reference configurations;
- dense potential-based reward and an automatic transition to grasping;
- teacher-student learning with point-cloud observations and temporal information.

GOMP constructs graspable reference configurations from synthesized grasps (its repository documents precomputed reference poses and SE(3)-Dif-based generation). Its field measures geometric discrepancy between the current object configuration and graspable references; the paper's geometric discrepancy is object-configuration based and does not directly depend on the robot end-effector pose.

Therefore, this project must **not** claim novelty from “push before grasp”, “no target pose”, “PPO for pushing”, “multiple graspable poses”, or “graspability-based termination” alone.

## 3. Supporting module: robot- and environment-conditioned executable graspability

### 3.1 Why this differs from geometry-only graspability

A pose may be close to a geometrically graspable reference but still fail in a real manipulation pipeline:

1. the gripper's swept volume intersects the table or a nearby obstacle;
2. an endpoint IK solution exists, but the pregrasp/approach/lift path cannot be followed continuously;
3. the arm configuration or environment makes the trajectory infeasible;
4. the fingers contact the object, but the object cannot be lifted and held reliably.

The proposed representation evaluates a grasp candidate as an **executable robot action**, rather than only as an object-pose match.

### 3.2 Formal definition

Let:

- (s_o): object configuration;
- (s_r): robot configuration / proprioceptive state;
- (E): environment geometry and contact context;
- ℓ? `\mathcal G(s_o)`: candidate grasp set for the current object observation.

For each candidate (g), evaluate:

- (C_g): gripper swept-volume clearance;
- (I_g): endpoint IK feasibility;
- (T_g): trajectory feasibility from the current robot state through pregrasp, approach, and lift;
- (P_g): empirical probability of physical lift-and-hold success, conditioned on the candidate and state.

Define the execution-feasible subset:

[
\mathcal G_{\mathrm{exec}}(s_o,s_r,E)=
\{g\in\mathcal G(s_o):
C_g\ge c_{\min},\ I_g=1,\ T_g=1\}.
]

A useful scalar field for policy learning is then:

[
F_{\mathrm{exec}}(s_o,s_r,E)=
\max_{g\in\mathcal G_{\mathrm{exec}}}
\widehat P_g(\mathrm{lift+hold}\mid s_o,s_r,E).
]

The physical-success head must be learned/calibrated from actual outcomes. The geometry, IK, and trajectory terms act as explicit feasibility gates, not as interchangeable rewards that can compensate for a failed hard constraint.

For learning, use a differentiable surrogate or calibrated multi-head predictor. Keep the component predictions available; do not collapse all failure reasons into one opaque scalar.

**Unknown is not zero.** If the candidate generator/search budget is incomplete, or execution is interrupted by a controller/sensor failure, the state is unknown rather than ungraspable. A zero/negative label is allowed only for the explicitly tested candidate set and protocol.

### 3.3 Current implementation boundary

V24.2 will share the executor's actual pregrasp/approach/lift path checks with candidate preflight. These checks currently include IK continuity, joint-step bounds, TCP path deviation, and sampled gripper/finger-proxy clearance relative to the table.

This is **not full-arm mesh collision checking**. Full-arm self-collision and obstacle collision are not proven by V24.2 and must not be claimed until separately implemented and validated.

The current V21 fixed cache is a finite candidate set. Therefore, current labels mean “no candidate in this fixed cache passed the current proxy/clearance protocol”, not “the object is intrinsically ungraspable”. Future experiments should also evaluate refreshed candidates from the post-interaction observation.

## 4. Proposed second contribution: interaction that improves executable graspability

Parameterize a tabletop push in object-normalized coordinates:

[
a_t=(u_c,v_c,\theta,\bar h,\bar l),
]

where ((u_c,v_c)) is the contact location on/relative to the object footprint, (	heta) is push direction, (ar h) is contact height normalized by object height, and (ar l) is stroke length normalized by object scale.

The policy observes partial RGB-D / point-cloud data and robot proprioception, and predicts a push action. The objective is not to match a desired pose. It is to improve the executable graspability of the resulting physical state:

[
a_t^*\sim\pi_\theta(a_t\mid o_t,s_r),\qquad
\text{target: }F_{\mathrm{exec}}(s_{t+1},s_r',E)
>
F_{\mathrm{exec}}(s_t,s_r,E).
]

A training reward can combine potential improvement, terminal physical success, interaction cost, and safety:

[
r_t=
\lambda_F\big[\Phi(F_{t+1})-\Phi(F_t)\big]
+\lambda_S\mathbf 1[\text{physical lift+hold success}]
-\lambda_A c(a_t)
-\lambda_R c_{\mathrm{risk}}(a_t).
]

Potential-based shaping by itself is not novel relative to GOMP. The proposed distinction is that the potential is derived from **robot- and environment-conditioned execution feasibility**, not only geometric distance to graspable reference poses.

Do not train a policy on the V24.1 negative labels alone. First collect diverse, physically executed push transitions and verify that the field predicts real grasp execution.

## 5. Proposed third contribution: matched physical transition data

Use paired branches from the same restored initial state:

- **A — direct grasp:** run the unchanged grasp pipeline;
- **B — push then grasp:** execute a physical push, let the object settle under gravity, re-observe, recompute candidates and execute the same grasp evaluation protocol.

The two branches must use matched initial object pose, robot state, object asset, candidate-generation protocol, and random seed where applicable. Restores are allowed only between branches; never teleport the object during the physical push action.

For every transition, record:

- parent state ID, object/asset/cache/model/code hashes;
- before RGB-D / point cloud and object pose;
- push action in object-relative coordinates;
- actual TCP trajectory, target contact force, and motion completion;
- post-push pose, RGB-D / point cloud, and continuous settling report;
- post-push candidate counts and clearance distribution;
- pregrasp / approach / lift path-preflight results;
- actual execution stage outcomes, contact forces, lift height, hold duration, and slip;
- explicit failure reason or unknown status.

This allows direct measurement of whether the interaction changed an initially cache-infeasible state into a state with an executable and physically successful grasp. It also separates the effect of interaction from the effect of changing the grasp candidate or controller.

## 6. V24.1 evidence and correct interpretation

V24.1 examined 48 requested releases across three GOMP objects:

| Object | Stable states | No fixed proxy-clear candidate | States with a candidate |
|---|---:|---:|---:|
| gomp_seen_001 | 16 | 12 | 4 |
| gomp_seen_002 | 13 | 10 | 3 |
| gomp_seen_005 | 9 | 8 | 1 |
| **Total** | **38** | **30** | **8** |

There were 13 physical candidate executions and 8 physical lift-and-hold successes. The 30 no-candidate states had negative maximum proxy clearance under the current V21 cache and 3 mm clearance protocol.

These are useful initial states for the push-then-grasp pilot. They are **not** 30 verified ungraspable states and are not enough data to claim generalization. The current campaign uses privileged object poses and fixed-cache candidates; it contains no push-then-grasp policy training.

## 7. Experimental plan

### Phase A — V24.2 engineering gate

1. Run offline selftest and syntax compilation.
2. Run 8 environments, 2 rounds, same three objects, same V21 cache, same random seeds if comparing directly.
3. Use 24 s settling timeout while keeping the 2 s continuous stable window and every original velocity / drift threshold unchanged.
4. Compare path preflight and physical execution stage by stage.
5. Do not expand to 32 worlds until preflight/execution agreement and controller stability are acceptable.

Required diagnostics:
- pass/fail counts for pregrasp, approach, and lift preflight;
- min planned and observed finger/table clearance;
- max joint step and TCP path deviation;
- preflight-pass versus execution-pass agreement;
- tracking failures by stage;
- settling acceptance, timeout, and violation reasons by object;
- physical lift/hold outcomes.

### Phase B — push-transition data pilot

1. Use the 30 V24.1 no-fixed-proxy-clear states as one seed cohort.
2. Preserve the 8 candidate-positive states as controls.
3. Restore matched starts and compare direct grasp with randomized/stratified physical pushes.
4. Sweep contact location, direction, normalized height, and normalized stroke length.
5. After each push, require physical settling, re-observe, recompute candidates, and evaluate physical grasp success.
6. Keep geometry-blocked, trajectory-blocked, physical-grasp failure, settling failure, and controller failure as separate labels.
7. Expand to more GOMP objects before policy training and unseen-object claims.

### Phase C — learning

Train a policy from partial visual observations and robot state. A recurrent student may be useful for occlusion and contact-induced motion, but recurrent architecture / teacher-student distillation is not itself the proposed novelty because GOMP already uses them.

Recommended learning heads:
- push action;
- execution-aware graspability components / calibrated success prediction;
- optional terminal grasp proposal or candidate ranking.

Use the field for dense progress supervision, but retain actual physical lift-and-hold success as the terminal task outcome.

### Phase D — baselines and ablations

Baselines:
1. direct grasp without pushing;
2. random push then grasp, matched action budget;
3. fixed heuristic push then grasp;
4. geometry-only graspability-guided policy (GOMP-style comparison);
5. proposed execution-aware graspability-guided policy;
6. privileged-state oracle as an upper bound, clearly separated from deployable policy.

Ablations:
- remove gripper/environment clearance;
- remove robot trajectory feasibility;
- remove physical lift-and-hold supervision;
- use geometry-only field instead of execution-aware field;
- remove interaction action-effect supervision / paired data;
- vary push action parameterization and observation history.

Metrics:
- direct grasp success;
- recovery rate from initially fixed-cache-infeasible states;
- post-push physical grasp success;
- change in number of execution-feasible candidates;
- path preflight / execution agreement;
- pushes and elapsed time per successful grasp;
- peak contact force and object stability;
- seen-object and unseen-object generalization.

## 8. What counts as a defensible novelty claim

A defensible primary claim, if supported by results, should be:

> We introduce a tabletop–gripper swept-volume conflict field that quantifies the overlap between the gripper's required grasp sweep and the tabletop half-space, and learn physical reconfiguration actions that reduce this conflict to create verified grasp opportunities without prescribing one target object pose.

Robot-state, IK, trajectory, and physical lift/hold prediction are supporting execution-validation components. They can strengthen the system and validate the conflict field, but should not replace the conflict-volume objective as the main research claim.

Supporting claims may include:
- a physically grounded, stage-specific feasibility dataset;
- matched direct-versus-interaction evaluation that measures recovery from execution-constrained states;
- a reliable trajectory-preflight / execution pipeline that makes the learned objective measurable.

Do **not** claim:
- first push-to-grasp or first pose-free manipulation-to-grasp;
- first graspability field or first dense graspability reward;
- first PPO pushing policy;
- full collision-free planning based on the current finger/table proxy;
- that the 30 V24.1 states are absolutely ungraspable;
- learning performance before a policy is trained and tested.

## 9. Implementation ownership

V24.2 engineering changes:
- shared path planner in `ral_isaac_tensor_executor.py`;
- path-aware symmetry preflight in `ral_v24_collect.py`;
- 24 s settling timeout option in `run_v24.py`;
- new output protocol and explicit limitations in README.

Still to implement after the V24.2 pilot:
- load V24.1/V24.2 parent states as matched physical interaction starts;
- push action parameter sweep and post-push candidate refresh;
- transition-bank schema with code SHA and exact provenance;
- execution-aware field labels/predictor;
- learned push policy and baselines.

The V24.2 branch is an engineering step and a research-data foundation, not yet the final algorithm.


## 10. Framework overview

The intended framework has three connected parts: (A) candidate-level execution-aware graspability evaluation, (B) matched physical transition data and learning, and (C) closed-loop deployment. No desired object pose is specified.

```mermaid
flowchart TB
  subgraph A["A. Matched physical data and executable-grasp labels"]
    S0["Restore the same initial scene\nobject state + robot state + environment"]
    S0 --> DA["Branch A: direct grasp"]
    S0 --> PB["Branch B: physical push"]
    DA --> DRES["Record actual grasp / lift / hold outcome"]
    PB --> PUSH["Execute parameterized push\ncontact point, direction, height, stroke"]
    PUSH --> SET["Physical settling and re-observation"]
    SET --> REFRESH["Refresh grasp proposals from new observation"]
    REFRESH --> EVAL["Candidate-level execution evaluator"]
    EVAL --> PRES["Record path stages and physical grasp / lift / hold"]
    DRES --> PAIR["Matched transition dataset"]
    PRES --> PAIR
  end

  subgraph B["B. Learning"]
    PAIR --> LABEL["Train calibrated execution-aware graspability predictor"]
    LABEL --> FIELD["Per-candidate outputs:\ngeometry / IK / path / collision / lift-hold likelihood"]
    FIELD --> POLICY["Train push policy to improve executable graspability"]
    POLICY --> REWARD["Reward: field improvement + physical success\n- interaction cost - risk"]
    REWARD --> POLICY
  end

  subgraph C["C. Closed-loop deployment"]
    OBS["RGB-D / point cloud + robot proprioception\n+ local environment geometry"] --> PROP["Generate grasp candidates"]
    PROP --> EVAL2["Evaluate each candidate from current robot state"]
    EVAL2 --> SCORE["Execution-aware graspability"]
    SCORE --> DEC{"Reliable executable grasp exists?"}
    DEC -->|Yes| GRASP["Execute selected pregrasp / approach / grasp / lift"]
    GRASP --> VERIFY["Verify physical lift and hold"]
    VERIFY --> DONE["Task success"]
    DEC -->|No| ACT["Learned push policy"]
    ACT --> MOVE["Execute physical push"]
    MOVE --> SET2["Settle and re-observe"]
    SET2 --> OBS
  end

  FIELD -. "supervision and progress signal" .-> SCORE
```

**How to read the framework.** GOMP constructs an object-state graspability field from synthesized graspable reference configurations and their geometric discrepancy. The proposed method instead evaluates individual grasp candidates against the current robot state and scene, including the planned execution path, and calibrates the prediction against physical lift-and-hold outcomes. The push policy uses the resulting change in executable graspability to decide how to reconfigure the object. The same evaluator is used before and after interaction, so direct-grasp and push-then-grasp outcomes are comparable.

**Current implementation status.** V24.2 implements only an early path-preflight component for the engineering pilot. It does not yet implement the matched push branches, refreshed post-push candidates, learned field, push policy, or full-arm mesh collision checks. The diagram is the target research framework, not a claim that all modules already exist.
