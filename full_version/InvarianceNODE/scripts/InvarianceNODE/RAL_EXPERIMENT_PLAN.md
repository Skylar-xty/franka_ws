# RA-L Submission — Experiment Plan (v3)

> Submission target: **IEEE RA-L** (6-page main + 1-page references; RA-L + ICRA option).
> Paper scope: HJB-derived safety certificate for stable imitation.
> Last updated: 2026-05-18. Supersedes v2 (2026-05-11).

---

## What changed from v2

v2 carried all 6 applications and a 245+1125+225-trial campaign. For a 6-page Letter on a tight
(early-July) timeline this is unfocused and over-scoped. v3 locks:

- **Dual pillar**: **App 1** (LASA 2D NODE + learned V_θ) + **App 6** (SE(3) LieFlow on Franka).
- App 2/3/4 → one compressed "generality" subsection (one figure). App 5 → limitation paragraph.
- **Franka hardware confirmed** → real-robot avoidance is the headline.
- Trimmed statistics: Sim-A 5→3 seeds, Sim-C 4→2 CLFD tasks, HW-1 225→72 trials.

---

## Three claims the experiments defend

| Claim | Statement | Defended by |
|---|---|---|
| **C1** | Lyapunov sandwich → finite horizon T_fin makes HJB tractable | E2 (finite-T sweep + HJ-PDE ground truth) |
| **C2** | Region A / B decomposition concentrates learning where needed | E1 (B1 vs ours), E2 (A/B on-off) |
| **C3** | CBF-QP (latent / on-manifold) gives forward-invariant safety | E1, E3, E4 (success + min clearance) |

Section map: §IV = E1+E2 (App 1), §V = E3+E4 (App 6, headline), §VI = E5 (generality),
§VII = App 5 limitation.

---

## E1 — App 1: LASA 2D main table (§IV)

| # | Method | Role | New code? |
|---|---|---|---|
| **B0** | Vanilla NODE (imitation only) | lower bound | none — toggle `train.py` |
| **B1** | Stable NODE + post-hoc CBF, **V = h(x) everywhere** | attacks C2 | `value_model.py` `v_mode='task_h'` flag |
| **B2 = Ours** | Learned V_θ + Region A/B + CBF/CLF QP | — | none — `stage2_value.py` |
| **B3** (stretch) | CLF-DS + classical CBF-QP (Khansari-Zadeh) | external non-NN baseline | ~2 d via `pylasaDS` |

- Dataset: LASA 7 shapes (Sshape, Jshape, Worm, Sine, Angle, Leaf_1, Trapezoid).
- 3 seeds × 7 shapes × {B0,B1,B2} = **63 runs** (~30 GPU-h, parallelizable).
- Metrics: success rate, min clearance, demo deviation (Fréchet), correction magnitude ∫‖u−f‖, jerk RMS.
- Outputs: `lasa/tables/sim_a_main.tex`, `lasa/figs/sim_a_trajectories.pdf`.
- B3 is the only true external baseline — dropping it is the biggest acceptance risk; cut last.

## E2 — App 1: ablations + finite-T validation (§IV)

On Sshape, 3 seeds.

| Ablation | Sweep | Validates |
|---|---|---|
| Region A/B routing | on / off (V_θ everywhere) | C2 |
| T_fin horizon | 0.5× / 1.0× / 2.0× / ∞-truth | C1 |
| CBF gain β | 1 / 10 / 100 | safety–imitation Pareto |

- HJ-PDE ground truth via `deepreach/lasa/stage_b5_solve.py`; new `compare_hjpde.py` reports
  grid-RMS error of V_θ and finite-T rollout V vs ∞-horizon truth.
- Outputs: `lasa/tables/sim_a_ablation.tex`, `lasa/figs/finite_T_vs_truth.pdf`,
  `lasa/figs/pareto_safety_imitation.pdf`. ~25 runs.

## E3 — App 6: SE(3) LieFlow simulation, PyBullet (§V, de-risks hardware)

| # | Method | Role | New code? |
|---|---|---|---|
| **S0** | Vanilla LieFlow (no safety) | lower bound | none — `ENABLE_SAFETY=False` |
| **S1** | LieFlow + handcrafted V = h(pose) | attacks C2 | `latent_cbf.py` `v_mode='task_h'` |
| **S2** | LieFlow + Way 2 + `latent_line` V (BCH-mismatch, silent failure) | our discovery | none — toggle |
| **S3 = Ours** | reference_latent + pose_rollout V + CBF-QP | — | none — current default |

- Dataset: CLFD 2 tasks (pouring, bottle2shelf).
- 4 methods × 2 tasks × 3 ICs × 2 obstacle positions × 3 seeds = **144 trials** (~3 CPU-h).
- Metrics: success, min clearance (m), distance-along-boundary, correction magnitude, jerk RMS, pose error.
- Outputs: `tables/sim_c_se3.tex`, `figs/sim_c_bch_drift.pdf`.

## E4 — HW-1: Franka SE(3) obstacle avoidance (§V, **headline**)

| # | Hardware baseline | Expected failure |
|---|---|---|
| **R1** | Vanilla LieFlow (no safety) | direct collision |
| **R2** | Reactive PD avoidance | chatter / stuck |
| **R3** | CBF+CLF projection on pose, no learned reach-V | large detour / demo deviation |
| **R4 = Ours** | reference_latent + pose_rollout V + CBF | smooth avoidance, completes task |

- 4 baselines × 3 ICs × 2 obstacle positions × 3 repeats = **72 trials** (~4–6 h over 2 days).
- 5-cm cylindrical obstacle, AprilTag/mocap localized, never in training demos.
- Metrics (mocap): success, min clearance (mm), final pose error (mm + deg, chordal SE(3)),
  demo deviation (mm), jerk RMS, completion time.
- Outputs: `tables/hw_main.tex`, `figs/hw_trajectories_overlay.pdf`,
  `figs/hw_clearance_timeseries.pdf`, **60-s video** (R1 crash → R4 success).
- Prerequisites (W1): kinesthetic demo collection, real-robot control loop, obstacle localization.

## E5 — App 2/3/4 generality (§VI, compressed)

Run each existing closed-form-V demo once → one combined 3-panel `figs/generality.pdf`:
- App 2: `linear/online_hjb.py` — App 3: `euclideanizing_flows/online_hjb_latent.py` —
  App 4: `iflow/online_polyhedral.py`. ~1–2 d (code already works).

## App 5 — Limitation (§VII)

No experiment. Half-paragraph: limit-cycle attractors break the polyhedral framework (V constant
everywhere). Reuse the slide-deck schematic.

---

## New code needed

| File | Action | For |
|---|---|---|
| `lasa/value_model.py` | `v_mode='task_h'` flag → h(x) everywhere | B1 |
| `lasa/scripts/run_sim_a.py` | new — multi-seed/shape/baseline runner | E1/E2 |
| `lasa/scripts/compare_hjpde.py` | new — truth vs V_θ vs finite-T overlay | E2 |
| `lasa/metrics.py` | new — success, clearance, Fréchet, jerk, correction | E1/E2 |
| `LieFlows/liesvf/safety/latent_cbf.py` | `v_mode='task_h'` branch in `WorkspaceVCBFWrapper` | S1 |
| `LieFlows/.../se3_test.py` | reactive-PD baseline path | R2 |
| `LieFlows/scripts/se3_svf/run_sim_c.py` | new — task/IC/obstacle/seed sweep | E3 |
| `franka/collect_demos.py` | new — kinesthetic demo collection | E4 prereq |
| `franka/run_hw1.py` | new — real-robot control loop (Controller → `FrankaClient`) | E4 |
| `franka/obstacle_localize.py` | new — AprilTag/mocap obstacle pose | E4 |
| `scripts/make_tables_figs.py` | new — `.tex` tables + paper figures | all |

---

## Timeline (7 weeks, 2026-05-18 → submit ~07/06)

```
W1 05/18-05/24  B1 flag + run_sim_a.py + metrics.py; S1 task_h branch;
                Franka rig bring-up + kinesthetic demo collection
W2 05/25-05/31  Run E1 main table + E2 ablations; HJ-PDE comparison
W3 06/01-06/07  Run E3 SE(3) sim; real-robot control loop + dry runs; E5 generality figures
W4 06/08-06/14  E4 HW-1 hardware experiment (2 days) + 60-s video shoot
W5 06/15-06/21  Consolidate numbers → tables/figures; write Method + Experiments
W6 06/22-06/28  Write Intro/Related/Conclusion; internal review
W7 06/29-07/06  Revise, polish, submit to RA-L
```

B3 CLF-DS (~2 d) slots into W1-W2 if timeline holds; first to cut if it slips.

---

## Risk register

| Risk | Trigger | Mitigation |
|---|---|---|
| Hardware time short | E4 can't finish 72 trials | drop to 1 obstacle position → 36 trials |
| B3 CLF-DS slips | `pylasaDS` integration > 2 d | submit with B0/B1; add B3 in revision |
| Real-robot loop unstable | `run_hw1.py` chatters | fall back to E3 sim numbers; keep one hardware video |
| Reviewer wants breadth | App 2/3/4 too thin | E5 figure + cite; offer appendix |
| Deadline slip | any phase late | RA-L rolling → push to late July |
