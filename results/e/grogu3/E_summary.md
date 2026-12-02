# Chunk E: reactive vs one-shot VLM, planner P, L0 (screening, grogu, 2026-12-02)

Run on grogu-2-5 (8x RTX A6000, CMU), branch exp/e-grogu at 0c1b20e, run id grogu3. A third simulator install
(neither Delta nor trinity): compare numbers only within this run.

**Reactive 30/42 (71%) vs one-shot 26/42 (62%) on the same 42 seeds: +9.5 pp [-2.4, +21.4] (paired bootstrap over
seeds, 10,000 resamples), not significant.** Discordant pairs: reactive wins 6, one-shot wins 2. 14 of the 30 reactive
successes came after at least one failed skill call, i.e. after re-planning.

## Setup
- Tasks click_bell, press_stapler, place_object_stand; seed indices 0:20; L0. Seeds whose object instance belongs to
  L1 are invalid in both arms, leaving 42 valid pairs (12 / 15 / 15).
- Same VLM for both arms: Qwen3.6-27B-FP8 reasoner (GPU 0) + Embodied-R1.5 pointer (GPU 1), vLLM 0.32.0, greedy, the
  corrected arm prompt. Executor P (planner, no checkpoint).
- One-shot: one plan from the first frame (l3d.vlm.plan --arm full), then P (l3d.eval.rollout --plan_source vlm).
  Run here, on the same sim and the same prompt version as reactive, so this pair has no armfix/prompt-version caveat.
- Reactive: l3d.agent.rollout_reactive, tools look / point / lift / surface_normal / execute_skill / done, max 10 turns,
  420 s reasoner budget, check_success tool off (no oracle use: oracle_uses = 0 in every row).
- E1: mock smoke (scripted reasoner, real simulator) passed; 42 reactive GIFs written to
  $L3D_DATA/results/gifs/reactive/grogu3/ on grogu (310 MB, not in git).

## Results (valid paired seeds)

| task | n | one-shot P | reactive P | reactive skill calls, median | looks, median | failed skill calls (reactive, total) |
|---|---|---|---|---|---|---|
| click_bell | 12 | 10 | 12 | 2 | 3 | 11 |
| press_stapler | 15 | 9 | 12 | 1 | 2 | 14 |
| place_object_stand | 15 | 7 | 6 | 2 | 3 | 0 |
| all | 42 | 26 (62%) | 30 (71%) | | | |

What re-planning recovered: 4 of the 5 one-shot failures it fixed were `plan_fail:no_feasible_orientation` on a press
(click_bell s1; press_stapler s0, s1, s8): the reactive controller retried with a new point or approach. On
place_object_stand both skills always report "done", so the controller never sees a failure to react to; reactive
gains nothing there (6 vs 7; it lost s4 and s15 and won s18).

## Two harness bugs fixed before these numbers (both in the reactive code on dev 63849f4; the Delta run has them)
1. `SimBackend.run_event` never reset RoboTwin's `env.plan_success`. `Base_Task.move()` returns False at once while it
   is False, so after the first failed skill every later skill failed at its first motion (retries ended in
   `plan_fail:close_for_press` in 0.08 s). Fixed in 9f7c56b (flag cleared around each skill call; a failed plan does not
   move the arm).
2. The reactive harness read success only at episode end, after the arm retracted; the one-shot harness checks after
   every planner segment, so a press counts at the bottom of its stroke. Run grogu2 (fix 1 only) scored reactive 0/10
   with all 4 click_bell episodes ending in a completed press. Fixed in 0c1b20e (harness callback latches
   `eval_success` per segment; the agent never sees it).

## Caveats
- Screening, 42 pairs, one sim install; the CI includes 0.
- Cost: reactive episodes take a median 47-60 s per task (reasoner turns included); one-shot rollouts take a median
  0.8-1.8 s after a one-time plan per frame.

## Files
reactive_grogu3_<task>.jsonl (+ _traces/), oneshot_P_full_<task>.jsonl, vlm_plan_<task>_L0.jsonl (one-shot plans),
scripts/e_grogu.sh (the run script).
