# Reactive agent tools (v1, l3d/agent/)

The reasoner sees the CURRENT head-camera frame and emits ONE tool call per turn in Qwen format:
`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`. The controller runs it and appends the result (text, plus the
new image for `look`). Only the newest image is ever sent; older images become a text note. Budget: `--max-turns`
(default 12) and `--max-wall-s`. One JSONL trace line per step: `turn, tool, args, result, ok, oracle, wall_s, llm_s, t,
reasoner_text` (+ task/level/seed). Turn 0 is the controller's own initial `look`. The one-shot path (l3d/vlm/plan.py)
is unchanged and stays E2's baseline.

Tools see only RGB, depth, camera parameters and the robot's own gripper state (`Backend` in l3d/agent/tools.py).
Geometry goes through l3d/vlm/lift.py -> l3d/frames.py. All coordinates the reasoner handles are image pixels `[u,v]`
(u right, v down, of the latest `look()`) or robot-base-frame metres.

| tool | input | output |
|---|---|---|
| `look()` | none | image + size; refreshes depth/K/camera pose |
| `point(query)` | free-text region description | `points [[u,v],...]` from the pointer on the current image (re-looks silently if the scene changed) |
| `lift(pixels, arm="left")` | `[[u,v],...]` of the latest look | `points_base [[x,y,z]\|null,...]` (null = no valid depth / outside image). Error if a skill ran since the last look |
| `surface_normal(pixel, arm="left")` | `[u,v]` | `{normal_base, approach_dir}` (unit, base frame; approach_dir pushes into the surface) |
| `execute_skill(skill, arm, contact_points, approach_dir, target_point=None)` | skill in grasp/place/press/move; 1-2 base-frame points; `approach_dir` = named option (`from_above`, `from_image_left`, `from_image_right`, `from_camera_side`, `from_far_side`) or a base-frame vector; target required for place/move (press defaults to contact + 2 cm along approach) | `done` / `failed:<reason>` / `timeout` + `gripper left=.. right=..` (0 closed..1 open). Builds a ContactEvent (mask: closing_axis iff 2 grasp points, approach_dir, target_point iff given) and runs it with the chosen executor (H default; P or L-geom via `--executor`) until the executor reports done, fails, or hits the per-skill step/wall cap |
| `check_success()` | none | `success=<bool>`. ORACLE (simulator flag). Listed to the reasoner only with `--allow-success-check`; every use is logged (`oracle: true` in the trace, `oracle_uses` in the row) |
| `done(reason)` | one sentence | ends the episode |

Errors (bad args, stale pixels, unknown tool, unparsable reply) are returned as text and cost a turn; they never raise.

Result rows (`l3d.agent.rollout_reactive`, same file semantics as l3d.eval.rollout: append+fsync per episode, skip done,
key = task, level, seed, executor, noise 0, fields all, plan_source `reactive`, model_tag): the usual rollout columns plus
`n_turns, n_skill_calls, tool_counts, stop_reason (done|max_turns|max_wall|reasoner_error), done_reason, oracle_uses,
allow_success_check, trace, gif`. `success` is read by the harness from the simulator after the episode.
