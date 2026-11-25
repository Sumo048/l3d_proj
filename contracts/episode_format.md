# Label episode format (v1, track A, 2026-11-24)

Produced by `python -m l3d.labels.generate`; consumed by track B (training) and track C (oracle plans, eval seeds).
One file per episode: `$L3D_DATA/data/labels/<task>/<level>/ep_<seed:07d>.npz` plus `.json` sidecar (same stem).
`level` = `L0` (clean, seen instances), `L1` (clean, held-out primary instance), `L2` (domain-randomized, seen instances).
A generation run is idempotent: an existing `.npz` for (task, level, seed) is skipped; files are written to `*.tmp` and renamed.

## Frames
All geometry in events/proprio is in the **robot base frame** (metres): `T_world_base` = embodiment `robot_pose` (aloha-agilex: p=(0,-0.65,0), q=(0.707,0,0,0.707) wxyz; one base shared by both arms). Convert with `l3d.frames`. Quaternions are wxyz.

## Sidecar `.json`
```
{ "format": 1, "task": str, "level": "L0|L1|L2", "seed": int, "config": "demo_clean|demo_randomized",
  "embodiment": "aloha-agilex", "instances": {"<category>": [ids]}, "instance_level": "L0|L1|excluded",
  "success": bool, "n_steps": int, "ctrl_hz": float, "events": [ContactEvent dict, ...],   # base frame, validated by l3d.events
  "event_info": [ {"arm", "skill", "start": step, "done": step, "end": step, "object": str} ... ],
  "cameras": {"left_camera": {"intrinsic": 3x3, "w": int, "h": int}, ...},
  "T_world_base": 4x4, "sim_steps_per_frame": int, "versions": {...} }
```
`ContactEvent.meta` carries provenance (`task`, `seed`, `source: oracle`, `object`, `instance`, `annotated_contact_id`, `start/done/end`). Executors must `strip_meta`.

## `.npz` arrays (T = number of recorded frames, one every `sim_steps_per_frame`=15 sim steps (250 Hz sim -> 16.7 Hz))
| key | shape | meaning |
|---|---|---|
| `qpos` | (T,14) | RoboTwin `joint_action.vector` = [left arm 6, left gripper(0..1), right arm 6, right gripper] **drive targets** (what `take_action(action, 'qpos')` consumes) |
| `qpos_real` | (T,14) | measured joint positions, gripper = normalized commanded value |
| `ee_pose` | (T,2,7) | per arm [left,right] gripper-reference pose (RoboTwin `get_*_ee_pose`: x forward, 0.12 m behind fingertip centre), BASE frame, [xyz, wxyz] |
| `tcp_pose` | (T,2,7) | fingertip-centre pose (RoboTwin `get_*_tcp_pose`), BASE frame |
| `gripper_width` | (T,2) | normalized open value 0..1 (RoboTwin convention) |
| `fingertips` | (T,2,2,3) | [arm][finger] fingertip positions, BASE frame (FK) |
| `action_qpos` | (T,14) | action at frame t in RoboTwin default (qpos) action space = `qpos[t+1]` (last frame repeats) |
| `action_ee` | (T,16) | ee action space [left xyz+wxyz, left grip, right xyz+wxyz, right grip], WORLD-frame pose as RoboTwin `take_action(...,'ee')` expects (= `ee_pose[t+1]` mapped to world) |
| `event_idx` | (T,2) | index into `events` active for [left,right] arm at frame t, -1 if that arm has no active event |
| `event_done` | (T,2) | 1 once the arm's active event passed its `done` step (goal reached: closure / release / stroke end), else 0 |
| `wrist_depth` | (T,H,W) uint16 | depth in mm of the wrist camera of the **acting arm** (0 = invalid/far). Absent with `--no-depth` |
| `wrist_arm` | (T,) int8 | which wrist camera (0 left,1 right) `wrist_depth[t]` came from, -1 if none |
| `wrist_cam2base` | (T,4,4) | wrist camera pose (OpenCV: x right, y down, z forward) in BASE frame |
| `intrinsic_wrist` | (3,3) | pinhole intrinsics (D435 320x240, fovy 37 deg) |
| `head_depth0` | (H,W) uint16 | head camera depth (mm) at frame 0 only (for VLM lifting reference), plus `head_cam2base0` (4,4), `head_intrinsic` (3,3) |
| `obj_pose` | (T,K,7) | world-frame poses of the K task objects named in sidecar `objects` (ground-truth, for tests/analysis only; not a policy input) |

Depth -> points: `p_cam = depth_m * K^-1 [u,v,1]`, `p_base = cam2base @ p_cam` (`l3d.frames.depth_to_base`).

## Event semantics (ContactEvent produced by the oracle)
* `grasp`: `contact_points` = 2 fingertip contact locations from simulator finger-object contacts at gripper closure (finger order: [lower, upper] along the gripper closing axis; falls back to annotated contact point +/- half finger gap when the simulator reports no contact, flagged `meta.contact_source`); `approach_dir` = gripper forward axis at the grasp pose; `target_point` = None. Segment = reach, close, lift. `done` = gripper closed.
* `move` (revised 2026-11-24): same fields as `place`, but the gripper stays closed (transport without release: `place_actor(is_open=False)` or `move_to_pose`). `done` = target reached.
* `place`: `contact_points` = [point on the held object (functional point if the expert uses one, else object origin) that must reach the target]; `target_point` = target position of that point; `approach_dir` = direction of the final approach (pre-place -> place pose). Segment = transport, lower, release (if any), retreat. `done` = object released / target pose reached (gripper open, or arm stopped when `is_open=False`).
* `press`: `contact_points` = [pressed point (simulator contact if any, else annotated)]; `approach_dir` = gripper forward axis; `target_point` = **where the pressed surface ends up** = `contact + (tcp_end - tcp_at_first_contact)` (contact plus the stroke displacement along the approach; NOT the TCP position at stroke end, which sits a finger-length above the surface). The VLM uses `contact + 0.02 m * approach_dir` (`l3d.vlm.prompts.PRESS_STROKE_M`). Executor P converts to a TCP goal as `tcp_at_contact + (target - contact)`. Labels written before 2026-11-25 stored the old TCP-at-stroke-end value; `l3d.labels.oracle.recompute_press_targets[_file]` migrates them (meta.press_target_def = surface_displaced marks new-style). `done` = stroke end.
* `move`: unused by the current train tasks (kept for the schema).
Dual-arm simultaneous events overlap in time; each arm has its own `event_idx` column.
