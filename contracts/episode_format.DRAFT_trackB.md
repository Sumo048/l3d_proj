# Episode format (PROVISIONAL, Track B). Superseded by Track A's contracts/episode_format.md if it appears.
Single adapter: `l3d/data/format.py` (load_episode / save_episode). Mock generator: `l3d/data/mock.py`.

One `ep_XXXX.npz` per episode, T steps (obs at step t is the state BEFORE applying action t):
- `qpos` [T,14] f32: [left 6 joints, left gripper, right 6 joints, right gripper]
- `ee_pose` [T,2,9] f32: per arm (left,right), robot-base frame: pos(3) + 6D rotation (first two columns of R, flattened)
- `gripper` [T,2] f32: widths
- `action` [T,14] f32: RoboTwin default action space assumed absolute joint targets (same layout as qpos)
- `pcd` [T,N,3] f16 (L-geom only): wrist cloud of the arm acting in the CURRENT event, gripper frame, within 15 cm
- `events` str: JSON `l3d.events.dump_plan` of the ordered plan (oracle events; meta may be present, never read)
- `bounds` [K+1] int: hindsight segmentation, event k active on steps [bounds[k], bounds[k+1])

Runtime obs dict (LearnedExecutorPolicy.act): `qpos`, `ee_pose`, `gripper`, and `pcd` [N,3] for L-geom.
Returns action chunk [8,14] (horizon 16, first 8 executed).
