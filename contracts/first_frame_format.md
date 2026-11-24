# First-frame format (v1 PROPOSAL by track D, 2026-11-24; Track A/C produce, track D consumes)

Root: `$L3D_DATA/cache/first_frames/<task>/<frame_id>/` with `frame_id = L{level}_s{seed:06d}` (e.g. `L0_s000003`).
One directory per (task, level, seed) = the first observation after reset, BEFORE any robot motion.

Files
- `rgb.png`      uint8 HxWx3, the head/front camera used for the VLM (default 640x480 or larger; keep native aspect).
- `depth.npy`    float32 HxW, metres along the camera +z axis (z-depth, not ray length). 0 or NaN = invalid. Clean sim depth; noise is added by the consumer.
- `meta.json`    see below. This is the ONLY other file the VLM stack reads.

meta.json
```json
{
  "version": 1,
  "task": "place_empty_cup", "level": 0, "seed": 3,
  "instruction": "place the empty cup on the coaster",
  "image_size": [W, H],
  "K": [[fx,0,cx],[0,fy,cy],[0,0,1]],                 // pixel intrinsics of rgb.png and depth.npy (same grid)
  "cam_to_world": [[4x4]],                             // OpenCV camera convention (x right, y down, z forward) -> world. Track A converts from SAPIEN (x fwd, y left, z up).
  "world_to_base": {"left": [[4x4]], "right": [[4x4]]},// world -> robot base frame of each arm (the frame events use)
  "skills_available": ["grasp","place","press","move"] // optional; default all four
}
```
Rules
- No oracle information in any of these files (no object poses, ids, annotations, contact points). Oracle data for the same episode lives elsewhere (labels) and `l3d/vlm/plan.py` never opens it (tested).
- Extra debug fields must go in a sibling `oracle.json`, which plan.py ignores by construction (it only opens the three files above).
- Units metres. Matrices row-major, column vectors: p_base = world_to_base[arm] @ cam_to_world @ [X,Y,Z,1] with X,Y,Z = depth * K^-1 [u,v,1].
