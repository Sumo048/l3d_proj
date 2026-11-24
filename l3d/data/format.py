"""Episode-format adapter: the ONLY file that knows the on-disk layout. If Track A's contracts/episode_format.md
differs from the provisional one (contracts/episode_format.DRAFT_trackB.md), change load_episode/save_episode here.

Provisional layout: one ep_*.npz per episode, T steps, 14-D joint-space action (RoboTwin aloha-agilex:
[left 6 joints, left grip, right 6 joints, right grip]).
  qpos [T,14] f32; ee_pose [T,2,9] f32 (base frame, per arm: pos3 + 6D rot = first two columns of R);
  gripper [T,2] f32 (widths); action [T,14] f32 (absolute joint target at step t);
  pcd [T,N,3] f16 optional (acting arm wrist cloud, gripper frame, <=15cm; 'acting' = arm of the current event);
  events (str, JSON via l3d.events.dump_plan); bounds [K+1] int (hindsight segmentation: event k active in [bounds[k], bounds[k+1])).
"""
from __future__ import annotations
import glob, os
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from l3d.events import ContactEvent, dump_plan, load_plan


@dataclass
class Episode:
    qpos: np.ndarray
    ee_pose: np.ndarray
    gripper: np.ndarray
    action: np.ndarray
    events: List[ContactEvent]
    bounds: np.ndarray
    pcd: Optional[np.ndarray] = None
    name: str = ""

    def __len__(self): return len(self.qpos)

    def proprio(self):  # [T,34]
        T = len(self.qpos)
        return np.concatenate([self.qpos, self.ee_pose.reshape(T, -1), self.gripper], 1).astype(np.float32)


def load_episode(path) -> Episode:
    z = np.load(path, allow_pickle=False)
    return Episode(z["qpos"], z["ee_pose"], z["gripper"], z["action"], load_plan(str(z["events"])), z["bounds"].astype(int),
                   z["pcd"] if "pcd" in z.files else None, os.path.basename(path))


def save_episode(path, ep: Episode):
    d = dict(qpos=ep.qpos.astype(np.float32), ee_pose=ep.ee_pose.astype(np.float32), gripper=ep.gripper.astype(np.float32),
             action=ep.action.astype(np.float32), events=np.array(dump_plan(ep.events)), bounds=np.asarray(ep.bounds, int))
    if ep.pcd is not None:
        d["pcd"] = ep.pcd.astype(np.float16)
    np.savez_compressed(path, **d)


def list_episodes(d) -> List[str]:
    return sorted(glob.glob(os.path.join(d, "ep_*.npz")))
