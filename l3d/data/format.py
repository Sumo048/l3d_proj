"""Training-cache episode (written by l3d.data.convert, read by dataset). The REAL label format is
contracts/episode_format.md; this file only describes the cache derived from it (one npz per label episode).

Cache keys (T frames): proprio [T,34] = qpos(14) + ee_pose 2x9 (pos + 6D rot) + gripper(2), all from l3d.obs.episode_obs;
pcd [T,N,3] f16 + pcd_valid [T] + pcd_arm [T] (from l3d.obs.sample_pcd); action [T,14] = action_qpos;
events (JSON str, meta stripped); cur/nxt [T,2] int16: per arm, index into events of the current / next event of that
arm (pointer semantics: current = first event of the arm not yet done, -1 none); done_step [T,2]: frame at which the
current event is done (from event_done), -1 if none; meta_* provenance (source file, git rev, task, level, seed, instance_level).
"""
from __future__ import annotations
import glob, os
from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np
from l3d.events import ContactEvent, load_plan


@dataclass
class CacheEpisode:
    proprio: np.ndarray
    pcd: np.ndarray
    pcd_valid: np.ndarray
    pcd_arm: np.ndarray
    action: np.ndarray
    events: List[ContactEvent]
    cur: np.ndarray
    nxt: np.ndarray
    done_step: np.ndarray
    name: str = ""
    meta: Dict[str, str] = field(default_factory=dict)

    def __len__(self): return len(self.proprio)


def load_cache(path) -> CacheEpisode:
    z = np.load(path, allow_pickle=False)
    meta = {k[5:]: str(z[k]) for k in z.files if k.startswith("meta_")}
    return CacheEpisode(z["proprio"], z["pcd"], z["pcd_valid"], z["pcd_arm"], z["action"], load_plan(str(z["events"])),
                        z["cur"].astype(int), z["nxt"].astype(int), z["done_step"].astype(int), os.path.basename(path), meta)


def list_cache(d) -> List[str]:
    return sorted(glob.glob(os.path.join(d, "**", "ep_*.npz"), recursive=True))
