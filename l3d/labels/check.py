"""Label test (track A part): python -m l3d.labels.check --task T [--n 20] [--level L0]
(1) every event validates against l3d.events; (2) grasp contact points within 5 mm of the object surface
(mesh at the object pose of the done frame); (3) labelled arm == arm whose joints moved most during the event;
(4) event_idx consistent. Press contact distances are reported only (annotated point may sit slightly above the surface).
The P-replay part of the label test (oracle events through executor P) lives in track C and uses oracle.get_plan."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from l3d import frames as F
from l3d.events import ContactEvent

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
ARMS = ("left", "right")


def _mesh_for(obj):
    import trimesh
    src = obj.get("source") or {}
    name, mid = src.get("modelname"), src.get("model_id")
    if name is None:
        return None
    base = os.path.join(L3D_DATA, "assets", "objects", name)
    for sub in ("collision", "visual"):
        p = os.path.join(base, sub, f"base{mid}.glb")
        if os.path.exists(p):
            m = trimesh.load(p, force="mesh")
            sc = obj.get("scale") or [1, 1, 1]
            m.apply_scale(np.array(sc))
            return m
    return None


def surface_dist(mesh, pts_world, obj_pose_world):
    import trimesh
    m = mesh.copy()
    m.apply_transform(F.pose_to_mat(obj_pose_world))
    _, d, _ = trimesh.proximity.closest_point(m, np.atleast_2d(pts_world))
    return d


def check_episode(prefix, tol=0.005):
    side = json.load(open(prefix + ".json"))
    z = np.load(prefix + ".npz")
    T_wb = np.array(side["T_world_base"])
    res = {"seed": side["seed"], "ok": True, "msgs": [], "contact_dists": [], "fallback": 0}
    events = [ContactEvent.from_dict(e) for e in side["events"]]  # validates
    for k, (e, inf) in enumerate(zip(events, side["event_info"])):
        a = ARMS.index(e.arm)
        s, en = inf["start"], inf["end"]
        mv = [np.abs(np.diff(z["qpos"][s:en, 7 * i:7 * i + 6], axis=0)).sum() for i in range(2)]
        if int(np.argmax(mv)) != a:
            res["ok"] = False
            res["msgs"].append(f"event {k} arm {e.arm} but arm {ARMS[int(np.argmax(mv))]} moved more")
        if not (z["event_idx"][s:en, a] == k).all():
            res["ok"] = False
            res["msgs"].append(f"event {k} event_idx inconsistent")
        if e.skill in ("grasp", "press"):
            if e.meta.get("contact_source") == "fingertip_fk":
                res["fallback"] += 1
            idx = [i for i, o in enumerate(side["objects"]) if o["name"] == e.meta.get("object")]
            if not idx:
                continue
            mesh = _mesh_for(side["objects"][idx[0]])
            if mesh is None:
                continue
            P = F.base_to_world_points(np.array(e.contact_points), T_wb)
            d = np.min(np.stack([surface_dist(mesh, P, z["obj_pose"][inf["done"], i]) for i in idx]), axis=0)
            res["contact_dists"] += d.tolist()
            if e.skill == "grasp" and (d > tol).any():
                res["ok"] = False
                res["msgs"].append(f"event {k} grasp contact {d.round(4).tolist()} m from surface (> {tol})")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--level", default="L0")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--root", default=os.path.join(L3D_DATA, "data", "labels"))
    a = ap.parse_args(argv)
    d = os.path.join(a.root, a.task, a.level)
    pre = sorted(os.path.join(d, f[:-4]) for f in os.listdir(d) if f.endswith(".npz") and f.startswith("ep_") and ".tmp" not in f)[:a.n]
    rs = [check_episode(s) for s in pre]
    allc = np.array([x for r in rs for x in r["contact_dists"]])
    nok = sum(r["ok"] for r in rs)
    med = np.median(allc) if len(allc) else float("nan")
    mx = allc.max() if len(allc) else float("nan")
    print(f"{a.task} {a.level}: {nok}/{len(rs)} episodes pass; contact-to-surface dist (m): median={med:.4f} "
          f"max={mx:.4f} n={len(allc)}; fingertip_fk fallbacks={sum(r['fallback'] for r in rs)}")
    for r in rs:
        for m in r["msgs"]:
            print(f"  seed {r['seed']}: {m}")
    return 0 if rs and nok == len(rs) else 1


if __name__ == "__main__":
    sys.exit(main())
