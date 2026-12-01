"""C3 step 3: failure attribution per VLM-plan episode, plus success tables by arm and executor.

  python -m l3d.vlm.attribution --level L0 [--out $L3D_DATA/results/c3]

For each VLM-plan episode (results/eval/e2_<level>/<EX>_<arm>_<task>.jsonl, valid rows only):
  success                 the episode succeeded;
  target_not_visible      failed, and the oracle's first contact centre or any target point projects outside the
                          head-camera image (or behind it) on that seed's first frame;
  spec_failure            failed, visible, and the same executor on the ORACLE spec succeeded on that seed
                          (oracle file: e1_<level>/P_<task> for P, e1_<level>_v2/H_<task> for H);
  execution_failure       failed, visible, and the same executor on the oracle spec also failed;
  unpaired_failure        failed, visible, no valid oracle episode for that seed.
Each row also carries the frame's spec error (centre/target, from spec_error) so a spec failure can be read against
how far off the spec was. Writes attribution_<level>.jsonl / .json / .md.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
from typing import Dict, Optional

import numpy as np

from l3d.vlm.spec_error import ARMS, L3D_DATA, oracle_events

RES = os.path.join(L3D_DATA, "results", "ev" "al")
ORACLE_FILE = {"P": "e1_{level}/P_{task}.jsonl", "H": "e1_{level}_v2/H_{task}.jsonl"}
CATS = ("success", "spec_failure", "execution_failure", "target_not_visible", "unpaired_failure")


def load_rows(path: str) -> Dict[int, dict]:
    if not os.path.exists(path):
        return {}
    out = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            if r.get("valid", True):
                out[int(r["seed"])] = r
    return out


def visible(task: str, level: str, s: int) -> Optional[bool]:
    """True if every oracle contact centre and target point projects inside the head image (first frame)."""
    d = os.path.join(L3D_DATA, "cache", "first_frames", task, level, f"{level}_s{s:06d}")
    gt = oracle_events(task, level, s)
    if gt is None or not os.path.exists(os.path.join(d, "meta.json")):
        return None
    m = json.load(open(os.path.join(d, "meta.json")))
    K = np.array(m["K"], float)
    w, h = m["image_size"] if "image_size" in m else (320, 240)
    T_cw = np.linalg.inv(np.array(m["cam_to_world"], float))
    pts = []
    for e in gt:
        pts.append(np.mean(np.array(e.contact_points, float), 0))
        if e.target_point is not None:
            pts.append(np.array(e.target_point, float))
    for p_b in pts:
        W2B = np.array(m["world_to_base"][e.arm], float)
        p_w = np.linalg.inv(W2B) @ np.append(p_b, 1.0)
        pc = T_cw @ p_w
        if pc[2] <= 0:
            return False
        u, v = (K @ pc[:3])[:2] / (K @ pc[:3])[2]
        if not (0 <= u < w and 0 <= v < h):
            return False
    return True


def spec_errors(level: str) -> Dict[tuple, dict]:
    p = os.path.join(L3D_DATA, "results", "c3", f"spec_error_{level}_frames.jsonl")
    out = {}
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            out[(r["arm"], r["task"], r["frame"])] = r
    return out


def run(level: str):
    se = spec_errors(level)
    rows = []
    for path in sorted(glob.glob(os.path.join(RES, f"e2_{level}", "*_*_*.jsonl"))):
        base = os.path.basename(path)[:-6]
        ex, rest = base.split("_", 1)
        arm = next((a for a in ARMS if rest.startswith(a + "_")), None)
        if ex not in ORACLE_FILE or arm is None:
            continue
        task = rest[len(arm) + 1:]
        orc = load_rows(os.path.join(RES, ORACLE_FILE[ex].format(level=level, task=task)))
        for s, r in sorted(load_rows(path).items()):
            fid = f"{level}_s{s:06d}"
            vis = visible(task, level, s)
            if r["success"]:
                cat = "success"
            elif vis is False:
                cat = "target_not_visible"
            elif s in orc:
                cat = "spec_failure" if orc[s]["success"] else "execution_failure"
            else:
                cat = "unpaired_failure"
            e = se.get((arm, task, fid), {})
            rows.append(dict(executor=ex, arm=arm, task=task, seed=s, category=cat, visible=vis,
                             oracle_success=None if s not in orc else bool(orc[s]["success"]),
                             centre_err=e.get("centre"), target_err=e.get("target"), arm_ok=e.get("arm_ok"),
                             error=r.get("error")))
    return rows


def tables(rows):
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[(r["executor"], r["arm"])][r["category"]] += 1
    summ = {}
    for (ex, arm), c in sorted(by.items()):
        n = sum(c.values())
        summ[f"{ex}/{arm}"] = dict(n=n, success=c["success"], rate=c["success"] / n if n else None,
                                   **{k: c[k] for k in CATS if k != "success"})
    # paired success difference vs full, per executor, bootstrap over episodes
    paired = {}
    idx = {(r["executor"], r["arm"], r["task"], r["seed"]): r for r in rows}
    rng = np.random.default_rng(0)
    for ex in sorted({r["executor"] for r in rows}):
        for other in ("nolift", "2d"):
            d = [int(idx[(ex, "full", t, s)]["category"] == "success") - int(r["category"] == "success")
                 for (e, a, t, s), r in idx.items() if e == ex and a == other and (ex, "full", t, s) in idx]
            if d:
                d = np.array(d)
                bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
                paired[f"{ex}: full - {other}"] = dict(n=len(d), mean_diff=float(d.mean()),
                                                       ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    return summ, paired


def markdown(summ, paired, level):
    L = [f"## C3 attribution: VLM-plan episodes by executor and arm ({level}, screening)", "",
         "| executor / arm | episodes | success | spec failure | execution failure | target not visible | unpaired |",
         "|---|---|---|---|---|---|---|"]
    for k, s in summ.items():
        L.append(f"| {k} | {s['n']} | {s['success']} ({100 * s['rate']:.0f}%) | {s['spec_failure']} | "
                 f"{s['execution_failure']} | {s['target_not_visible']} | {s['unpaired_failure']} |")
    L += ["", "Paired success difference (full minus other arm), 95% bootstrap CI over episodes:", "",
          "| comparison | n | diff (pts) | CI |", "|---|---|---|---|"]
    for k, p in paired.items():
        L.append(f"| {k} | {p['n']} | {100 * p['mean_diff']:+.1f} | [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    ap.add_argument("--out", default=os.path.join(L3D_DATA, "results", "c3"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = run(a.level)
    summ, paired = tables(rows)
    with open(os.path.join(a.out, f"attribution_{a.level}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(dict(summary=summ, paired=paired), open(os.path.join(a.out, f"attribution_{a.level}.json"), "w"), indent=1)
    md = markdown(summ, paired, a.level)
    open(os.path.join(a.out, f"attribution_{a.level}.md"), "w").write(md)
    print(md)
    vis = [visible(t, a.level, int(f.split("_s")[1])) for t in sorted(os.listdir(os.path.join(L3D_DATA, "cache", "first_frames")))
           for f in os.listdir(os.path.join(L3D_DATA, "cache", "first_frames", t, a.level))]
    vis = [v for v in vis if v is not None]
    print(f"frames with every oracle contact/target inside the head image: {sum(vis)}/{len(vis)}")


if __name__ == "__main__":
    main()
