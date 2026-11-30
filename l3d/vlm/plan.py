"""Offline VLM plan cache: first frames -> reasoner skeleton -> pointer pixels -> 3D ContactEvents.

  python -m l3d.vlm.plan --frames $L3D_DATA/cache/first_frames/<task>/ --out $L3D_DATA/cache/vlm_plans/<task>.jsonl [--smoke]
        [--launch | --reasoner-url URL --pointer-url URL] [--stage reasoner|pointer|assemble|all]

INPUT ISOLATION: the only files read per frame are rgb.png, depth.npy, meta.json (see load_frame). Nothing else
in the frame directory (e.g. oracle.json) is ever opened; tests/test_vlm_plan.py enforces this.
Caching: raw model texts go to <out>.raw/<frame_id>.json (keyed by prompt hash); finished plans are lines of <out>
keyed by frame_id. Existing entries are never recomputed. Two-phase (reasoner then pointer) so that a single GPU can
serve one model at a time (--launch starts/stops each server in turn).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from l3d.events import SKILLS, ContactEvent
from l3d.vlm import lift, prompts

FRAME_FILES = ("rgb.png", "depth.npy", "meta.json")  # the complete VLM-side input surface


@dataclass
class Frame:
    frame_id: str
    rgb: np.ndarray
    depth: np.ndarray
    meta: dict


ARM_SUFFIX = {"full": "", "nolift": "_nolift", "2d": "_2d"}
NO_DEPTH_FRAME_FILES = ("rgb.png", "meta.json")  # input surface of the arms that must not see depth


def load_frame(d: str, with_depth: bool = True) -> Frame:
    from PIL import Image
    rgb = np.asarray(Image.open(os.path.join(d, "rgb.png")).convert("RGB"))
    depth = np.load(os.path.join(d, "depth.npy")) if with_depth else None  # arms nolift / 2d never open it
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    return Frame(os.path.basename(os.path.normpath(d)), rgb, depth, meta)


def list_frames(root: str, need=FRAME_FILES) -> List[str]:
    return sorted(os.path.join(root, x) for x in os.listdir(root)
                  if all(os.path.exists(os.path.join(root, x, f)) for f in need))


def arm_out_path(base_out: str, arm: str) -> str:
    """<name>.jsonl -> <name>_nolift.jsonl / <name>_2d.jsonl (full: unchanged)."""
    if arm == "full" or base_out.endswith(ARM_SUFFIX[arm] + ".jsonl"):
        return base_out
    root = base_out[:-6] if base_out.endswith(".jsonl") else base_out
    return root + ARM_SUFFIX[arm] + ".jsonl"


def _key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode()).hexdigest()[:12]


class RawCache:
    def __init__(self, path: str):
        self.path = path
        self.d: Dict[str, str] = json.load(open(path)) if os.path.exists(path) else {}

    def get(self, prompt: str, fn: Optional[Callable[[], str]]) -> str:
        k = _key(prompt)
        if k not in self.d:
            if fn is None:
                raise LookupError("not cached")
            self.d[k] = fn()
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump(self.d, open(tmp, "w"))
            os.replace(tmp, self.path)
        return self.d[k]


def _reasoner_call(fr: Frame, cache: RawCache, client) -> List[dict]:
    skills = fr.meta.get("skills_available", list(SKILLS))
    p = prompts.reasoner_prompt(fr.meta["instruction"], skills)
    fn = None if client is None else (lambda: client.chat(fr.rgb, p, system=prompts.REASONER_SYSTEM, max_tokens=1500))
    return prompts.parse_reasoner(cache.get(p, fn), skills)


def _point(fr: Frame, cache: RawCache, client, prompt: str):
    fn = None if client is None else (lambda: client.chat(fr.rgb, prompt, max_tokens=512, temperature=0.0))
    H, W = fr.rgb.shape[:2]
    return prompts.parse_points(cache.get(prompt, fn), W, H)


def point_requests(ev: dict, last_obj_grasped: bool) -> Dict[str, str]:
    """Pointer prompts needed for one reasoner event."""
    req = {}
    if ev["skill"] in ("grasp", "press"):
        req["centre"] = prompts.point_prompt_centre(ev["object"], ev["part"], ev["skill"])
        if ev["skill"] == "grasp" and ev["two_fingers"]:
            req["fingers"] = prompts.point_prompt_fingers(ev["object"], ev["part"])
    if ev["skill"] in ("place", "move") and ev["target"]:
        req["target"] = prompts.point_prompt_target(ev["target"])
    if ev["skill"] in ("place", "move") and not last_obj_grasped:
        req["centre"] = prompts.point_prompt_centre(ev["object"], ev["part"], "grasp")
    return req


def run_reasoner(fr: Frame, rawc: RawCache, client) -> List[dict]:
    return _reasoner_call(fr, rawc, client)


def run_pointer(fr: Frame, rawc: RawCache, client) -> None:
    held = set()
    for ev in _reasoner_call(fr, rawc, None):
        for p in point_requests(ev, ev["arm"] in held).values():
            _point(fr, rawc, client, p)
        if ev["skill"] == "grasp":
            held.add(ev["arm"])


def assemble(fr: Frame, rawc: RawCache, depth_noise: float = 0.0, win: int = 5, mode: str = "full") -> dict:
    """Build the plan from cached raw outputs (no model calls, no oracle).
    mode "full": median depth lift. mode "2d": camera ray x table plane (depth.npy never touched; no surface normal)."""
    assert mode in ("full", "2d")
    # the 2d arm always assumes the NOMINAL table height: at L2 the true height is randomised (+-3 cm) and reading
    # it from the simulator would hand the flat-world baseline the information it is meant to lack (A3)
    z_table = lift.DEFAULT_TABLE_Z
    m = fr.meta
    K = np.array(m["K"])
    c2w = np.array(m["cam_to_world"])
    rng = np.random.default_rng(int(m.get("seed", 0)) + 12345)
    rec = dict(frame_id=fr.frame_id, task=m.get("task"), level=m.get("level"), seed=m.get("seed"),
               instruction=m["instruction"], status="ok", events=[])
    if mode != "full":
        rec["arm"] = mode
    try:
        sk = _reasoner_call(fr, rawc, None)
    except Exception as e:  # unparsable reasoner output
        rec.update(status=f"reasoner_fail: {e}")
        return rec
    grasp_centre: Dict[str, list] = {}
    for ev in sk:
        w2b = np.array(m["world_to_base"][ev["arm"]])

        def lift_uv(uv):
            if mode == "2d":
                return lift.lift_pixel_table(K, c2w, w2b, uv[0], uv[1], z_table)
            return lift.lift_pixel(fr.depth, K, c2w, w2b, uv[0], uv[1], win, depth_noise, rng)

        pix: Dict[str, object] = {}
        req = point_requests(ev, ev["arm"] in grasp_centre)
        try:
            pts = {k: _point(fr, rawc, None, p) for k, p in req.items()}
        except LookupError:
            rec.update(status="pointer_missing")
            return rec
        ok = True
        centre3 = None
        if "centre" in pts and pts["centre"]:
            pix["centre"] = pts["centre"][0]
            centre3 = lift_uv(pix["centre"])
        cps, closing = None, False
        if ev["skill"] == "grasp":
            f = pts.get("fingers", [])
            if len(f) >= 2:
                f3 = [lift_uv(f[0]), lift_uv(f[1])]
                if all(x is not None for x in f3) and 0.005 < np.linalg.norm(np.subtract(f3[0], f3[1])) < 0.15:
                    cps, closing = f3, True
                    pix["fingers"] = f[:2]
            if cps is None and centre3 is not None:
                cps = [centre3]
            if cps is not None:
                grasp_centre[ev["arm"]] = np.mean(cps, 0).tolist()
        elif ev["skill"] == "press":
            cps = [centre3] if centre3 is not None else None
        else:  # place / move: point on held object that should reach the target
            cg = grasp_centre.get(ev["arm"]) or centre3
            cps = [cg] if cg is not None else None
        target3 = None
        if ev["skill"] in ("place", "move"):
            if "target" in pts and pts["target"]:
                pix["target"] = pts["target"][0]
                target3 = lift_uv(pix["target"])
            if target3 is None:
                ok = False
        if cps is None or any(c is None for c in cps):
            ok = False
        if not ok:
            rec.update(status=f"lift_fail:{ev['skill']}:{ev['object']}")
            return rec
        # approach direction
        cuv = pix.get("centre") or (pix.get("fingers") or [None])[0]
        n_cam = lift.surface_normal_cam(fr.depth, K, *cuv) if (mode == "full" and ev["approach"] == "surface_normal" and cuv) else None
        if ev["skill"] in ("place", "move"):
            ev_ap = "from_above" if ev["approach"] == "surface_normal" else ev["approach"]
        else:
            ev_ap = ev["approach"]
        d_w = lift.approach_dir_world(ev_ap, c2w, n_cam)
        ad = lift.to_base_dir(d_w, w2b)
        if ev["skill"] == "press":
            target3 = (np.array(cps[0]) + prompts.PRESS_STROKE_M * np.array(ad)).tolist()  # contact + assumed stroke (2 cm): where the pressed surface ends up
        ce = ContactEvent(
            skill=ev["skill"], arm=ev["arm"], contact_points=cps, approach_dir=ad, target_point=target3,
            mask=dict(closing_axis=closing, approach_dir=True, target_point=target3 is not None, waypoints=False),
            meta=dict(source="vlm" if mode == "full" else "vlm_2d", task=m.get("task"), frame_id=fr.frame_id, object=ev["object"], part=ev["part"],
                      target_text=ev["target"], approach_option=ev_ap, press_stroke_m=(prompts.PRESS_STROKE_M if ev["skill"] == "press" else None),
                      pix={k: v for k, v in pix.items()}),
        ).validate()
        rec["events"].append(ce.to_dict())
    return rec


def done_ids(path: str) -> set:
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["frame_id"] for l in open(path) if l.strip()}


def run(frames_dir: str, out: str, stage: str = "all", reasoner=None, pointer=None, smoke: bool = False,
        depth_noise: float = 0.0, log=print, launcher=None, arm: str = "full") -> None:
    """arm full: reasoner -> pointer -> depth lift. nolift: reasoner writes 3D points (no pointer/depth/lift).
    2d: full system's raw reasoner+pointer cache (<name>.jsonl.raw, shared) lifted to the table plane, no depth."""
    from l3d.vlm import arms
    assert arm in ARM_SUFFIX
    dirs = list_frames(frames_dir, FRAME_FILES if arm == "full" else NO_DEPTH_FRAME_FILES)
    if smoke:
        dirs = dirs[:1]
    done = done_ids(out)
    todo = [d for d in dirs if os.path.basename(d) not in done]
    log(f"{len(dirs)} frames, {len(done)} already in {out}, {len(todo)} to do")
    if not todo:
        return
    rawdir = out + ".raw"
    if arm == "2d" and out.endswith("_2d.jsonl"):
        rawdir = out[:-len("_2d.jsonl")] + ".jsonl.raw"  # same pointer pixels as the full system
    frames = [load_frame(d, with_depth=(arm == "full")) for d in todo]
    caches = {fr.frame_id: RawCache(os.path.join(rawdir, fr.frame_id + ".json")) for fr in frames}
    if stage in ("reasoner", "all"):
        with (launcher("reasoner", reasoner) if launcher else _nullctx(reasoner)) as cl:
            for fr in frames:
                try:
                    if arm == "nolift":
                        arms.run_nolift_reasoner(fr, caches[fr.frame_id], cl)
                    else:
                        run_reasoner(fr, caches[fr.frame_id], cl)
                except ValueError:
                    pass  # unparsable; assemble records reasoner_fail
    if stage in ("pointer", "all") and arm != "nolift":
        with (launcher("pointer", pointer) if launcher else _nullctx(pointer)) as cl:
            for fr in frames:
                try:
                    run_pointer(fr, caches[fr.frame_id], cl)
                except ValueError:
                    pass  # reasoner output unparsable; assemble() records the failure
    if stage in ("assemble", "all"):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "a") as f:
            for fr in frames:
                rec = (arms.assemble_nolift(fr, caches[fr.frame_id]) if arm == "nolift"
                       else assemble(fr, caches[fr.frame_id], depth_noise, mode=("2d" if arm == "2d" else "full")))
                if rec["status"] in ("pointer_missing", "reasoner_missing"):
                    log(f"{fr.frame_id}: pointer stage incomplete, not written")
                    continue
                f.write(json.dumps(rec) + "\n")
                log(f"{fr.frame_id}: {rec['status']} events={[(e['skill'], e['arm']) for e in rec['events']]}")


class _nullctx:
    def __init__(self, v):
        self.v = v

    def __enter__(self):
        return self.v

    def __exit__(self, *a):
        return False


class _ServerCtx:
    """--launch: start vLLM for one model, yield a Client, always stop the server."""

    def __init__(self, which, port, thinking=None):
        self.which, self.port, self.thinking = which, port, thinking

    def __enter__(self):
        from l3d.vlm import serve
        self.proc = serve.start(self.which, self.port)
        url = f"http://127.0.0.1:{self.port}/v1"
        serve.wait_ready(url, proc=self.proc)
        return serve.Client(url, serve.MODELS[self.which]["served"], self.thinking)

    def __exit__(self, *a):
        self.proc.terminate()
        try:
            self.proc.wait(60)
        except Exception:
            self.proc.kill()
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="one frame only")
    ap.add_argument("--stage", default="all", choices=["reasoner", "pointer", "assemble", "all"])
    ap.add_argument("--launch", action="store_true", help="start/stop vLLM servers sequentially on this GPU")
    ap.add_argument("--reasoner-url")
    ap.add_argument("--pointer-url")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--thinking", action="store_true", help="enable Qwen thinking mode for the reasoner")
    ap.add_argument("--arm", default="full", choices=list(ARM_SUFFIX),
                    help="full | nolift (VLM writes 3D points, no depth/pointer/lift) | 2d (pixels -> table plane). "
                         "--out names the full-system file; nolift/2d append _nolift/_2d before .jsonl")
    ap.add_argument("--depth-noise", type=float, default=0.0, help="gaussian depth noise std (m)")
    a = ap.parse_args(argv)
    launcher = reasoner = pointer = None
    if a.launch:
        launcher = lambda which, _c: _ServerCtx(which, a.port, bool(a.thinking) if which == "reasoner" else None)
    else:
        from l3d.vlm import serve
        if a.reasoner_url:
            reasoner = serve.Client(a.reasoner_url, "reasoner", bool(a.thinking))
        if a.pointer_url:
            pointer = serve.Client(a.pointer_url, "pointer")
    run(a.frames, arm_out_path(a.out, a.arm), a.stage, reasoner, pointer, a.smoke, a.depth_noise, launcher=launcher,
        arm=a.arm)


if __name__ == "__main__":
    main()
