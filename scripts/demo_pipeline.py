"""End-to-end demo on ONE episode -> ONE GIF: first frame -> reasoner skeleton -> pointer pixels -> lifted 3D events
-> executor rollout (head camera), with phase / event overlays.

  python scripts/demo_pipeline.py --task place_empty_cup --level L0 --seed 0 --executor H \
      --ckpt $L3D_DATA/runs/<L-geom>/best.pt --plan_source vlm [--frames DIR] [--plans plans.jsonl]
Output: $L3D_DATA/results/gifs/pipeline_<task>_<executor>_<plan_source>_s<seed>.gif

Pure-CPU parts (tested in tests/test_demo_pipeline.py): compose_intro, compose_rollout, project_events.
Simulator part (rollout capture) is UNVERIFIED until run on a GPU node.
The frame dir is read only through l3d.vlm.plan.load_frame (rgb.png, depth.npy, meta.json); with plan_source=oracle
the oracle plan is loaded ONLY for the executor and the 3D overlay, never written to the frame dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import textwrap
import time
import traceback
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from l3d import frames as F  # noqa: E402

D = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
REASONER_NAME, POINTER_NAME = "Qwen3.6-27B-FP8", "Embodied-R1.5"
IMG_W, IMG_H, PANEL_W, HEAD_H = 640, 480, 380, 64
COL = {"grasp": (60, 220, 60), "place": (255, 150, 30), "press": (40, 200, 255), "move": (210, 60, 210)}
BG, FG, DIM, WARN = (18, 24, 30), (236, 241, 245), (160, 172, 184), (200, 40, 40)
_FONTS: Dict[int, ImageFont.FreeTypeFont] = {}


def font(size=14):
    if size not in _FONTS:
        for p in ("/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
                  "/usr/share/fonts/adobe-source-code-pro/SourceCodePro-Regular.otf"):
            if os.path.exists(p):
                _FONTS[size] = ImageFont.truetype(p, size)
                break
        else:
            _FONTS[size] = ImageFont.load_default(size=size)
    return _FONTS[size]


# ------------------------------------------------------------------ data helpers (CPU)
def load_plan_entry(plans_path: str, frame_id: str) -> Optional[dict]:
    if not os.path.exists(plans_path):
        return None
    for line in open(plans_path):
        if line.strip():
            r = json.loads(line)
            if r["frame_id"] == frame_id:
                return r
    return None


def reasoner_raw_text(plans_path: str, frame_id: str, meta: dict) -> Optional[str]:
    """Raw reasoner text cached by l3d.vlm.plan (<plans>.raw/<frame_id>.json, keyed by prompt hash)."""
    from l3d.events import SKILLS
    from l3d.vlm import prompts
    from l3d.vlm.plan import _key
    p = os.path.join(plans_path + ".raw", frame_id + ".json")
    if not os.path.exists(p):
        return None
    prm = prompts.reasoner_prompt(meta["instruction"], meta.get("skills_available", list(SKILLS)))
    return json.load(open(p)).get(_key(prm))


def project_events(events: List[dict], meta: dict) -> List[dict]:
    """Re-project base-frame event points onto the first-frame image, using l3d.frames only.
    -> per event: dict(skill, arm, pts=[(u,v,z)], target=(u,v,z)|None, tail=(u,v)|None (approach arrow start))."""
    K = np.array(meta["K"], float)
    T_cw = F.inv_T(np.array(meta["cam_to_world"], float))
    out = []
    for e in events:
        T_wb = F.inv_T(np.array(meta["world_to_base"][e["arm"]], float))

        def px(pb):
            uv, z = F.project_world_to_pixel(F.base_to_world_points(np.asarray(pb, float), T_wb), K, T_cw)
            return float(uv[0, 0]), float(uv[0, 1]), float(z[0])

        pts = [px(p) for p in e["contact_points"]]
        ctr = np.mean(np.array(e["contact_points"], float), 0)
        d = np.asarray(e["approach_dir"], float)
        out.append(dict(skill=e["skill"], arm=e["arm"], pts=pts, tail=px(ctr - 0.08 * d)[:2],
                        target=px(e["target_point"]) if e.get("target_point") is not None else None))
    return out


def _text(dr, xy, s, size=14, fill=FG):
    dr.text(xy, s, fill=fill, font=font(size))


def _panel(dr, x0, y0, lines, size=13, width_chars=40, fill=FG, step=None):
    y = y0
    step = step or size + 4
    for ln in lines:
        col = fill
        if isinstance(ln, tuple):
            ln, col = ln
        for w in (textwrap.wrap(ln, width_chars) or [""]):
            _text(dr, (x0, y), w, size, col)
            y += step
    return y


def header_lines(info: dict) -> List:
    ex = f"{info['executor']}" + (f" ({os.path.basename(os.path.dirname(info['ckpt'])) or ''}/{os.path.basename(info['ckpt'])})"
                                  if info.get("ckpt") else "")
    return [f"{info['task']} | {info['level']} | seed {info['seed']}",
            f"Reasoner: {REASONER_NAME}   Pointer: {POINTER_NAME}   Executor: {ex}"]


def _canvas(info: dict, img: Optional[np.ndarray], title: str, body: List, scale: float = 1.0) -> Image.Image:
    W, H = IMG_W + PANEL_W, HEAD_H + IMG_H
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    hl = header_lines(info)
    _text(dr, (8, 6), hl[0], 14)
    _text(dr, (8, 24), hl[1], 12, DIM)
    if info["plan_source"] == "oracle":
        dr.rectangle([0, 42, W, HEAD_H - 2], fill=WARN)
        _text(dr, (8, 45), "PLAN SOURCE = ORACLE (ground-truth contact events, NOT the VLM)", 14, (255, 255, 255))
    elif info["plan_source"] == "reactive":
        _text(dr, (8, 45), "REACTIVE VLM controller: sees the current frame, calls tools (reasoner + pointer)", 13, (120, 220, 140))
    else:
        _text(dr, (8, 45), "Plan source: VLM (reasoner + pointer + depth lifting)", 13, (120, 220, 140))
    if img is not None:
        base = Image.fromarray(img).resize((IMG_W, IMG_H))
        im.paste(base, (0, HEAD_H))
    _text(dr, (IMG_W + 10, HEAD_H + 6), title, 16, (255, 220, 120))
    _panel(dr, IMG_W + 10, HEAD_H + 32, body, 12, 44)
    return im


# ------------------------------------------------------------------ intro (CPU, tested)
def compose_intro(frame_dir: str, plan_entry: Optional[dict], info: Optional[dict] = None,
                  raw_reasoner: Optional[str] = None) -> List[Image.Image]:
    """4 static images: (a) first frame, (b) reasoner skeleton, (c) pointer pixels, (d) lifted 3D events re-projected."""
    from l3d.vlm.plan import load_frame
    fr = load_frame(frame_dir)
    meta = fr.meta
    info = dict(info or {})
    info.setdefault("task", meta.get("task")); info.setdefault("level", f"L{meta.get('level')}")
    info.setdefault("seed", meta.get("seed")); info.setdefault("executor", "?"); info.setdefault("plan_source", "vlm")
    events = (plan_entry or {}).get("events", [])
    status = (plan_entry or {}).get("status", "no plan")
    rgb = fr.rgb
    out = []
    # (a)
    out.append(_canvas(info, rgb, "(a) First frame (head camera)",
                       ["Instruction:", meta["instruction"], "", f"image {rgb.shape[1]}x{rgb.shape[0]}, depth {np.nanmedian(fr.depth[fr.depth > 0]):.2f} m median",
                        "", "The reasoner and pointer see ONLY this image + the instruction."]))
    # (b) reasoner skeleton
    body: List = [f"{REASONER_NAME}: event skeleton (no coordinates yet)"]
    if raw_reasoner:
        try:
            from l3d.vlm import prompts
            body.append("")
            for k, ev in enumerate(prompts.parse_reasoner(raw_reasoner)):
                tgt = f" -> {ev['target']}" if ev["target"] else ""
                body.append((f"{k}: {ev['skill']} [{ev['arm']}] {ev['object']} / {ev['part']}{tgt}", COL[ev["skill"]]))
                body.append(f"    approach={ev['approach']} two_fingers={ev['two_fingers']}")
        except Exception as ex:  # noqa: BLE001
            body += ["(raw output unparsable)", raw_reasoner[:300]]
    elif events:
        body.append("")
        for k, e in enumerate(events):
            m = e.get("meta", {})
            tgt = f" -> {m['target_text']}" if m.get("target_text") else ""
            body.append((f"{k}: {e['skill']} [{e['arm']}] {m.get('object', '')} / {m.get('part', '')}{tgt}", COL[e["skill"]]))
            body.append(f"    approach={m.get('approach_option')}")
    else:
        body.append(f"(no reasoner output; plan status: {status})")
    out.append(_canvas(info, rgb, "(b) Reasoner output", body))
    # (c) pointer pixels
    im = _canvas(info, rgb, f"(c) {POINTER_NAME} pixel points", [f"{POINTER_NAME}: 2D points per event"])
    dr = ImageDraw.Draw(im)
    body = []
    for k, e in enumerate(events):
        pix = e.get("meta", {}).get("pix", {})
        c = COL[e["skill"]]
        for name, v in pix.items():
            pts = v if (v and isinstance(v[0], (list, tuple))) else [v]
            for q in pts:
                x, y = q[0] * IMG_W / rgb.shape[1], HEAD_H + q[1] * IMG_H / rgb.shape[0]
                if name == "target":
                    dr.line([x - 9, y, x + 9, y], fill=c, width=3); dr.line([x, y - 9, x, y + 9], fill=c, width=3)
                else:
                    dr.ellipse([x - 6, y - 6, x + 6, y + 6], outline=c, width=3)
                _text(dr, (x + 8, y - 8), f"{k}:{name}", 12, c)
                body.append((f"{k} {e['skill']} {name}: ({q[0]:.0f}, {q[1]:.0f}) px", c))
    _panel(dr, IMG_W + 10, HEAD_H + 40, body or [f"(none; status {status})"], 12, 44)
    out.append(im)
    # (d) lifted 3D, re-projected with l3d.frames
    im = _canvas(info, rgb, "(d) Lifted 3D events, re-projected", ["depth lift -> robot-base frame (m);", "drawn back on the image via l3d.frames"])
    dr = ImageDraw.Draw(im)
    body = []
    for k, (e, pr) in enumerate(zip(events, project_events(events, meta))):
        c = COL[e["skill"]]
        sx, sy = IMG_W / rgb.shape[1], IMG_H / rgb.shape[0]
        P = [(u * sx, HEAD_H + v * sy) for u, v, _ in pr["pts"]]
        for x, y in P:
            dr.ellipse([x - 5, y - 5, x + 5, y + 5], fill=c)
        cx, cy = np.mean(P, 0)
        tx, ty = pr["tail"][0] * sx, HEAD_H + pr["tail"][1] * sy
        dr.line([tx, ty, cx, cy], fill=(255, 255, 0), width=2)
        if pr["target"]:
            x, y = pr["target"][0] * sx, HEAD_H + pr["target"][1] * sy
            dr.line([x - 9, y - 9, x + 9, y + 9], fill=c, width=3); dr.line([x - 9, y + 9, x + 9, y - 9], fill=c, width=3)
            dr.line([cx, cy, x, y], fill=c, width=1)
        _text(dr, (cx + 8, cy + 6), f"{k}:{e['skill']}/{e['arm'][0]}", 12, c)
        p = np.mean(e["contact_points"], 0)
        s = f"{k} {e['skill']} [{e['arm']}] contact ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})"
        if e.get("target_point") is not None:
            t = e["target_point"]
            s += f" target ({t[0]:.2f},{t[1]:.2f},{t[2]:.2f})"
        body += [(s, c), f"    approach {np.round(e['approach_dir'], 2).tolist()}"]
        if e["skill"] == "press":
            body.append("    press target = contact + 2 cm stroke")
    _panel(dr, IMG_W + 10, HEAD_H + 62, body or [f"(none; status {status})"], 12, 44)
    out.append(im)
    return out


# ------------------------------------------------------------------ rollout (CPU, tested)
def compose_rollout(frames: List[np.ndarray], phase_log: List[dict], info: Optional[dict] = None,
                    success: Optional[bool] = None, max_frames: int = 150, hold: int = 12) -> List[Image.Image]:
    """frames: RGB uint8 head-camera images; phase_log[i] = dict(phase, event, arms, step). Side panel shows the
    phase, the current event and the per-arm event pointer; the success flag is shown on the last `hold` frames."""
    info = dict(info or {})
    for k, v in dict(task="?", level="?", seed="?", executor="?", plan_source="vlm").items():
        info.setdefault(k, v)
    idx = np.unique(np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int)) if frames else []
    out = []
    for n, i in enumerate(idx):
        pl = phase_log[i] if i < len(phase_log) else {}
        ph = pl.get("phase", "?")
        col = (110, 190, 255) if ph.startswith("planner") else (255, 170, 60)
        body: List = [("PHASE", DIM), (ph, col), "",
                      ("CURRENT EVENT", DIM), pl.get("event", "-"), ""]
        for arm, s in (pl.get("arms") or {}).items():
            body.append(f"{arm:5s} arm: {s}")
        body += ["", f"frame {n + 1}/{len(idx)}  sim step {pl.get('step', '?')}"]
        if success is not None and n >= len(idx) - hold:
            body += ["", ("SUCCESS" if success else "FAILURE", (60, 220, 90) if success else (240, 70, 70))]
        out.append(_canvas(info, frames[i], "Rollout", body))
    return out


# ------------------------------------------------------------------ reactive mode (compose is CPU-tested; recorder UNVERIFIED)
def _turn_line(t: dict, n: int = 96) -> str:
    a = json.dumps(t["args"], separators=(",", ":")) if t.get("args") else ""
    s = f"{t['turn']}. {t['tool']}({a}) -> {t['result']}"
    return s if len(s) <= n else s[: n - 3] + "..."


def compose_reactive(frames: List[np.ndarray], turns: List[dict], info: Optional[dict] = None,
                     success: Optional[bool] = None, per_skill_frames: int = 40, hold: int = 12, last_n: int = 6):
    """GIF frames for a reactive episode. turns[i] = dict(turn, tool, args, result, image (RGB or None),
    f0, f1 = indices into `frames` recorded while that tool ran). Every reasoner turn gets a card (the turn's own
    image for look, else the newest frame) with the tool call + result; skill executions follow as rollout frames
    with the running turn log beside them. -> (images, durations_ms)."""
    info = dict(info or {})
    info["plan_source"] = "reactive"
    for k, v in dict(task="?", level="?", seed="?", executor="?").items():
        info.setdefault(k, v)
    imgs: List[Image.Image] = []
    dur: List[int] = []
    cur = None
    for i, t in enumerate(turns):
        if t.get("image") is not None:
            cur = t["image"]
        elif 0 < t["f0"] <= len(frames):
            cur = frames[t["f0"] - 1]
        if cur is None:
            cur = np.zeros((IMG_H, IMG_W, 3), np.uint8)
        past = turns[max(0, i - last_n + 1): i + 1]
        log = [(_turn_line(p), (255, 220, 120) if p is t else FG) for p in past]
        imgs.append(_canvas(info, cur, f"Turn {t['turn']}: {t['tool']}", [("REASONER TURNS", DIM)] + log))
        dur.append(1600)
        seg = frames[t["f0"]:t["f1"]]
        if len(seg):
            idx = np.unique(np.linspace(0, len(seg) - 1, min(per_skill_frames, len(seg))).round().astype(int))
            body = [("EXECUTING", DIM), (_turn_line(t, 200), (110, 190, 255)), ""] + log[:-1]
            for j in idx:
                imgs.append(_canvas(info, seg[j], f"Turn {t['turn']}: {t['tool']} running", body))
                dur.append(80)
            cur = seg[idx[-1]]
    if imgs and success is not None:
        for _ in range(hold):
            im = imgs[-1].copy()
            _text(ImageDraw.Draw(im), (IMG_W + 10, HEAD_H + IMG_H - 30), "SUCCESS" if success else "FAILURE", 20,
                  (60, 220, 90) if success else (240, 70, 70))
            imgs.append(im)
            dur.append(250)
    return imgs, dur


class ReactiveRecorder:
    """Hooks for l3d.agent.rollout_reactive: collects sim frames (class-level Scene.step wrap) and per-turn spans."""

    def __init__(self, env, info: dict):
        install_recorder()
        self.sink, self.turns, self.info, self._f0 = [], [], info, 0
        _REC.update(env=env, sink=self.sink, log=[], n=0)

    def on_start(self, turn, name, args):
        self._f0 = len(self.sink)

    def on_step(self, rec, image):
        if rec.get("tool") is None:
            return
        self.turns.append(dict(turn=rec["turn"], tool=rec["tool"], args=rec["args"], result=rec["result"],
                               image=image, f0=self._f0, f1=len(self.sink)))

    def save(self, path: str, success: bool) -> None:
        _REC.update(env=None, sink=None)
        imgs, dur = compose_reactive(self.sink, self.turns, self.info, success)
        if imgs:
            save_gif(imgs, dur, path)


def save_gif(images: List[Image.Image], durations: List[int], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=128) for im in images]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=False)


# ------------------------------------------------------------------ simulator side (UNVERIFIED)
_STATE = {"phase": "setup", "event": "-", "arms": {}, "step": 0}
_REC = {"env": None, "sink": None, "log": None, "n": 0}
STRIDE, MAX_FRAMES = 20, 400


def install_recorder():
    """Class-level wrap of sapien.Scene.step (as scripts/record_rollout_gifs.py; NOT a per-instance proxy)."""
    import sapien
    if getattr(sapien.Scene, "_l3d_demo_rec", False):
        return
    orig = sapien.Scene.step

    def step(self, *a, **k):
        r = orig(self, *a, **k)
        sink, env = _REC["sink"], _REC["env"]
        if sink is not None:
            _REC["n"] += 1
            if (_REC["n"] % STRIDE == 0 and len(sink) < MAX_FRAMES and env is not None
                    and getattr(env, "cameras", None) is not None and getattr(env, "scene", None) is self):
                try:
                    from l3d.labels.debug import head_rgb_and_cam
                    sink.append(head_rgb_and_cam(env)[0])
                    _REC["log"].append(dict(_STATE, step=_REC["n"]))
                except Exception:
                    pass
        return r
    sapien.Scene.step = step
    sapien.Scene._l3d_demo_rec = True


class PhaseTap:
    """Executor proxy: records which phase/event is running before every ex.step (the segment/chunk executed
    after that call belongs to that state)."""

    def __init__(self, ex, plan_ref):
        self.ex, self.plan_ref = ex, plan_ref

    def __getattr__(self, k):
        return getattr(self.ex, k)

    def reset(self, env, plan):
        self.plan_ref[:] = list(plan)
        _STATE.update(phase="setup", event="-", arms={})
        return self.ex.reset(env, plan)

    def step(self, obs=None):
        ex, plan = self.ex, self.plan_ref
        try:
            if ex.name == "H" and ex.k < len(plan):
                e = plan[ex.k]
                _STATE["phase"] = ("planner: free-space motion" if ex.mode == "free" else "learned skill: near contact")
                _STATE["event"] = f"{ex.k + 1}/{len(plan)} {e.skill} ({e.arm} arm)"
                _STATE["arms"] = {a: self._arm_desc(a, ex.k) for a in ("left", "right") if any(p.arm == a for p in plan)}
            elif ex.name.startswith("L"):
                ei = ex.policy.event_index
                _STATE["phase"] = "learned skill (whole episode)"
                _STATE["arms"] = {}
                for j, a in enumerate(("left", "right")):
                    q = [p for p in plan if p.arm == a]
                    if q:
                        _STATE["arms"][a] = (f"{q[min(int(ei[j]), len(q) - 1)].skill} ({min(int(ei[j]), len(q) - 1) + 1}/{len(q)})"
                                             if int(ei[j]) < len(q) else "done")
                _STATE["event"] = " | ".join(f"{a}: {s}" for a, s in _STATE["arms"].items()) or "-"
            elif ex.name == "P":
                _STATE["phase"] = "planner (open loop)"
        except Exception:
            pass
        return ex.step(obs)

    def _arm_desc(self, arm, k):
        plan = self.plan_ref
        mine = [i for i, p in enumerate(plan) if p.arm == arm]
        if k in mine:
            return f"active: {plan[k].skill} ({mine.index(k) + 1}/{len(mine)})"
        nxt = [i for i in mine if i > k]
        return f"waiting: {plan[nxt[0]].skill}" if nxt else "done"


def run_sim(a, plan_events, frame_dir):
    from l3d.eval import rollout as R
    ex = R.build_executor(a.executor, a.ckpt, "cuda")
    plan_ref: list = []
    tap = PhaseTap(ex, plan_ref)
    flags = dict(getattr(ex, "obs_flags", {}))
    env = R.make_task_env(a.task)
    sink, log = [], []
    install_recorder()
    _REC.update(env=env, sink=sink, log=log, n=0)
    args = R.build_env_args(a.task, a.level, flags, camera=True)
    if plan_events is not None:  # VLM plan from the offline cache (rollout's own path convention is unverified)
        R.get_plan = lambda *x, **k: plan_events  # noqa: E731
    env_seed = R.SEED_BASE[a.level] + a.seed
    row = R.run_episode(env, args, tap, a.task, a.level, env_seed, a.plan_source, 0.0, "all", a.seed, a.wall_limit_s)
    return sink, log, row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--level", default="L0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--executor", default="H", choices=["H", "L"])
    ap.add_argument("--ckpt", required=True, help="L-geom best.pt")
    ap.add_argument("--plan_source", default="vlm", choices=["vlm", "oracle"])
    ap.add_argument("--frames", default=None, help="first-frame root (default cache/first_frames/<task>/<level>)")
    ap.add_argument("--plans", default=None, help="VLM plan jsonl (default cache/vlm_plans/demo_<task>_<level>.jsonl)")
    ap.add_argument("--wall_limit_s", type=int, default=600)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from l3d.events import ContactEvent
    from l3d.vlm.sim_frames import frame_id
    frames_root = a.frames or os.path.join(D, "cache", "first_frames", a.task, a.level)
    fdir = os.path.join(frames_root, frame_id(a.level, a.seed))
    plans = a.plans or os.path.join(D, "cache", "vlm_plans", f"demo_{a.task}_{a.level}.jsonl")
    out = a.out or os.path.join(D, "results", "gifs", f"pipeline_{a.task}_{a.executor}_{a.plan_source}_s{a.seed}.gif")
    info = dict(task=a.task, level=a.level, seed=a.seed, executor="H (hybrid: planner + learned)" if a.executor == "H"
                else "L-geom (learned)", ckpt=a.ckpt, plan_source=a.plan_source)
    info["executor"] = a.executor
    entry = load_plan_entry(plans, frame_id(a.level, a.seed))
    plan_events = None
    if a.plan_source == "vlm":
        if entry is None or entry.get("status") != "ok":
            sys.exit(f"no usable VLM plan for {frame_id(a.level, a.seed)} in {plans}: {entry and entry.get('status')} "
                     "(run slurm/deltaai/vlm_plan.sbatch first)")
        plan_events = [ContactEvent.from_dict(e) for e in entry["events"]]
    else:
        # oracle: plan for the executor AND for the overlay come from the label sidecar (labels never touch the frame dir)
        from l3d.eval.rollout import SEED_BASE
        from l3d.labels.oracle import get_plan
        ev = get_plan(a.task, SEED_BASE[a.level] + a.seed, a.level)
        entry = dict(status="oracle", events=[e.to_dict() for e in ev])
    intro = compose_intro(fdir, entry, info, raw_reasoner=(reasoner_raw_text(plans, frame_id(a.level, a.seed),
                                                                              json.load(open(os.path.join(fdir, "meta.json"))))
                                                           if a.plan_source == "vlm" else None))
    t0 = time.time()
    try:
        sink, log, row = run_sim(a, plan_events, fdir)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sink, log, row = [], [], dict(success=False, error="sim_crash")
    print(f"rollout: frames={len(sink)} success={row.get('success')} err={row.get('error')} wall={time.time() - t0:.0f}s",
          flush=True)
    roll = compose_rollout(sink, log, info, success=bool(row.get("success"))) if sink else []
    save_gif(intro + roll, [1500] * len(intro) + [80] * len(roll), out)
    print("GIF ->", out, flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
