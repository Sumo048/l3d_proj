"""Build a RoboTwin task env the same way scripts/collect_data.py does (no RoboTwin files modified).

RoboTwin uses cwd-relative asset paths, so `make_env` chdirs into the RoboTwin root.
Levels: L0/L1 -> demo_clean.yml, L2 -> demo_randomized.yml (aloha-agilex default embodiment).
"""
from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Dict, Tuple

import yaml

L3D_DATA = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
RT = os.environ.get("ROBOTWIN_ROOT", os.path.join(L3D_DATA, "third_party", "RoboTwin"))
LEVEL_CONFIG = {"L0": "demo_clean", "L1": "demo_clean", "L2": "demo_randomized",
                # RoboTwin protocol labels (l3d.eval.rollout --protocol robotwin): Easy / Hard, no instance split
                "RT-Easy": "demo_clean", "RT-Hard": "demo_randomized"}


def _enter_robotwin():
    os.chdir(RT)
    if RT not in sys.path:
        sys.path.insert(0, RT)
    scripts = os.path.join(RT, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)


def build_args(task: str, config: str = "demo_clean") -> Dict[str, Any]:
    _enter_robotwin()
    from envs import CONFIGS_PATH
    with open(os.path.join(CONFIGS_PATH, f"{config}.yml"), "r", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args["task_name"] = task
    args["task_config"] = config
    emb = args["embodiment"]
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        types = yaml.safe_load(f)
    assert len(emb) == 1, "only single dual-arm embodiments are supported (aloha-agilex default)"
    rf = types[emb[0]]["file_path"]
    args["left_robot_file"] = args["right_robot_file"] = rf
    args["dual_arm_embodied"] = True
    with open(os.path.join(rf, "config.yml"), "r", encoding="utf-8") as f:
        ec = yaml.safe_load(f)
    args["left_embodiment_config"] = args["right_embodiment_config"] = ec
    args["embodiment_name"] = str(emb[0])
    args["save_path"] = "/tmp/l3d_unused"
    args["render_freq"] = 0
    args["need_plan"] = True
    args["save_data"] = True      # makes Base_Task call _take_picture(); we override it to record
    args["eval_mode"] = False
    return args


def make_env(task: str, config: str = "demo_clean"):
    """Returns (env, args). Call env.setup_demo(now_ep_num=0, seed=seed, **args) per episode."""
    args = build_args(task, config)
    mod = importlib.import_module(f"envs.{task}")
    _tag_sources(mod)
    env = getattr(mod, task)()
    return env, args


def _tag_sources(mod):
    """Make created actors remember (modelname, model_id) so label checks can load their meshes."""
    if getattr(mod, "_l3d_tagged", False):
        return
    for fn in ("create_actor", "rand_create_actor"):
        orig = getattr(mod, fn, None)
        if orig is None:
            continue

        def make(orig):
            def wrapped(*a, **k):
                actor = orig(*a, **k)
                try:
                    name = k.get("modelname", a[2] if len(a) > 2 and fn == "create_actor" else None)
                    actor.l3d_source = {"modelname": name, "model_id": k.get("model_id", 0)}
                except Exception:
                    pass
                return actor
            return wrapped

        setattr(mod, fn, make(orig))
    mod._l3d_tagged = True


# instance ids drawn by each train task (attribute names read from envs/<task>.py load_actors)
def get_instances(task: str, env) -> Dict[str, list]:
    g = lambda n: getattr(env, n, None)  # noqa: E731
    out: Dict[str, list] = {}

    def add(cat, v):
        if v is None:
            return
        out.setdefault(cat, [])
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            out[cat].append(int(x))

    if task == "pick_diverse_bottles":
        add("001_bottle", [g("bottle1_id"), g("bottle2_id")])
    elif task == "place_empty_cup":
        add("021_cup", 0); add("019_coaster", 0)
    elif task == "place_container_plate":
        add(str(g("actor_name")), g("container_id")); add("003_plate", 0)
    elif task == "place_object_stand":
        add(str(g("selected_modelname")), g("selected_model_id")); add("074_displaystand", g("displaystand_id"))
    elif task == "place_shoe":
        add("041_shoe", g("shoe_id"))
    elif task == "move_can_pot":
        add("060_kitchenpot", g("pot_id")); add("105_sauce-can", g("can_id"))
    elif task == "place_bread_basket":
        add("076_breadbasket", g("basket_id")); add("075_bread", g("bread_id"))
    elif task == "click_bell":
        add("050_bell", g("bell_id"))
    elif task == "press_stapler":
        add("048_stapler", g("stapler_id"))
    elif task == "beat_block_hammer":
        add("020_hammer", 0)
    elif task == "click_alarmclock":
        add("046_alarm-clock", g("alarmclock_id"))
    elif task == "place_mouse_pad":
        add("047_mouse", g("mouse_id"))
    elif task == "place_phone_stand":
        add("077_phone", g("phone_id")); add("078_phonestand", g("stand_id"))
    elif task == "place_bread_skillet":
        add("075_bread", g("bread_id")); add("106_skillet", g("skillet_id"))
    return out
