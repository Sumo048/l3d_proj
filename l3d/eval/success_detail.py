"""Per-condition breakdown of RoboTwin's check_success for the tasks P struggles with (A2). Logged in every rollout
row as row["success_detail"] so a failed episode says WHICH condition failed. Mirrors envs/<task>.py check_success
(RoboTwin ea8b211); never used to decide success."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _open(env):
    try:
        return dict(left_open=bool(env.robot.is_left_gripper_open()), right_open=bool(env.robot.is_right_gripper_open()))
    except Exception:  # noqa: BLE001
        return {}


def move_can_pot(env) -> Dict:
    import transforms3d as t3d
    pot, can = env.pot.get_pose().p, env.can.get_pose().p
    rpy = np.degrees(t3d.euler.quat2euler(env.can.get_pose().q))
    dis = pot[0] - can[0] if env.arm_tag == "left" else can[0] - pot[0]
    return dict(side_dis=round(float(dis), 3), side_ok=bool(0 < dis < 0.2), dy=round(float(abs(pot[1] - can[1])), 3),
                dy_ok=bool(abs(pot[1] - can[1]) < 0.035), tilt_x=round(float(abs(rpy[0] - 90)), 1),
                tilt_y=round(float(abs(rpy[1])), 1), upright_ok=bool(abs(rpy[0] - 90) < 15 and abs(rpy[1]) < 15),
                dz=round(float(can[2] - env.orig_z), 3), on_table_ok=bool(can[2] <= env.orig_z + 0.001), **_open(env))


def place_shoe(env) -> Dict:
    p, q = np.array(env.shoe.get_pose().p), np.array(env.shoe.get_pose().q)
    if q[0] < 0:
        q = -q
    dq = np.abs(q - np.array([0.5, 0.5, -0.5, -0.5]))
    return dict(dx=round(float(abs(p[0])), 3), dy=round(float(abs(p[1] + 0.08)), 3),
                pos_ok=bool(abs(p[0]) < 0.05 and abs(p[1] + 0.08) < 0.02),
                dq_max=round(float(dq.max()), 3), orient_ok=bool(np.all(dq < 0.07)), **_open(env))


def beat_block_hammer(env) -> Dict:
    h = env.hammer.get_functional_point(0, "pose").p
    b = env.block.get_functional_point(1, "pose").p
    d = np.abs(np.array(h[:2]) - np.array(b[:2]))
    try:
        contact = bool(env.check_actors_contact(env.hammer.get_name(), env.block.get_name()))
    except Exception:  # noqa: BLE001
        contact = None
    return dict(dxy=[round(float(x), 3) for x in d], xy_ok=bool(np.all(d < 0.02)), dz=round(float(h[2] - b[2]), 3),
                contact=contact)


def place_bread_basket(env) -> Dict:
    bb = env.breadbasket.get_pose().p
    out = []
    for br in env.bread:
        p = br.get_pose().p
        out.append(dict(dxy=round(float(np.max(np.abs(np.array(p[:2]) - np.array(bb[:2])))), 3),
                        z_ok=bool(p[2] > 0.73 + env.table_z_bias)))
    return dict(breads=out, xy_ok=all(o["dxy"] < 0.05 for o in out), **_open(env))


def pick_diverse_bottles(env) -> Dict:
    b1, b2 = env.bottle1.get_functional_point(0), env.bottle2.get_functional_point(0)
    t1, t2 = env.left_target_pose[:2], env.right_target_pose[:2]
    return dict(d1=round(float(max(abs(b1[0] - t1[0]), abs(b1[1] - t1[1]))), 3), z1=round(float(b1[2]), 3),
                d2=round(float(max(abs(b2[0] - t2[0]), abs(b2[1] - t2[1]))), 3), z2=round(float(b2[2]), 3),
                xy_ok=bool(max(abs(b1[0] - t1[0]), abs(b1[1] - t1[1]), abs(b2[0] - t2[0]), abs(b2[1] - t2[1])) < 0.1),
                z_ok=bool(b1[2] > 0.89 and b2[2] > 0.89))


FUNCS = dict(move_can_pot=move_can_pot, place_shoe=place_shoe, beat_block_hammer=beat_block_hammer,
             place_bread_basket=place_bread_basket, pick_diverse_bottles=pick_diverse_bottles)


def success_detail(task: str, env) -> Optional[Dict]:
    f = FUNCS.get(task)
    if f is None:
        return None
    try:
        return f(env)
    except Exception as e:  # noqa: BLE001
        return dict(error=f"{type(e).__name__}:{str(e)[:80]}")
