"""Debug renders of labelled events (head-camera frame 0 + wrist depth at the done frame)."""
from __future__ import annotations

import os

import cv2
import numpy as np

from l3d import frames as F

COL = {"grasp": (0, 255, 0), "place": (255, 128, 0), "press": (0, 200, 255), "move": (200, 0, 200)}


def head_rgb_and_cam(env):
    cam = env.cameras.static_camera_list[env.cameras.head_camera_id]
    env._update_render()
    cam.take_picture()
    rgb = (cam.get_picture("Color")[..., :3] * 255).clip(0, 255).astype(np.uint8)
    K, T_wc = F.sapien_cam_to_cv_world(cam)
    return rgb, K, T_wc


def draw_events(rgb, K, T_wc, T_wb, events, scale=3):
    img = cv2.resize(rgb[..., ::-1].copy(), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    T_cw = F.inv_T(T_wc)

    def px(p_base):
        uv, z = F.project_world_to_pixel(F.base_to_world_points(np.asarray(p_base), T_wb), K, T_cw)
        return (int(uv[0, 0] * scale), int(uv[0, 1] * scale))

    for k, e in enumerate(events):
        c = COL[e["skill"]]
        pts = [np.array(p) for p in e["contact_points"]]
        for p in pts:
            cv2.circle(img, px(p), 4 * scale // 2, c, -1)
        ctr = np.mean(pts, 0)
        d = np.array(e["approach_dir"])
        cv2.arrowedLine(img, px(ctr - 0.08 * d), px(ctr), (255, 255, 0), 2, tipLength=0.25)
        if len(pts) == 2:
            cv2.line(img, px(pts[0]), px(pts[1]), (255, 0, 255), 1)
        if e.get("target_point") is not None:
            t = px(e["target_point"])
            cv2.drawMarker(img, t, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.line(img, px(ctr), t, (0, 0, 255), 1)
        cv2.putText(img, f"{k}:{e['skill']}/{e['arm'][0]}", (px(ctr)[0] + 6, px(ctr)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, c, 1)
    return img


def depth_vis(depth_mm):
    d = depth_mm.astype(np.float32)
    v = np.clip(d / 600.0, 0, 1)
    im = cv2.applyColorMap((255 * (1 - v)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    im[d == 0] = 0
    return cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def save_debug(path_prefix, head, side, arrs):
    os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
    rgb, K, T_wc = head
    img = draw_events(rgb, K, T_wc, np.array(side["T_world_base"]), side["events"])
    cv2.imwrite(path_prefix + "_head.png", img)
    if "wrist_depth" in arrs:
        for k, inf in enumerate(side["event_info"]):
            a = 0 if inf["arm"] == "left" else 1
            t = min(inf["done"], arrs["wrist_depth"].shape[0] - 1)
            cv2.imwrite(f"{path_prefix}_ev{k}_{inf['skill']}_{inf['arm']}_wristdepth.png", depth_vis(arrs["wrist_depth"][t, a]))
