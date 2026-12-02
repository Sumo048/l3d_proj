"""Simulator-side Backend for the agent tools (UNVERIFIED until run on a GPU node).

The tools get exactly: head-camera RGB/depth/K/pose (same capture as l3d.vlm.sim_frames), base-frame transforms (via
l3d.frames), the robot's own gripper openings, and the means to run ONE contact event. The ONLY method that reads a
simulator ground-truth flag is `success_flag` (reached only through the logged, default-off check_success tool);
tests/test_agent.py checks that statically with `ast`.
"""
from __future__ import annotations

import time
from typing import Dict

import numpy as np

from l3d import frames as F
from l3d.agent.tools import Frame
from l3d.events import ContactEvent, strip_meta


class SimBackend:
    def __init__(self, env, executors: Dict[str, object], max_steps_per_skill: int = 400, skill_wall_s: float = 240.0,
                 on_segment=None):
        self.env, self.executors = env, executors
        self.max_steps, self.skill_wall_s = max_steps_per_skill, skill_wall_s
        # on_segment: HARNESS callback after every executor segment (rollout_reactive latches the evaluation flag there,
        # as l3d.eval.rollout.run_episode does for one-shot). Nothing it does is returned to the agent.
        self.on_segment = on_segment

    def head_frame(self) -> Frame:
        from l3d.vlm.sim_frames import head_rgb_depth
        rgb, depth, K, T_wc = head_rgb_depth(self.env)
        return Frame(rgb, depth, np.asarray(K, float), np.asarray(T_wc, float))

    def world_to_base(self, arm: str) -> np.ndarray:
        return F.inv_T(F.T_world_base(self.env, arm))

    def gripper_state(self) -> Dict[str, float]:
        r = self.env.robot
        return dict(left=float(r.get_left_gripper_val()), right=float(r.get_right_gripper_val()))

    def run_event(self, event: ContactEvent, executor: str) -> str:
        """Run ONE event with the chosen executor until it is done, fails or times out (same stepping as
        l3d.eval.rollout.run_episode, minus the oracle early-exit on eval_success)."""
        env, ex = self.env, self.executors[executor]
        limit = getattr(env, "step_lim", None) or 1000
        t0 = time.time()
        # RoboTwin's Base_Task.move() returns False at once while env.plan_success is False, and nothing resets it, so
        # after one failed skill every later skill call failed at its first motion (2026-12-02, grogu: retries ended in
        # plan_fail:close_for_press in 0.08 s). A failed plan does not move the arm (same reasoning as the P executor's
        # own retries), so each skill call starts with a clean flag and leaves one behind for the final world-state
        # success check.
        env.plan_success = True
        try:
            ex.reset(env, strip_meta([event]))
            n = 0
            while not ex.done:
                if time.time() - t0 > self.skill_wall_s or n >= self.max_steps:
                    return "timeout"
                chunk = ex.step(env.get_obs() if ex.needs_obs else None)
                n += 1
                if chunk is not None:
                    for a in chunk:
                        env.take_action(a, action_type="qpos")
                        if env.take_action_cnt >= limit:
                            return "timeout"
                elif ex.error is None and self.on_segment is not None:
                    self.on_segment()
            return f"failed:{ex.error}" if ex.error else "done"
        finally:
            env.plan_success = True

    def success_flag(self) -> bool:  # ORACLE: simulator ground truth; only for the optional check_success tool
        try:
            return bool(self.env.eval_success or (self.env.plan_success and self.env.check_success()))
        except Exception:
            return False
