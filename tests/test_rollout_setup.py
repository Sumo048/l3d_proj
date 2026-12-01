"""run_episode: setup failures/timeouts are invalid + env_broken; episode timeouts stay valid failures.

Runs without a simulator: stubs `envs.utils.create_actor` and uses a fake env/executor.
python tests/test_rollout_setup.py
"""
import sys
import time
import types

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
mod = types.ModuleType("envs.utils.create_actor")


class UnStableError(Exception):
    pass


mod.UnStableError = UnStableError
sys.modules.setdefault("envs", types.ModuleType("envs"))
sys.modules.setdefault("envs.utils", types.ModuleType("envs.utils"))
sys.modules["envs.utils.create_actor"] = mod

from l3d.eval import rollout as R  # noqa: E402


class FakeEnv:
    def __init__(self, mode):
        self.mode, self.eval_success, self.plan_success, self.take_action_cnt = mode, False, False, 0

    def setup_demo(self, **kw):
        if self.mode == "setup_raise":
            raise AttributeError("'Robot' object has no attribute 'right_planner'")
        if self.mode == "setup_hang":
            time.sleep(5)

    def check_success(self):
        return False

    def close_env(self):
        pass


class FakeEx:
    name, needs_obs, error = "P", False, None

    def __init__(self, hang=False):
        self.hang, self.done = hang, False

    def reset(self, env, plan):
        pass

    def step(self, obs):
        if self.hang:
            time.sleep(5)
        self.done = True
        return None


R.get_plan = lambda *a, **k: []
R.instance_level_ok = lambda *a, **k: None


def run(mode, hang=False):
    return R.run_episode(FakeEnv(mode), {}, FakeEx(hang), "t", "L0", 0, "vlm", 0, "all", 0,
                         wall_limit_s=1, setup_limit_s=1)


r = run("setup_raise")
assert r["valid"] is False and r.get("env_broken") and r["error"].startswith("setup:AttributeError"), r
r = run("setup_hang")
assert r["valid"] is False and r.get("env_broken") and r["error"] == "setup:setup_timeout", r
r = run("ok", hang=True)
assert r["valid"] is True and not r.get("env_broken") and r["error"] == "wall_timeout", r
r = run("ok")
assert r["valid"] is True and r["error"] is None and not r.get("env_broken"), r
print("OK")
