"""Reactive controller on CPU: fake backend, scripted reasoner/pointer. No simulator, no GPU."""
import ast
import json
import os
import sys

import numpy as np
import pytest

from l3d.agent import controller as C
from l3d.agent.mock_llm import MockPointer, ScriptedReasoner, tool_call_text
from l3d.agent.tools import SCHEMAS, Frame, Toolbox, tool_specs

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
C2W = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1.0], [0, 0, 0, 1]])
W2B = np.array([[1, 0, 0, -0.3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
ALLOWED = {"head_frame", "world_to_base", "gripper_state", "run_event"}


class FakeBackend:
    """Backend with a spy: only ALLOWED attributes (plus success_flag when the test says so) may be touched."""

    def __init__(self, allow_oracle=False, status="done"):
        object.__setattr__(self, "_log", [])
        object.__setattr__(self, "_allow_oracle", allow_oracle)
        object.__setattr__(self, "_status", status)
        object.__setattr__(self, "events", [])
        object.__setattr__(self, "n_frames", 0)

    def __getattribute__(self, name):
        if name.startswith("_") or name in ("events", "n_frames"):
            return object.__getattribute__(self, name)
        object.__getattribute__(self, "_log").append(name)
        ok = ALLOWED | ({"success_flag"} if object.__getattribute__(self, "_allow_oracle") else set())
        assert name in ok, f"tool touched forbidden backend attribute {name!r}"
        return object.__getattribute__(self, name)

    def head_frame(self):
        self.n_frames += 1
        rgb = np.full((480, 640, 3), self.n_frames, np.uint8)
        return Frame(rgb, np.full((480, 640), 0.98, np.float32), K, C2W)

    def world_to_base(self, arm):
        return W2B

    def gripper_state(self):
        return dict(left=0.12, right=1.0)

    def run_event(self, event, executor):
        self.events.append((event, executor))
        return self._status

    def success_flag(self):
        return True


def make(script, backend=None, answers=None, **kw):
    backend = backend or FakeBackend()
    tb = Toolbox(backend, MockPointer(answers), "H", kw.pop("allow_success_check", False))
    rs = ScriptedReasoner(script)
    return backend, tb, rs, C.Controller(rs, tb, "put the cup on the plate", **kw)


PICK_PLACE = [
    dict(name="point", arguments=dict(query="the handle of the cup")),
    dict(name="lift", arguments=dict(pixels=[[319.5, 239.5], [330, 239.5]])),
    dict(name="execute_skill", arguments=dict(skill="grasp", arm="left", approach_dir="from_above",
                                              contact_points=[[-0.3, 0.0, 0.02], [-0.26, 0.0, 0.02]])),
    dict(name="look"),
    dict(name="execute_skill", arguments=dict(skill="place", arm="left", approach_dir="from_above",
                                              contact_points=[[-0.3, 0.0, 0.02]], target_point=[-0.2, 0.1, 0.02])),
    dict(name="look"),
    dict(name="done", arguments=dict(reason="cup is on the plate")),
]


def test_full_episode_trace_and_dispatch(tmp_path):
    tp = str(tmp_path / "t" / "ep.jsonl")
    be, tb, rs, ctl = make(PICK_PLACE, trace_path=tp, meta=dict(task="t"))
    # the stale-pixel rule: after a skill, lift needs a fresh look() (script above looks before reusing pixels)
    s = ctl.run()
    assert s["stop_reason"] == "done" and s["n_skill_calls"] == 2 and s["n_turns"] == 7
    assert s["tool_counts"] == {"look": 3, "point": 1, "lift": 1, "execute_skill": 2, "done": 1}  # look incl. initial
    rows = [json.loads(l) for l in open(tp)]
    assert [r["tool"] for r in rows] == ["look", "point", "lift", "execute_skill", "look", "execute_skill", "look", "done"]
    for r in rows:
        assert {"turn", "tool", "args", "result", "wall_s", "t", "ok", "oracle", "task"} <= set(r)
    assert not any(r["oracle"] for r in rows)
    (g, ex1), (p, ex2) = be.events
    assert (g.skill, p.skill, ex1, ex2) == ("grasp", "place", "H", "H")
    assert g.mask["closing_axis"] and len(g.contact_points) == 2 and np.allclose(g.approach_dir, [0, 0, -1])
    # lift check: centre pixel -> base (-0.3, 0, 0.02) through l3d.frames
    lifted = json.loads(rows[2]["result"].split(" ", 1)[1])
    assert np.allclose(lifted[0], [-0.3, 0.0, 0.02], atol=2e-3)
    assert p.mask["target_point"] and p.target_point == [-0.2, 0.1, 0.02]
    assert "gripper left=0.12 right=1.00" in rows[3]["result"]
    assert tb.finished and tb.done_reason == "cup is on the plate"


def test_budget_turn_and_wall_stop():
    _, tb, rs, ctl = make([dict(name="look")] * 50, max_turns=5)
    s = ctl.run()
    assert s["stop_reason"] == "max_turns" and s["n_turns"] == 5 and len(rs.seen) == 5
    _, tb, rs, ctl = make([dict(name="look")] * 50, max_turns=5, max_wall_s=-1)
    s = ctl.run()
    assert s["stop_reason"] == "max_wall" and len(rs.seen) == 0


def test_image_context_trimmed():
    _, tb, rs, ctl = make([dict(name="look")] * 8 + [dict(name="done", arguments=dict(reason="x"))], max_turns=9)
    ctl.run()
    for msgs in rs.seen:
        n_img = sum(1 for m in msgs if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image")
        assert n_img <= 1
    last = rs.seen[-1]
    assert sum(1 for m in last if isinstance(m["content"], list)) == 1
    assert any("omitted" in (m["content"] if isinstance(m["content"], str) else m["content"][1]["text"]) for m in last)
    # the single image is the newest one (frame counter value == number of head_frame calls)
    img = [p["image"] for m in last if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image"][0]
    assert int(img[0, 0, 0]) == 9
    assert len(last) < 25  # bounded history


def test_errors_are_recoverable():
    script = ["no tool call here", dict(name="fly"), dict(name="lift", arguments=dict(pixels=[[1, 2]])),
              dict(name="execute_skill", arguments=dict(skill="place", arm="left", approach_dir="from_above",
                                                        contact_points=[[0, 0, 0]])),
              dict(name="execute_skill", arguments=dict(skill="grasp", arm="left", approach_dir="sideways", contact_points=[[0, 0, 0]])),
              dict(name="done", arguments=dict(reason="r"))]
    tp_dir = None
    be, tb, rs, ctl = make(script, max_turns=8)
    ctl.run()
    res = [t["result"] for t in ctl.trace]
    assert res[1].startswith("parse_error") and "unknown tool" in res[2]
    assert "points_base" in res[3]  # initial look makes the frame fresh
    assert "needs target_point" in res[4] and "approach_dir must be one of" in res[5]
    assert be.events == []


def test_stale_pixels_rejected_after_skill():
    script = [dict(name="execute_skill", arguments=dict(skill="grasp", arm="right", approach_dir="from_above",
                                                        contact_points=[[0, 0, 0.1]])),
              dict(name="lift", arguments=dict(pixels=[[10, 10]])), dict(name="look"),
              dict(name="lift", arguments=dict(pixels=[[10, 10]])), dict(name="done", arguments=dict(reason="r"))]
    _, tb, rs, ctl = make(script)
    ctl.run()
    res = [t["result"] for t in ctl.trace]
    assert "call look() first" in res[2] and res[4].startswith("points_base")


def test_failed_skill_reported():
    script = [dict(name="execute_skill", arguments=dict(skill="press", arm="left", approach_dir=[0, 0, -2],
                                                        contact_points=[[0, 0, 0.1]])), dict(name="done", arguments=dict(reason="r"))]
    be = FakeBackend(status="failed:plan_fail:close")
    _, tb, rs, ctl = make(script, backend=be)
    ctl.run()
    assert ctl.trace[1]["result"].startswith("failed:plan_fail:close") and ctl.trace[1]["ok"] is False
    ev = be.events[0][0]
    assert np.allclose(ev.approach_dir, [0, 0, -1]) and np.allclose(ev.target_point, [0, 0, 0.08])  # press stroke


def test_surface_normal_flat_table():
    _, tb, *_ = make([])
    tb.call("look", {})
    r = tb.call("surface_normal", dict(pixel=[320, 240]))
    d = json.loads(r.text)
    assert np.allclose(d["approach_dir"], [0, 0, -1], atol=1e-3) and np.allclose(d["normal_base"], [0, 0, 1], atol=1e-3)


def test_success_check_off_by_default_and_logged():
    names = [s["function"]["name"] for s in tool_specs()]
    assert "check_success" not in names and "check_success" in [s["function"]["name"] for s in tool_specs(True)]
    be, tb, rs, ctl = make([dict(name="check_success"), dict(name="done", arguments=dict(reason="r"))])
    s = ctl.run()
    assert "disabled" in ctl.trace[1]["result"] and s["oracle_uses"] == 0 and "success_flag" not in be._log
    be = FakeBackend(allow_oracle=True)
    be, tb, rs, ctl = make([dict(name="check_success"), dict(name="done", arguments=dict(reason="r"))], backend=be,
                           allow_success_check=True)
    s = ctl.run()
    assert s["oracle_uses"] == 1 and ctl.trace[1]["oracle"] is True and ctl.trace[1]["result"] == "success=True"


def test_tools_touch_only_allowed_backend_methods():
    be, tb, rs, ctl = make(PICK_PLACE)
    ctl.run()  # FakeBackend asserts on any other attribute
    assert set(be._log) <= ALLOWED and "success_flag" not in be._log


def _attrs_by_function(path):
    tree = ast.parse(open(path).read())
    out = {}
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        # reads only: SimBackend.run_event WRITES env.plan_success = True (clears RoboTwin's abort flag between skill
        # calls); that gives the agent no simulator information, so a Store does not count as access
        out[fn.name] = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Store)}
    return out, tree


def test_static_no_oracle_access_in_agent_code():
    import l3d.agent as A
    root = os.path.dirname(A.__file__)
    forbidden = {"eval_success", "plan_success", "check_success", "get_actor", "actor_list", "get_obj_pose", "get_pose"}
    for f in ("tools.py", "controller.py", "prompt.py"):
        p = os.path.join(root, f)
        if not os.path.exists(p):
            continue
        attrs, tree = _attrs_by_function(p)
        used = set().union(*attrs.values()) if attrs else set()
        assert not (used & forbidden), (f, used & forbidden)
        imports = " ".join(ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)))
        assert "labels" not in imports and "oracle" not in imports and "metrics" not in imports, imports
    attrs, _ = _attrs_by_function(os.path.join(root, "sim_backend.py"))
    for fn, used in attrs.items():
        if fn != "success_flag":
            assert not (used & forbidden), (fn, used & forbidden)


def test_tool_call_parsing():
    assert C.parse_tool_call(tool_call_text("point", query="x")) == ("point", {"query": "x"})
    assert C.parse_tool_call('<think>hm</think>{"name":"look","arguments":{}}') == ("look", {})
    assert C.parse_tool_call('<tool_call>{"name":"lift","arguments":"{\\"pixels\\":[[1,2]]}"}</tool_call>')[1] == {"pixels": [[1, 2]]}
    with pytest.raises(ValueError):
        C.parse_tool_call("just text")


def test_schemas_complete():
    assert set(SCHEMAS) == {"look", "point", "lift", "surface_normal", "execute_skill", "check_success", "done"}
    for s in SCHEMAS.values():
        assert s["description"] and s["parameters"]["type"] == "object"
    system = C.SYSTEM.format(tools="\n".join(json.dumps(s) for s in tool_specs()), order=C.ORDER_DEPTH)
    assert "<tool_call>" in system and "execute_skill" in system


def test_depth_arm_prompts_unchanged():
    """The with-depth arm sees exactly the pre-switch system prompt and first user turn."""
    be, tb, rs, ctl = make([dict(name="done", arguments=dict(reason="x"))])
    ctl.run()
    sys_msg, first = ctl.ctx.messages()[:2]
    assert "-> lift (pixels) -> execute_skill -> look. Keep any" in sys_msg["content"]
    assert '"name": "lift"' in sys_msg["content"] and '"name": "surface_normal"' in sys_msg["content"]
    assert first["content"][1]["text"] == ("Task: put the cup on the plate\nCurrent head-camera image attached. "
                                           "Choose your first tool call.")


def test_no_depth_arm():
    """depth=False: lift/surface_normal neither listed nor callable, camera text in the first user turn only,
    reasoner-written base-frame points go straight to the executor."""
    names = [s["function"]["name"] for s in tool_specs(depth=False)]
    assert "lift" not in names and "surface_normal" not in names and {"look", "point", "execute_skill", "done"} <= set(names)
    ex = [s for s in tool_specs(depth=False) if s["function"]["name"] == "execute_skill"][0]["function"]
    assert "lift()" not in ex["description"] and "surface_normal" not in ex["description"]
    assert ex["parameters"] == SCHEMAS["execute_skill"]["parameters"]
    be = FakeBackend()
    tb = Toolbox(be, MockPointer(None), "H", False, depth=False)
    script = [dict(name="lift", arguments=dict(pixels=[[319.5, 239.5]])),
              dict(name="surface_normal", arguments=dict(pixel=[319.5, 239.5])),
              dict(name="execute_skill", arguments=dict(skill="grasp", arm="left", approach_dir="from_above",
                                                        contact_points=[[-0.3, 0.0, 0.02]])),
              dict(name="look"), dict(name="done", arguments=dict(reason="ok"))]
    ctl = C.Controller(ScriptedReasoner(script), tb, "put the cup on the plate")
    s = ctl.run()
    assert s["stop_reason"] == "done" and s["n_skill_calls"] == 1
    rows = ctl.trace
    assert rows[1]["result"].startswith("error: unknown tool 'lift'") and not rows[1]["ok"]
    assert rows[2]["result"].startswith("error: unknown tool 'surface_normal'")
    assert be.events[0][0].contact_points == [[-0.3, 0.0, 0.02]]
    msgs = ctl.ctx.messages()
    assert '"name": "lift"' not in msgs[0]["content"] and "-> lift" not in msgs[0]["content"]
    first = ctl.ctx.items[0]["text"]
    from l3d.vlm import lift, prompts
    meta = dict(K=K.tolist(), cam_to_world=C2W.tolist(), image_size=[640, 480],
                world_to_base={"left": W2B.tolist(), "right": W2B.tolist()})
    assert prompts.camera_description(meta, lift.table_height(meta)) in first
    assert first.startswith("Task: put the cup on the plate\n\nCamera (you do NOT get a depth image")
    assert sum("Camera (you do NOT" in (m["content"] if isinstance(m["content"], str) else m["content"][-1]["text"])
               for m in msgs) == 1


def test_compose_reactive():
    ROOT = os.path.join(os.path.dirname(__file__), "..")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import demo_pipeline as dp
    frames = [np.full((480, 640, 3), 30 + i, np.uint8) for i in range(25)]
    turns = [dict(turn=0, tool="look", args={}, result="image 320x240", image=np.zeros((240, 320, 3), np.uint8), f0=0, f1=0),
             dict(turn=1, tool="execute_skill", args=dict(skill="grasp", arm="left"), result="done; gripper left=0.1",
                  image=None, f0=0, f1=25)]
    imgs, dur = dp.compose_reactive(frames, turns, dict(task="t", level="L0", seed=0, executor="H"), success=True, hold=2)
    assert len(imgs) == len(dur) == 2 + 25 + 2 and len({im.size for im in imgs}) == 1
    assert np.asarray(imgs[-1]).sum() != np.asarray(imgs[-3]).sum()
