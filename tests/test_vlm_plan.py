import builtins
import json
import os

import numpy as np
import pytest
from PIL import Image

from l3d.vlm import metrics, plan, prompts

K = [[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]
C2W = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1.0], [0, 0, 0, 1]]
W2B = [[1, 0, 0, -0.3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def make_frame(root, name="L0_s000001"):
    d = os.path.join(root, name)
    os.makedirs(d)
    Image.fromarray(np.zeros((480, 640, 3), np.uint8)).save(os.path.join(d, "rgb.png"))
    np.save(os.path.join(d, "depth.npy"), np.full((480, 640), 0.98, np.float32))
    json.dump(dict(version=1, task="t", level=0, seed=1, instruction="put the cup on the plate", image_size=[640, 480],
                   K=K, cam_to_world=C2W, world_to_base=dict(left=W2B, right=W2B)), open(os.path.join(d, "meta.json"), "w"))
    json.dump({"secret": "oracle"}, open(os.path.join(d, "oracle.json"), "w"))
    json.dump({"secret": "labels"}, open(os.path.join(d, "labels.json"), "w"))
    return d


class FakeReasoner:
    def chat(self, image, text, system=None, max_tokens=0, temperature=0, seed=0):
        return json.dumps({"events": [
            dict(skill="grasp", arm="left", object="cup", part="handle", target=None, approach="from_above", two_fingers=True),
            dict(skill="place", arm="left", object="cup", part="body", target="on the plate", approach="from_above", two_fingers=False)]})


class FakePointer:
    def chat(self, image, text, system=None, max_tokens=0, temperature=0, seed=0):
        if "two points" in text:
            return '<answer>[{"point_2d": [480, 500]}, {"point_2d": [520, 500]}]</answer>'
        if "plate" in text:
            return '```json\n[{"point_2d": [800, 700]}]\n```'
        return '[{"point_2d": [500, 500]}]'


def test_plan_pipeline_and_cache(tmp_path):
    root = tmp_path / "frames"
    root.mkdir()
    make_frame(str(root))
    out = str(tmp_path / "plans" / "t.jsonl")
    plan.run(str(root), out, reasoner=FakeReasoner(), pointer=FakePointer(), log=lambda *a: None)
    rec = json.loads(open(out).readline())
    assert rec["status"] == "ok" and [e["skill"] for e in rec["events"]] == ["grasp", "place"]
    g, p = rec["events"]
    assert g["mask"]["closing_axis"] and len(g["contact_points"]) == 2
    assert np.allclose(g["approach_dir"], [0, 0, -1], atol=1e-6)
    # pixel (500/1000*639, 500/1000*479) ~ centre; z 0.98 -> world z 0.02, base x - 0.3
    assert abs(g["contact_points"][0][2] - 0.02) < 1e-6
    assert p["target_point"] is not None and p["mask"]["target_point"]
    # never recompute: a second run with no clients must be a no-op
    n = len(open(out).readlines())
    plan.run(str(root), out, reasoner=None, pointer=None, log=lambda *a: None)
    assert len(open(out).readlines()) == n


def test_plan_does_not_read_oracle_files(tmp_path, monkeypatch):
    root = tmp_path / "frames"
    root.mkdir()
    make_frame(str(root))
    opened = []
    real_open, real_load = builtins.open, np.load

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)

    def spy_load(f, *a, **k):
        opened.append(str(f))
        return real_load(f, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(np, "load", spy_load)
    plan.run(str(root), str(tmp_path / "o.jsonl"), reasoner=FakeReasoner(), pointer=FakePointer(), log=lambda *a: None)
    frame_reads = {os.path.basename(p) for p in opened if str(root) in p}
    assert frame_reads <= set(plan.FRAME_FILES), frame_reads
    assert not any("oracle" in os.path.basename(p) or "label" in os.path.basename(p) for p in opened if str(root) in p)


def test_plan_module_does_not_import_oracle_code():
    import l3d.vlm.plan as pl
    import sys
    import re
    src = open(pl.__file__).read()
    imports = " ".join(re.findall(r"^\s*(?:from|import) .*$", src, flags=re.M))
    assert "metrics" not in imports and "labels" not in imports


def test_parsers():
    pts = prompts.parse_points('<answer>```json\n[{"point_2d": [230, 138]}]\n```</answer>', 1001, 1001)
    assert pts == [(230.0, 138.0)]
    evs = prompts.parse_reasoner('<think>x</think>{"events":[{"skill":"press","arm":"right","object":"bell","part":"top"}]}')
    assert evs[0]["approach"] == "surface_normal"
    with pytest.raises(ValueError):
        prompts.parse_reasoner('{"events":[{"skill":"fly","arm":"left"}]}')


def test_metrics():
    from l3d.events import ContactEvent
    m = dict(closing_axis=True, approach_dir=True, target_point=True, waypoints=False)
    g = ContactEvent("grasp", "left", [[0, 0, 0], [0.04, 0, 0]], [0, 0, -1], m, target_point=[0, 0, 0.1]).validate()
    p = ContactEvent("grasp", "left", [[0.04, 0.01, 0], [0.0, 0.01, 0]], [0, 0.0871557, -0.9961947], m,
                     target_point=[0, 0, 0.12]).validate()
    e = metrics.event_errors(p, g)
    assert abs(e["centre"] - 0.01) < 1e-9 and abs(e["fingers"] - 0.01) < 1e-9
    assert e["closing_axis_deg"] < 0.01 and abs(e["approach_deg"] - 5.0) < 0.01 and abs(e["target"] - 0.02) < 1e-9
    agg = metrics.aggregate([metrics.plan_errors([p], [g])])
    assert agg["centre"]["n"] == 1
