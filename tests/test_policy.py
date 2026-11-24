import copy, json, os
import numpy as np, pytest, torch, yaml
from l3d.events import ContactEvent
from l3d.policy import tokens
from l3d.data.mock import make_episode, write_mock_dataset, fk_pose, HOME

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Spy:
    """Wraps an event; records attribute reads; meta access is a leakage violation."""
    def __init__(self, ev): self._ev, self.reads = ev, set()
    def __getattr__(self, k):
        self.reads.add(k)
        if k == "meta": raise AssertionError("token builder read meta")
        return getattr(self._ev, k)


def _ev(meta=None):
    e = ContactEvent("grasp", "left", [[-.1, .1, .1], [-.1, .13, .1]], [0, 0, -1.0],
                     dict(closing_axis=True, approach_dir=True, target_point=True, waypoints=False), [0, .2, .2]).validate()
    e.meta = meta or {}
    return e


def _ee():
    return np.stack([fk_pose(HOME[0]), fk_pose(HOME[1])])


def test_token_reads_only_allowed_keys():
    s = Spy(_ev({"task": "stack_blocks", "object": "cube"}))
    tokens.build_token(s, _ee(), aug=dict(jitter=True, dir_deg=10, drop_p=0.3), rng=np.random.default_rng(0))
    assert s.reads <= tokens.ALLOWED_EVENT_ATTRS, s.reads - tokens.ALLOWED_EVENT_ATTRS


def test_token_independent_of_meta():
    a = tokens.build_token(_ev({"task": "A"}), _ee()); b = tokens.build_token(_ev({"task": "B", "object": "x"}), _ee())
    assert np.array_equal(a, b) and a.shape == (tokens.TOKEN_DIM,)


def test_token_aug_bounds():
    rng = np.random.default_rng(1)
    for _ in range(50):
        d = tokens.rand_rotate_within(np.array([0, 0, -1.0]), 10, rng)
        assert np.degrees(np.arccos(np.clip(d @ [0, 0, -1.0], -1, 1))) <= 10.01
    t = tokens.build_token(_ev(), _ee(), aug=dict(drop_p=1.0, jitter=False, dir_deg=0), rng=rng)
    assert t[-4:].sum() == 0  # all optional fields dropped -> mask bits consistent with zeroed fields


def _cfg(name, tmp, pcd):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", name + ".yaml")))
    cfg["data_dir"] = write_mock_dataset(str(tmp / "d"), 4)
    cfg["out_dir"] = str(tmp / "o"); cfg["device"] = "cpu"
    cfg["train"].update(batch_size=16, workers=0, val_every=10**9, log_every=5)
    return cfg


@pytest.mark.parametrize("name,pcd", [("lblind", False), ("lgeom", True)])
def test_resume_and_runtime(tmp_path, name, pcd):
    from l3d import train
    from l3d.policy.runtime import LearnedExecutorPolicy
    cfg = _cfg(name, tmp_path, pcd)
    train.run(cfg, max_steps=4, log=lambda s: None)
    ck = torch.load(os.path.join(cfg["out_dir"], "latest.pt"), weights_only=False)
    assert ck["step"] == 4
    res, model, ds = train.run(cfg, max_steps=8, log=lambda s: None)  # resumes from step 4
    assert json.load(open(os.path.join(cfg["out_dir"], "DONE.json")))["step"] == 8
    pol = LearnedExecutorPolicy(os.path.join(cfg["out_dir"], "best.pt"), "cpu")
    e = ds.eps[0]; pol.reset(e.events)
    ch = pol.act(dict(qpos=e.qpos[0], ee_pose=e.ee_pose[0], gripper=e.gripper[0], pcd=e.pcd[0]))
    assert ch.shape == (8, 14) and np.isfinite(ch).all() and isinstance(pol.event_index, int)


def test_param_count_in_range():
    from l3d.policy.runtime import build_model
    for name in ("lblind", "lgeom"):
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", name + ".yaml")))
        n = sum(p.numel() for p in build_model(cfg).parameters()) / 1e6
        print(name, f"{n:.2f}M"); assert 10 <= n <= 25  # brief: "about 10-20M"; 22M accepted (STATE deviations)
