import json, os, shutil
import numpy as np, pytest, torch, yaml
from l3d import obs as O
from l3d.events import ContactEvent, SKILLS
from l3d.policy import tokens
from l3d.data import convert as C
from l3d.data.mock import write_mock_labels, write_mock_dataset, make_episode, HOME

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Spy:
    """Wraps an event; records attribute reads; meta access is a leakage violation."""
    def __init__(self, ev): self._ev, self.reads = ev, set()
    def __getattr__(self, k):
        self.reads.add(k)
        if k in ("meta", "task", "object"): raise AssertionError(f"token builder read {k}")
        return getattr(self._ev, k)


def _ev(skill="grasp", meta=None, arm="left"):
    e = ContactEvent(skill, arm, [[-.1, .1, .1], [-.1, .13, .1]], [0, 0, -1.0],
                     dict(closing_axis=True, approach_dir=True, target_point=True, waypoints=False), [0, .2, .2]).validate()
    e.meta = meta or {}
    return e


def _ee():
    e = np.zeros((2, 9)); e[:, 3] = 1; e[:, 7] = 1; e[0, :3] = HOME[0]; e[1, :3] = HOME[1]
    return e


def test_token_reads_only_allowed_keys():
    s = Spy(_ev(meta={"task": "stack_blocks", "object": "cube"}))
    tokens.build_token(s, _ee(), aug=dict(jitter=True, dir_deg=10, drop_p=0.3), rng=np.random.default_rng(0))
    assert s.reads <= tokens.ALLOWED_EVENT_ATTRS, s.reads - tokens.ALLOWED_EVENT_ATTRS


def test_token_independent_of_meta():
    a = tokens.build_token(_ev(meta={"task": "A"}), _ee()); b = tokens.build_token(_ev(meta={"task": "B", "object": "x"}), _ee())
    assert np.array_equal(a, b) and a.shape == (tokens.TOKEN_DIM,)


def test_all_four_skills_have_tokens():
    assert set(SKILLS) == set(tokens.SKILLS) == {"grasp", "place", "press", "move"}
    ts = [tokens.build_token(_ev(s), _ee()) for s in SKILLS]
    assert [int(np.argmax(t[:4])) for t in ts] == [0, 1, 2, 3] and all(t[6] == 1 for t in ts)


def test_token_aug_bounds():
    rng = np.random.default_rng(1)
    for _ in range(50):
        d = tokens.rand_rotate_within(np.array([0, 0, -1.0]), 10, rng)
        assert np.degrees(np.arccos(np.clip(d @ [0, 0, -1.0], -1, 1))) <= 10.01
    t = tokens.build_token(_ev(), _ee(), aug=dict(drop_p=1.0, jitter=False, dir_deg=0), rng=rng)
    assert t[-4:].sum() == 0


def test_relative_features_use_event_arm():
    ee = _ee(); ee[1, :3] += 0.5  # move the right arm only
    a = tokens.build_token(_ev(arm="left"), ee); b = tokens.build_token(_ev(arm="right"), ee)
    assert not np.allclose(a[7 + 4:7 + 7], b[7 + 4:7 + 7])  # rel-to-EE part differs with the acting arm
    assert np.allclose(a[7 + 1:7 + 4], b[7 + 1:7 + 4])      # base-frame part identical


def test_sample_pcd():
    r = np.random.default_rng(0)
    p, v = O.sample_pcd(r.normal(size=(1000, 3)), 256, r); assert p.shape == (256, 3) and v
    q = r.normal(size=(10, 3)); p, v = O.sample_pcd(q, 256, r)
    assert v and len({tuple(x) for x in p.tolist()}) == 10 and {tuple(x) for x in q.astype(np.float32).tolist()} == {tuple(x) for x in p.tolist()}
    p, v = O.sample_pcd(np.zeros((0, 3)), 256, r); assert not v and not p.any()
    p, v = O.sample_pcd(None, 256, r); assert not v


@pytest.fixture(scope="module")
def mock(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("mock"))
    cache = write_mock_dataset(d, 4)  # episode index 2 is dual-arm
    return d, cache


def _label_files(d):
    import glob
    return sorted(glob.glob(os.path.join(d, "labels", "**", "ep_*.npz"), recursive=True))


def test_convert_dataset_roundtrip(mock):
    from l3d.data.format import load_cache, list_cache
    from l3d.data.dataset import ChunkDataset
    d, cache = mock
    paths = list_cache(cache)
    assert len(paths) == 4
    eps = [load_cache(p) for p in paths]
    dual = eps[2]
    assert {e.arm for e in dual.events} == {"left", "right"}
    assert all(e.meta == {} for e in dual.events)  # meta stripped in the cache
    # simultaneous: at frame 0 both arms have a current event, on their own arm
    assert all(dual.cur[0, a] >= 0 and dual.events[dual.cur[0, a]].arm == ("left", "right")[a] for a in range(2))
    assert dual.events[dual.nxt[0, 0]].skill == "place" and dual.nxt[0, 1] == -1  # left: grasp then place; right: press only
    assert (dual.cur[-1] == -1).all()  # everything done at the end
    assert dual.meta["git_rev"] and os.path.exists(dual.meta["src"]) and dual.meta["instance_level"] == "L0"
    ds = ChunkDataset(None, eps, use_pcd=True, train=False, done_window=8)
    b = ds[len(eps[0]) + 3]
    assert b["tok"].shape == (2, 2, tokens.TOKEN_DIM) and b["pcd"].shape == (256, 3) and b["actions"].shape == (16, 14)
    # done label: 1 only near the done step of the current event, masked when no current event
    dsd = ChunkDataset(None, [dual], use_pcd=False, train=False, done_window=8)
    first_done = [dsd[t]["done"].numpy() for t in range(len(dual))]
    assert any(x[0] for x in first_done) and any(x[1] for x in first_done) and not first_done[0].any()
    assert dsd[len(dual) - 1]["done_mask"].sum() == 0


def test_convert_idempotent_and_filters(tmp_path):
    src, dst = str(tmp_path / "labels"), str(tmp_path / "cache")
    write_mock_labels(src, 3)
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(src) for f in fs if f.endswith(".json"))
    for f, upd in zip(files[:2], (dict(success=False), dict(instance_level="L1"))):
        s = json.load(open(f)); s.update(upd); json.dump(s, open(f, "w"))
    assert C.convert_all(src, dst, log=lambda s: None) == 1  # failed + held-out-instance episodes are not converted
    assert C.convert_all(src, dst, log=lambda s: None) == 0  # idempotent
    assert not [f for _, _, fs in os.walk(dst) for f in fs if f.endswith(".tmp")]


def test_training_obs_is_episode_obs_and_runtime_matches(mock, tmp_path):
    """Cache == l3d.obs.episode_obs + sample_pcd (identical arrays); runtime path (make_obs + wrist_pcd + sample_pcd on
    the raw recorded quantities, as live_obs does) reproduces the cached frame for the same rng."""
    from l3d.data.format import load_cache
    from l3d.policy.runtime import LearnedExecutorPolicy
    from l3d import train
    d, cache = mock
    cfg = _cfg("lgeom", tmp_path)
    train.run(cfg, max_steps=2, log=lambda s: None)
    pol = LearnedExecutorPolicy(os.path.join(cfg["out_dir"], "best.pt"), "cpu")
    for npz in _label_files(d)[1:3]:
        side = json.load(open(npz[:-4] + ".json"))
        ep = dict(np.load(npz))
        rel = os.path.relpath(npz, os.path.join(d, "labels"))
        cached = load_cache(os.path.join(cache, rel))
        pol.reset([ContactEvent.from_dict(e) for e in side["events"]])
        for t in (0, 7, len(ep["qpos"]) // 2, len(ep["qpos"]) - 1):
            ob = O.episode_obs(ep, t)
            assert np.array_equal(cached.proprio[t], np.concatenate([ob["qpos"], ob["ee_pose"].ravel(), ob["gripper"]]))
            p, v = O.sample_pcd(ob.get("pcd"), 256, C.frame_rng(side["seed"], t))
            assert np.array_equal(cached.pcd[t], p.astype(np.float16)) and bool(cached.pcd_valid[t]) == v
            # runtime side: what live_obs does from raw quantities
            a = int(ep["wrist_arm"][t])
            pcd = O.wrist_pcd(ep["wrist_depth"][t, a], ep["intrinsic_wrist"], ep["wrist_cam2base"][t, a], ep["tcp_pose"][t, a],
                              ep["ee_pose"][t, a]) if a >= 0 else None
            rob = O.make_obs(ep["qpos"][t], ep["ee_pose"][t], ep["gripper_width"][t], pcd)
            pol.ptr = [0, 0]
            b = pol.prepare(rob, C.frame_rng(side["seed"], t))
            assert np.allclose(b["pcd"].astype(np.float16), cached.pcd[t]) and bool(b["pcd_valid"]) == bool(cached.pcd_valid[t])
            assert np.allclose(b["proprio"], pol.norm.proprio(cached.proprio[t]), atol=1e-5)


def _cfg(name, tmp, n=4):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", name + ".yaml")))
    cfg["data_dir"] = write_mock_dataset(str(tmp / "d"), n)
    cfg["out_dir"] = str(tmp / "o"); cfg["device"] = "cpu"
    cfg["train"].update(batch_size=16, workers=0, val_every=10**9, log_every=5)
    return cfg


@pytest.mark.parametrize("name", ["lblind", "lgeom"])
def test_resume_and_runtime(tmp_path, name):
    from l3d import train
    from l3d.policy.runtime import LearnedExecutorPolicy
    cfg = _cfg(name, tmp_path)
    train.run(cfg, max_steps=4, log=lambda s: None)
    ck = torch.load(os.path.join(cfg["out_dir"], "latest.pt"), weights_only=False)
    assert ck["step"] == 4
    res, model, ds = train.run(cfg, max_steps=8, log=lambda s: None)  # resumes from step 4
    assert json.load(open(os.path.join(cfg["out_dir"], "DONE.json")))["step"] == 8
    pol = LearnedExecutorPolicy(os.path.join(cfg["out_dir"], "best.pt"), "cpu")
    npz = _label_files(os.path.dirname(cfg["data_dir"]))[2]  # dual-arm episode
    ep = dict(np.load(npz)); plan = [ContactEvent.from_dict(e) for e in json.load(open(npz[:-4] + ".json"))["events"]]
    pol.reset(plan)
    ch = pol.act(O.episode_obs(ep, 0))
    assert ch.shape == (8, 14) and np.isfinite(ch).all() and isinstance(pol.event_index, tuple) and len(pol.event_index) == 2


def test_dual_arm_runtime_advancement(tmp_path):
    from l3d import train
    from l3d.policy.runtime import LearnedExecutorPolicy
    cfg = _cfg("lblind", tmp_path)
    train.run(cfg, max_steps=1, log=lambda s: None)
    pol = LearnedExecutorPolicy(os.path.join(cfg["out_dir"], "best.pt"), "cpu")
    mk = lambda sk, arm: ContactEvent(sk, arm, [[0, 0, 0.1]], [0, 0, -1.0], dict(closing_axis=False, approach_dir=True,
                                      target_point=sk != "grasp", waypoints=False), None if sk == "grasp" else [0, 0.1, 0.1]).validate()
    plan = [mk("grasp", "left"), mk("press", "right"), mk("place", "left"), mk("move", "right")]
    pol.reset(plan)
    assert [e.skill for e in pol.queues[0]] == ["grasp", "place"]
    assert [e.skill for e in pol.queues[1]] == ["press", "move"] and pol.event_index == (0, 0) and not pol.finished
    seen = []
    orig = pol.model.encode
    pol.model.encode = lambda b: (seen.append(b["tok"].clone()), orig(b))[1]
    script = iter([(0.9, 0.1), (0.1, 0.8), (0.9, 0.9), (0.2, 0.2)])
    def fake_sample(b, steps):
        pol.model.encode(b)
        return torch.zeros(1, 16, 14), torch.tensor([next(script)])
    pol.model.sample = fake_sample
    ob = dict(qpos=np.zeros(14), ee_pose=np.tile(np.array([0, 0, 0, 1, 0, 0, 0, 1, 0.0]), (2, 1)), gripper=np.ones(2))
    pol.act(ob); assert pol.event_index == (1, 0)           # only the left done head fired
    pol.act(ob); assert pol.event_index == (1, 1)           # then only the right
    # conditioning at the 3rd call: left arm sees [place, null]; right arm sees [move, null]
    pol.act(ob); assert pol.event_index == (2, 2) and pol.finished   # both fire; pointers stop at queue ends
    tok = seen[2][0]
    assert tok[0, 0, 1] == 1 and tok[0, 1, 6] == 0 and tok[1, 0, 3] == 1 and tok[1, 1, 6] == 0
    pol.act(ob); assert pol.event_index == (2, 2)           # no overrun


def test_param_count_in_range():
    from l3d.policy.runtime import build_model
    for name in ("lblind", "lgeom"):
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", name + ".yaml")))
        n = sum(p.numel() for p in build_model(cfg).parameters()) / 1e6
        print(name, f"{n:.2f}M"); assert 10 <= n <= 25


def test_eval_seeds_never_reach_training(tmp_path):
    """Leakage guard: oracle-cached eval-seed episodes live in the labels folder; convert and the loader skip them."""
    from l3d.data.format import list_cache, EVAL_SEED_MIN
    for name in ("ep_0000005.npz", f"ep_{EVAL_SEED_MIN:07d}.npz", "ep_0200003.npz"):
        (tmp_path / name).write_bytes(b"")
    assert [os.path.basename(p) for p in list_cache(str(tmp_path))] == ["ep_0000005.npz"]
    assert C.eligible(dict(success=True, instance_level="L0", seed=7))
    assert not C.eligible(dict(success=True, instance_level="L0", seed=EVAL_SEED_MIN))


# ---- v2: observation history + early-stop metric
def test_n_obs1_backward_compat():
    """n_obs_steps=1 (default) builds the same parameters/outputs as the pre-history model and v1 state dicts load."""
    from l3d.policy.runtime import build_model
    from l3d.policy.model import L3DPolicy
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "lgeom.yaml")))
    assert "n_obs_steps" not in cfg["model"]
    torch.manual_seed(0); m1 = build_model(cfg).eval()
    torch.manual_seed(0); m2 = L3DPolicy(horizon=16, use_pcd=True, emb=256, dims=(128, 256, 512)).eval()
    sd = m2.state_dict()
    assert m1.k == 1 and list(m1.state_dict()) == list(sd) and all(torch.equal(m1.state_dict()[k], sd[k]) for k in sd)
    m1.load_state_dict(sd)
    r = np.random.default_rng(0)
    b = dict(proprio=torch.tensor(r.normal(size=(3, 34)), dtype=torch.float32), tok=torch.zeros(3, 2, 2, tokens.TOKEN_DIM),
             pcd=torch.tensor(r.normal(size=(3, 256, 3)), dtype=torch.float32), pcd_valid=torch.ones(3), pcd_arm=torch.zeros(3, dtype=torch.long))
    assert torch.equal(m1.encode(b), m2.encode(b))
    torch.manual_seed(1); x1, d1 = m1.sample(b); torch.manual_seed(1); x2, d2 = m2.sample(b)
    assert torch.equal(x1, x2) and torch.equal(d1, d2)


def test_history_runtime_equals_dataset_windows(tmp_path):
    """Runtime rolling buffer (act() every `stride` frames) == dataset proprio windows (oldest first, frame-0 padding)."""
    from l3d import train
    from l3d.data.format import load_cache
    from l3d.data.dataset import ChunkDataset
    from l3d.policy.runtime import LearnedExecutorPolicy
    cfg = _cfg("lblind_v2", tmp_path)
    assert cfg["model"]["n_obs_steps"] == 2 and cfg["train"]["early_stop_metric"] == "val_action_mse"
    for k, stride in ((2, 8), (3, 4)):
        cfg["model"].update(n_obs_steps=k, obs_stride=stride); cfg["out_dir"] = str(tmp_path / f"o{k}")
        train.run(cfg, max_steps=1, log=lambda s: None)
        pol = LearnedExecutorPolicy(os.path.join(cfg["out_dir"], "best.pt"), "cpu")
        assert pol.k == k and pol.model.k == k
        npz = _label_files(os.path.dirname(cfg["data_dir"]))[2]
        side = json.load(open(npz[:-4] + ".json")); ep = dict(np.load(npz))
        ce = load_cache(os.path.join(cfg["data_dir"], os.path.relpath(npz, os.path.join(os.path.dirname(cfg["data_dir"]), "labels"))))
        ds = ChunkDataset(None, [ce], stats=pol.norm.s, horizon=16, use_pcd=False, train=False, n_obs_steps=k, obs_stride=stride)
        pol.reset([ContactEvent.from_dict(e) for e in side["events"]])
        seen = []
        orig = pol.model.sample
        pol.model.sample = lambda b, steps: (seen.append(b["proprio"][0].numpy().copy()), orig(b, steps))[1]
        ts = list(range(0, len(ce), stride))
        for t in ts:
            pol.act(O.episode_obs(ep, t))
        assert len(pol.hist) == k - 1
        for t, got in zip(ts, seen):
            want = ds[t]["proprio"].numpy()
            assert got.shape == (k, 34) and np.allclose(got, want, atol=1e-5), (t, k)
        pol.reset([]); assert pol.hist == []  # reset clears the buffer


def test_early_stop_metric_selection(tmp_path):
    """val_action_mse: best.pt is the evaluation with the lowest logged val action MSE; default metric is val_loss with
    the old log format."""
    import re
    from l3d import train
    logs = []
    cfg = _cfg("lblind", tmp_path, n=6)
    cfg["train"].update(val_every=2, patience=3, val_frac=0.34, lr=1e-3)
    train.run(cfg, max_steps=4, log=logs.append)
    assert any(re.search(r"step 2 val \d", l) for l in logs) and not any("val_action_mse" in l for l in logs)
    logs.clear(); cfg["train"]["early_stop_metric"] = "val_action_mse"; cfg["out_dir"] = str(tmp_path / "mse")
    train.run(cfg, max_steps=30, resume=False, log=logs.append)
    ev = [(int(m.group(1)), float(m.group(3))) for l in logs if (m := re.search(r"step (\d+) val_loss ([\d.]+) val_action_mse ([\d.]+)", l))]
    assert len(ev) >= 3
    assert torch.load(os.path.join(cfg["out_dir"], "best.pt"), weights_only=False)["step"] == min(ev, key=lambda e: e[1])[0]


@pytest.mark.parametrize("name", ["lblind_v2", "lgeom_v2"])
def test_v2_configs_same_as_v1(name):
    ld = lambda n: yaml.safe_load(open(os.path.join(ROOT, "configs", n + ".yaml")))
    v1, v2 = ld(name[:-3]), ld(name)
    assert v2["model"]["n_obs_steps"] == 2 and v2["train"]["early_stop_metric"] == "val_action_mse"
    m2 = {k: v for k, v in v2["model"].items() if k not in ("n_obs_steps", "obs_stride")}
    t2 = {k: v for k, v in v2["train"].items() if k != "early_stop_metric"}
    assert m2 == v1["model"] and t2 == v1["train"] and v2["aug"] == v1["aug"]
