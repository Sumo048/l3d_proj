"""Aggregate per-episode JSONL eval logs into success rates, paired bootstrap CIs, paired diffs.

Usage: python -m l3d.eval.aggregate RUN1.jsonl [RUN2.jsonl ...] --out_prefix results/eval/table1
                [--group level,noise_cm,fields,plan_source] [--per_task] [--n_boot 10000]

A "cell" is the --group columns (excluding executor). Pairing unit = (task, seed) within a cell.
Episodes with valid == False (infrastructure errors, e.g. unstable scene) are dropped for ALL
executors on that unit so comparisons stay paired. If rows carry `model_seed` (several trained
policies of one executor), the bootstrap is hierarchical: units and model seeds both resampled.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def load_rows(paths: Iterable[str]) -> List[dict]:
    rows = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # truncated last line of a killed shard
    return rows


def _mseed(r: dict):
    """Trained-model seed of a row: model_seed if present, else rollout's --model_tag (e.g. "s1"), else 0."""
    if "model_seed" in r:
        return str(r["model_seed"])
    return str(r.get("model_tag") or 0)


def episode_key(r: dict) -> Tuple:
    return (r["task"], r["level"], int(r["seed"]), r["executor"], float(r.get("noise_cm", 0)),
            r.get("fields", "all"), r.get("plan_source", "oracle"), _mseed(r))


def dedup(rows: List[dict]) -> List[dict]:
    """Keep the last row per episode key."""
    d = {}
    for r in rows:
        d[episode_key(r)] = r
    return list(d.values())


def bootstrap_ci(data: np.ndarray, n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float, float]:
    """data: [n_units] or [n_units, n_model_seeds]. Returns (mean, lo, hi).
    Resamples units; if 2-D also resamples model-seed columns (hierarchical)."""
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    n, m = data.shape
    if n == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    ui = rng.integers(0, n, size=(n_boot, n))
    if m > 1:
        mi = rng.integers(0, m, size=(n_boot, m))
        vals = np.array([data[np.ix_(ui[b], mi[b])].mean() for b in range(n_boot)])
    else:
        vals = data[ui, 0].mean(axis=1)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(data.mean()), float(lo), float(hi)


def paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, alpha: float = 0.05,
                   seed: int = 0) -> Tuple[float, float, float]:
    """Paired bootstrap of mean(a) - mean(b) over the SAME units (rows)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    assert a.shape[0] == b.shape[0], "paired data must share units"
    n = a.shape[0]
    if n == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    ui = rng.integers(0, n, size=(n_boot, n))
    ma, mb = a.shape[1], b.shape[1]
    if ma == 1 and mb == 1:
        vals = (a[:, 0] - b[:, 0])[ui].mean(axis=1)
    else:
        vals = np.empty(n_boot)
        for i in range(n_boot):
            ja = rng.integers(0, ma, size=ma)
            jb = rng.integers(0, mb, size=mb)
            vals[i] = a[np.ix_(ui[i], ja)].mean() - b[np.ix_(ui[i], jb)].mean()
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def _fmt(p, lo, hi):
    return f"{100 * p:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


_DEFAULTS = {"fields": "all", "plan_source": "oracle", "noise_cm": 0.0}


def _mat(units: Dict, ulist, ms):
    m = np.array([[units[u].get(k, np.nan) for k in ms] for u in ulist], dtype=float)
    rowmean = np.nanmean(m, axis=1, keepdims=True)
    return np.where(np.isnan(m), rowmean, m)


def build_tables(rows: List[dict], group: Sequence[str] = ("level", "noise_cm", "fields", "plan_source"),
                 n_boot: int = 10000, per_task: bool = False):
    """Returns (rate_rows, diff_rows)."""
    rows = dedup(rows)

    def ukey(r):
        return (r["task"], r["level"], int(r["seed"]), float(r.get("noise_cm", 0)), r.get("fields", "all"),
                r.get("plan_source", "oracle"))

    bad = {ukey(r) for r in rows if not r.get("valid", True)}
    rows = [r for r in rows if ukey(r) not in bad]
    gkeys = list(group) + (["task"] if per_task else [])
    cells: Dict[Tuple, Dict[str, Dict[Tuple, Dict]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in rows:
        cell = tuple(r.get(k, _DEFAULTS.get(k)) for k in gkeys)
        unit = (r["task"], r["level"], int(r["seed"]), float(r.get("noise_cm", 0)), r.get("fields", "all"),
                r.get("plan_source", "oracle"))
        cells[cell][r["executor"]][unit][_mseed(r)] = float(bool(r["success"]))
    rate_rows, diff_rows = [], []
    for cell, ex in sorted(cells.items(), key=lambda kv: str(kv[0])):
        info = {e: (sorted(units), sorted({m for u in units.values() for m in u}), units)
                for e, units in ex.items()}
        for e in sorted(info):
            ulist, ms, units = info[e]
            p, lo, hi = bootstrap_ci(_mat(units, ulist, ms), n_boot)
            rate_rows.append(dict(zip(gkeys, cell), executor=e, n=len(ulist), n_model_seeds=len(ms),
                                  success=p, ci_lo=lo, ci_hi=hi))
        names = sorted(info)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                shared = sorted(set(info[a][0]) & set(info[b][0]))
                if not shared:
                    continue
                d, lo, hi = paired_diff_ci(_mat(info[a][2], shared, info[a][1]),
                                           _mat(info[b][2], shared, info[b][1]), n_boot)
                diff_rows.append(dict(zip(gkeys, cell), a=a, b=b, n_paired=len(shared), diff=d, ci_lo=lo,
                                      ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    return rate_rows, diff_rows


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def to_markdown(rate_rows, diff_rows) -> str:
    out = []
    if rate_rows:
        keys = [k for k in rate_rows[0] if k not in ("success", "ci_lo", "ci_hi")]
        out.append("### Success rate % [95% paired-bootstrap CI]\n")
        out.append("| " + " | ".join(keys + ["success"]) + " |")
        out.append("|" + "---|" * (len(keys) + 1))
        for r in rate_rows:
            out.append("| " + " | ".join(str(r[k]) for k in keys) + " | "
                       + _fmt(r["success"], r["ci_lo"], r["ci_hi"]) + " |")
    if diff_rows:
        keys = [k for k in diff_rows[0] if k not in ("diff", "ci_lo", "ci_hi", "excludes_zero")]
        out.append("\n### Paired difference a - b, percentage points [95% CI]\n")
        out.append("| " + " | ".join(keys + ["diff", "CI excludes 0"]) + " |")
        out.append("|" + "---|" * (len(keys) + 2))
        for r in diff_rows:
            out.append("| " + " | ".join(str(r[k]) for k in keys) + " | " + _fmt(r["diff"], r["ci_lo"], r["ci_hi"])
                       + f" | {'yes' if r['excludes_zero'] else 'no'} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out_prefix", default=None)
    ap.add_argument("--group", default="level,noise_cm,fields,plan_source")
    ap.add_argument("--per_task", action="store_true")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(argv)
    rr, dr = build_tables(load_rows(a.files), a.group.split(","), a.n_boot, a.per_task)
    md = to_markdown(rr, dr)
    if a.out_prefix:
        write_csv(a.out_prefix + "_rates.csv", rr)
        write_csv(a.out_prefix + "_diffs.csv", dr)
        with open(a.out_prefix + ".md", "w") as f:
            f.write(md)
    print(md)


if __name__ == "__main__":
    main()
