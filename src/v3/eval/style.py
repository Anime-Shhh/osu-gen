"""Mapper-style test: does "map like X" move generated maps toward X's real maps?

A style profile is the mean of per-map features that describe how a map is built rather than how hard it is
(slider share, jump size at 1/2 and 1 beat in circle radii, stream share, sharp-angle share, slider shapes,
SV changes, stacking). Profiles come from each mapper's training charts.

    python -m src.v3.eval.style profile [--data ROOT] [--top 40] [--per 60]
        profiles of the most frequent mappers -> evals/style/profiles.json, plus the most distinct few
    python -m src.v3.eval.style compare [--data ROOT] --base SYSTEM --as NAME=SYSTEM [--as ...]
        the same eval songs generated with no mapper (base) and "as" each mapper -> evals/<set>/style.md

The comparison reports, per mapper, how far the "as X" maps are from X's profile versus the no-mapper maps
(standardized feature distance, lower is closer), and how often a nearest-profile rule recognizes which
mapper a generated map was asked to imitate (chance = 1 / number of mappers).
"""
from __future__ import annotations

import argparse
import collections
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from src.v3.common import io
from src.v3.eval.metrics import map_distributions, summarize_chart

# Features used for distances (difficulty-robust); density and spread are reported but not used.
STYLE = ("slider_frac", "jump_half", "jump_one", "quarter_share", "sharp_turn", "linear_share", "circle_share",
         "sv_changes", "stack_share", "slider_beats")
REPORT = STYLE + ("density", "spread")
LABEL = {"slider_frac": "slider share", "jump_half": "jump @1/2 (radii)", "jump_one": "jump @1 (radii)",
         "quarter_share": "1/4 gaps", "sharp_turn": "sharp angles", "linear_share": "linear sliders",
         "circle_share": "arc sliders", "sv_changes": "SV changes/min", "stack_share": "stacked 1/4",
         "slider_beats": "slider beats", "density": "objects/min", "spread": "spread px"}


def _median_in(values, gaps, lo, hi) -> float:
    v, g = np.asarray(values, float), np.asarray(gaps, float)
    m = (g > lo) & (g < hi)
    return float(np.median(v[m])) if m.any() else math.nan


def features(text: str) -> dict | None:
    s = summarize_chart(text)
    if s is None or len(s["time"]) < 20:
        return None
    d = map_distributions(s)
    gaps = np.diff(s["beat_pos"])
    gaps = gaps[gaps > 1e-3]
    turn = np.abs(np.asarray(d["turn"], float))
    curves = np.asarray(d["curves"], int)
    return {"slider_frac": d["slider_frac"],
            "jump_half": _median_in(d["jump_r"], d["jump_gap_beats"], 0.45, 0.55),
            "jump_one": _median_in(d["jump_r"], d["jump_gap_beats"], 0.95, 1.05),
            "quarter_share": float(np.mean(gaps <= 0.26)) if len(gaps) else math.nan,
            "sharp_turn": float(np.mean(turn > 2 * math.pi / 3)) if len(turn) else math.nan,
            "linear_share": float(np.mean(curves == 1)) if len(curves) else math.nan,
            "circle_share": float(np.mean(curves == 2)) if len(curves) else math.nan,
            "sv_changes": d["sv_changes_per_min"],
            "stack_share": float(np.mean(d["stack"])) if len(d["stack"]) else math.nan,
            "slider_beats": float(np.median(d["slider_beats"])) if len(d["slider_beats"]) else math.nan,
            "density": d["density_per_min"], "spread": d["spread_px"]}


def _features_file(path: str) -> dict | None:
    try:
        return features(Path(path).read_text(encoding="utf-8", errors="replace"))
    except Exception:          # one unreadable chart must not stop a profile
        return None


def _matrix(rows: list[dict], keys=STYLE) -> np.ndarray:
    return np.array([[r.get(k, math.nan) for k in keys] for r in rows], float)


def _mean(rows: list[dict]) -> dict:
    m = _matrix(rows, REPORT)
    return {k: float(np.nanmean(m[:, i])) if np.isfinite(m[:, i]).any() else math.nan for i, k in enumerate(REPORT)}


class Scale:
    """Standardize style features by the spread of individual human maps (pooled over profiled mappers)."""

    def __init__(self, rows: list[dict]):
        m = _matrix(rows)
        self.mu, self.sd = np.nanmean(m, 0), np.nanstd(m, 0) + 1e-9

    def z(self, rows_or_mean) -> np.ndarray:
        m = _matrix(rows_or_mean if isinstance(rows_or_mean, list) else [rows_or_mean])
        z = (m - self.mu) / self.sd
        return np.where(np.isfinite(z), z, 0.0)


def _pool_map(fn, items, workers=None):
    workers = workers or min(32, os.cpu_count() or 4)
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(fn, items, chunksize=8)


def run_profile(root: Path, top: int, per: int, pick: int) -> dict:
    from src.v3.data import mappers as MAPPERS
    from src.v3.data.cache import load_manifest
    from src.v3.data.jobs import load_index
    table = MAPPERS.load(root)
    rows, _ = load_manifest(root)
    native = {r["chart_sha256"]: r["native_path"] for r in load_index(synthetic=False)}
    by_id = collections.defaultdict(list)
    for r in rows:
        if r.get("split") == "train" and r.get("rhythm_ok") and not r.get("synthetic"):
            mid = table["charts"].get(r["chart_sha256"], 0)
            if 0 < mid <= top and r["chart_sha256"] in native:
                by_id[mid].append(r["chart_sha256"])
    jobs = []
    for mid, shas in by_id.items():
        for sha in sorted(shas)[:per]:
            jobs.append((mid, native[sha]))
    feats = _pool_map(_features_file, [p for _, p in jobs])
    maps = collections.defaultdict(list)
    for (mid, _), f in zip(jobs, feats):
        if f is not None:
            maps[mid].append(f)
    everyone = [f for fs in maps.values() for f in fs]
    scale = Scale(everyone)
    profiles = {table["names"][mid - 1]: {"id": mid, "maps": len(fs), "mean": _mean(fs)} for mid, fs in maps.items()}
    names = sorted(profiles, key=lambda n: profiles[n]["id"])
    cent = {n: scale.z(profiles[n]["mean"])[0] for n in names}
    # Greedy farthest-point choice of the most distinct styles, starting from the most frequent mapper.
    chosen = [names[0]]
    while len(chosen) < min(pick, len(names)):
        chosen.append(max((n for n in names if n not in chosen),
                          key=lambda n: min(np.linalg.norm(cent[n] - cent[c]) for c in chosen)))
    out = {"top": top, "per": per, "features": list(STYLE), "profiles": profiles, "distinct": chosen,
           "scale": {"mu": scale.mu.tolist(), "sd": scale.sd.tolist()}}
    io.write_json_atomic(root / "evals" / "style" / "profiles.json", out)
    io.write_json_atomic(root / "evals" / "style" / "profile_maps.json",
                         {table["names"][mid - 1]: fs for mid, fs in maps.items()})
    return out


def _system_features(root: Path, set_name: str, system: str, shas: list[str]) -> dict[str, dict]:
    from src.v3.eval.harness import system_dir
    d = system_dir(root, set_name, system)
    paths = [(s, d / f"{s}.osu") for s in shas]
    feats = _pool_map(_features_file, [str(p) for _, p in paths if p.exists()])
    have = [s for s, p in paths if p.exists()]
    return {s: f for s, f in zip(have, feats) if f is not None}


def run_compare(root: Path, set_name: str, base: str, styles: dict[str, str]) -> str:
    from src.v3.eval.harness import eval_rows
    prof = io.read_json(root / "evals" / "style" / "profiles.json")
    maps = io.read_json(root / "evals" / "style" / "profile_maps.json")
    scale = Scale([f for fs in maps.values() for f in fs])
    missing = [n for n in styles if n not in prof["profiles"]]
    if missing:
        raise SystemExit(f"no profile for {missing}; rerun profile with a larger --top")
    rows = eval_rows(root, set_name)
    shas = [r["chart_sha256"] for r in rows]
    gen = {"none": _system_features(root, set_name, base, shas)}
    for name, system in styles.items():
        gen[name] = _system_features(root, set_name, system, shas)
    common = [s for s in shas if all(s in g for g in gen.values())]
    names = list(styles)
    cent = {n: scale.z(prof["profiles"][n]["mean"])[0] for n in names}
    z = {k: scale.z([g[s] for s in common]) for k, g in gen.items()}
    rng = np.random.default_rng(0)

    def boot(v):   # mean and 95% interval over charts
        v = np.asarray(v, float)
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
        return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    lines = [f"# Mapper style test on {set_name} ({len(common)} songs, same seeds)", "",
             f"No-mapper system: `{base}`. Profiles: each mapper's training charts (up to {prof['per']} maps).", "",
             "Distance = standardized style-feature distance to the mapper's profile (lower = closer). "
             "Recognized = share of maps whose nearest profile, among the mappers below, is the one requested "
             f"(chance {1 / len(names):.0%}).", "",
             "| mapper | maps in profile | distance: no mapper | distance: as mapper | closer by | recognized: no mapper | recognized: as mapper |",
             "|---|---|---|---|---|---|---|"]
    near = lambda zz: np.argmin(np.stack([np.linalg.norm(zz - cent[n], axis=1) for n in names], 1), 1)
    near_none = near(z["none"])
    result = {"set": set_name, "base": base, "styles": styles, "songs": len(common), "mappers": {}}
    for i, n in enumerate(names):
        d0 = np.linalg.norm(z["none"] - cent[n], axis=1)
        d1 = np.linalg.norm(z[n] - cent[n], axis=1)
        diff = boot(d0 - d1)
        rec0, rec1 = float(np.mean(near_none == i)), float(np.mean(near(z[n]) == i))
        result["mappers"][n] = {"dist_none": float(d0.mean()), "dist_as": float(d1.mean()), "closer_by": diff,
                                "recognized_none": rec0, "recognized_as": rec1}
        lines.append(f"| {n} | {prof['profiles'][n]['maps']} | {d0.mean():.2f} | {d1.mean():.2f} | "
                     f"{diff[0]:.2f} [{diff[1]:.2f}, {diff[2]:.2f}] | {rec0:.0%} | {rec1:.0%} |")
    lines += ["", "Feature means (real = the mapper's training maps; as = generated as that mapper; none = no mapper):", "",
              "| feature | none | " + " | ".join(f"{n} real | {n} as" for n in names) + " |",
              "|---|---|" + "---|---|" * len(names)]
    none_mean = _mean([gen["none"][s] for s in common])
    as_mean = {n: _mean([gen[n][s] for s in common]) for n in names}
    for k in REPORT:
        cells = [f"{prof['profiles'][n]['mean'][k]:.2f} | {as_mean[n][k]:.2f}" for n in names]
        lines.append(f"| {LABEL[k]} | {none_mean[k]:.2f} | " + " | ".join(cells) + " |")
    result["feature_means"] = {"none": none_mean, **{f"{n}:as": as_mean[n] for n in names},
                               **{f"{n}:real": prof["profiles"][n]["mean"] for n in names}}
    text = "\n".join(lines) + "\n"
    io.write_json_atomic(root / "evals" / set_name / "style.json", result)
    with io.atomic_path(root / "evals" / set_name / "style.md") as tmp:
        Path(tmp).write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.v3.eval.style")
    p.add_argument("command", choices=["profile", "compare"])
    p.add_argument("--data", default=None)
    p.add_argument("--set", default="val300")
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--per", type=int, default=60)
    p.add_argument("--pick", type=int, default=4)
    p.add_argument("--base")
    p.add_argument("--as", dest="styles", action="append", default=[], help="NAME=SYSTEM")
    a = p.parse_args(argv)
    from src.v3.eval.harness import _root
    root = _root(a.data)
    if a.command == "profile":
        out = run_profile(root, a.top, a.per, a.pick)
        for n, v in sorted(out["profiles"].items(), key=lambda kv: kv[1]["id"]):
            m = v["mean"]
            print(f"{v['id']:>3} {n:<18} maps={v['maps']:>3} " + " ".join(f"{k}={m[k]:.2f}" for k in REPORT))
        print("most distinct:", out["distinct"])
    else:
        styles = dict(s.split("=", 1) for s in a.styles)
        print(run_compare(root, a.set, a.base, styles))


if __name__ == "__main__":
    main()
