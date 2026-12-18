"""Dataset-wide "what do the clicks follow" study: human charts by genre, and v3 against the human chart of the
same song. Per-chart measurements come from src.v3.eval.tracking.

    python -m src.v3.eval.tracking_dataset make-sets [--n 60]          # held-out genre eval sets (val + test)
    python -m src.v3.eval.tracking_dataset select [--per-genre 150]   # human sample + eval-set songs
    python -m src.v3.eval.tracking_dataset features --shard I --shards N   # GPU: Demucs stems -> onset features
    python -m src.v3.eval.tracking_dataset analyse --systems val300:v3-full genre_hiphop:v3-rel ...   # CPU
    python -m src.v3.eval.tracking_dataset report

Everything lives under DATA_ROOT/evals/tracking/. Genres come from osu_api/genres.json
(python -m src.v3.data.osu_api genres). Human charts are moved into audio time with their stratum's offset
correction, generated maps with their sidecar's offset, exactly as the eval harness does.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import multiprocessing as mp
import traceback
from pathlib import Path

import numpy as np

from src.v3.common import io
from src.v3.common.sharding import array_task, cpu_count, stable_bucket
from src.v3.eval import tracking as T

GROUPS = {3: "anime", 9: "hip hop", 5: "pop", 4: "rock", 10: "electronic", 2: "video game", 11: "metal"}
OTHER = "other"
TARGET_STARS = (3.0, 4.5, 6.0)


def _root(arg):
    from src.v3.data.jobs import ROOT
    return Path(arg) if arg else ROOT


def out_dir(root: Path) -> Path:
    return root / "evals" / "tracking"


def _genres(root: Path) -> tuple[dict, dict]:
    g = io.read_json(root / "osu_api" / "genres.json")
    return g["genre"], g["language"]


def _group(gid) -> str:
    return GROUPS.get(gid, OTHER) if gid is not None else "unknown"


def _rows(root: Path):
    from src.v3.data.cache import load_manifest
    from src.v3.data.jobs import load_index
    rows, _ = load_manifest(root)
    index = {r["chart_sha256"]: r for r in load_index(synthetic=False)}
    genre, lang = _genres(root)
    out = []
    for r in rows:
        if r.get("synthetic") or not r.get("rhythm_ok") or r["chart_sha256"] not in index:
            continue
        sid = str(r.get("beatmap_set_id") or "")
        out.append(dict(r, native_path=index[r["chart_sha256"]]["native_path"],
                        audio_locator=index[r["chart_sha256"]]["audio"],
                        genre=_group(genre.get(sid)), language=lang.get(sid)))
    return out


# ------------------------------------------------------------------ sets / selection

def make_sets(root: Path, n: int = 60, genres=("hip hop", "anime", "pop", "rock", "electronic")) -> dict:
    """genre_<name>: up to n held-out songs (val + test splits), one chart each (closest to 5 stars, 3..6.5)."""
    rows = [r for r in _rows(root) if r.get("split") in ("val", "test") and 3.0 <= float(r["stars"]) <= 6.5]
    sets_path = root / "manifest" / "eval_sets.json"
    sets = io.read_json(sets_path)
    made = {}
    for g in genres:
        by_song = collections.defaultdict(list)
        for r in rows:
            if r["genre"] == g:
                by_song[r["audio_sha256"]].append(r)
        songs = sorted(by_song, key=lambda a: stable_bucket(a, 1 << 30))[:n]
        shas = [min(by_song[a], key=lambda r: abs(float(r["stars"]) - 5.0))["chart_sha256"] for a in songs]
        name = "genre_" + g.replace(" ", "")
        if name in sets and sets[name] != shas:
            raise RuntimeError(f"{name} already exists with different charts")
        sets[name] = shas
        made[name] = len(shas)
    io.write_json_atomic(sets_path, sets)
    return made


def select(root: Path, per_genre: int = 150, eval_sets=("val300",)) -> dict:
    rows = _rows(root)
    pick = {}
    by_genre = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if 2.0 <= float(r["stars"]) <= 7.5:
            by_genre[r["genre"]][r["audio_sha256"]].append(r)
    for g, songs in by_genre.items():
        if g == "unknown":
            continue
        for a in sorted(songs, key=lambda a: stable_bucket("sample:" + a, 1 << 30))[:per_genre]:
            chosen = []
            for target in TARGET_STARS:
                c = min(songs[a], key=lambda r: abs(float(r["stars"]) - target))
                if c not in chosen:
                    chosen.append(c)
            for c in chosen:
                pick.setdefault(c["chart_sha256"], dict(c, roles=[]))["roles"].append("sample")
    by_sha = {r["chart_sha256"]: r for r in rows}
    sets = io.read_json(root / "manifest" / "eval_sets.json")
    for name in eval_sets:
        for sha in sets[name]:
            if sha in by_sha:
                pick.setdefault(sha, dict(by_sha[sha], roles=[]))["roles"].append(name)
    keep = ("chart_sha256", "audio_sha256", "beatmap_set_id", "genre", "language", "stars", "split",
            "offset_correction_ms", "native_path", "audio_locator", "roles", "diff_name")
    charts = [{k: c.get(k) for k in keep} for c in pick.values()]
    out = {"charts": charts, "eval_sets": list(eval_sets), "per_genre": per_genre}
    io.write_json_atomic(out_dir(root) / "selection.json", out)
    songs = {c["audio_sha256"] for c in charts}
    count = collections.Counter(c["genre"] for c in charts if "sample" in c["roles"])
    return {"charts": len(charts), "songs": len(songs), "sample_charts_by_genre": dict(count)}


# ------------------------------------------------------------------ features (GPU)

def feature_path(root: Path, audio_sha: str) -> Path:
    return out_dir(root) / "feats" / audio_sha[:2] / f"{audio_sha}.npz"


def features(root: Path, shard: int, shards: int) -> None:
    from src.v3.data.audio import read_locator
    sel = io.read_json(out_dir(root) / "selection.json")
    loc = {}
    for c in sel["charts"]:
        loc.setdefault(c["audio_sha256"], c["audio_locator"])
    todo = [a for a in sorted(loc) if stable_bucket(a, shards) == shard and not feature_path(root, a).exists()]
    print(f"shard {shard}/{shards}: {len(todo)} songs to separate", flush=True)
    errors = out_dir(root) / "feats" / f"errors-{shard}.jsonl"
    errors.parent.mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(todo, 1):
        try:
            stems = T.split_stems(read_locator(loc[a]))
            T.save_features(feature_path(root, a), T.stem_features(stems, 0.0))
        except Exception as e:                                   # noqa: BLE001 - logged, the song is skipped
            with open(errors, "a") as f:
                f.write(json.dumps({"audio_sha256": a, "error": repr(e)[:300]}) + "\n")
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)


# ------------------------------------------------------------------ analysis (CPU)

def _calibrate(root: Path, charts: list[dict], n_songs: int = 300) -> dict:
    by_song = collections.defaultdict(list)
    for c in charts:
        by_song[c["audio_sha256"]].append(c)
    songs = [a for a in sorted(by_song, key=lambda a: stable_bucket("calib:" + a, 1 << 30))
             if feature_path(root, a).exists()][:n_songs]
    res = {s: [] for s in T.STEMS}
    for a in songs:
        feats = T.load_features(feature_path(root, a), 0.0)
        items = [(Path(c["native_path"]).read_text(encoding="utf-8", errors="replace"),
                  float(c.get("offset_correction_ms") or 0.0)) for c in by_song[a]]
        try:
            r = T.residuals(feats, items)
        except Exception:                                         # noqa: BLE001
            continue
        for s in T.STEMS:
            res[s].append(r[s])
    pooled = {s: np.concatenate(res[s]) if res[s] else np.zeros(0) for s in T.STEMS}
    lag = {s: float(np.median(v)) if len(v) else T.DEFAULT_LAG_MS[s] for s, v in pooled.items()}
    spread = {s: [float(np.percentile(v, q)) for q in (25, 75)] if len(v) else None for s, v in pooled.items()}
    return {"lag_ms": lag, "iqr_ms": spread, "songs": len(songs)}


def _jobs(root: Path, sel: dict, systems: list[tuple[str, str]]):
    """(audio_sha, [(chart record, source, set, osu path, shift)])"""
    by_song = collections.defaultdict(list)
    for c in sel["charts"]:
        shift = float(c.get("offset_correction_ms") or 0.0)
        by_song[c["audio_sha256"]].append((c, "human", "sample" if "sample" in c["roles"] else c["roles"][0],
                                           c["native_path"], shift))
        for set_name, system in systems:
            if set_name not in c["roles"]:
                continue
            d = root / "evals" / set_name / system
            side = d / f"{c['chart_sha256']}.json"
            osu = d / f"{c['chart_sha256']}.osu"
            if side.exists() and osu.exists():
                meta = io.read_json(side)
                if "error" not in meta and "na" not in meta:
                    by_song[c["audio_sha256"]].append((c, system, set_name, str(osu), float(meta.get("offset_ms") or 0.0)))
    return sorted(by_song.items())


def _analyse_song(args):
    root, a, items, lag = args
    p = feature_path(Path(root), a)
    if not p.exists():
        return [], None
    feats = T.load_features(p, lag)
    rows, slots = [], []
    for c, source, set_name, osu, shift in items:
        try:
            r = T.analyse(Path(osu).read_text(encoding="utf-8", errors="replace"), feats, shift_ms=shift)
        except Exception as e:                                     # noqa: BLE001
            rows.append({"chart_sha256": c["chart_sha256"], "source": source, "set": set_name, "error": repr(e)[:200]})
            continue
        tab = r.pop("_table")
        rows.append({"chart_sha256": c["chart_sha256"], "audio_sha256": a, "source": source, "set": set_name,
                     "genre": c["genre"], "language": c["language"], "stars": c["stars"], **r})
        sa = T.slot_arrays(tab, r["windows"])
        sa["row"] = np.full(len(tab.t_ms), len(rows) - 1, np.int32)
        slots.append(sa)
    if not slots:
        return rows, None
    return rows, {k: np.concatenate([s[k] for s in slots]) for k in slots[0]}


def analyse(root: Path, systems: list[tuple[str, str]], workers: int) -> dict:
    d = out_dir(root)
    sel = io.read_json(d / "selection.json")
    humans = [c for c in sel["charts"]]
    cal = _calibrate(root, humans)
    io.write_json_atomic(d / "calibration.json", cal)
    print("calibration:", json.dumps(cal), flush=True)
    jobs = [(str(root), a, items, cal["lag_ms"]) for a, items in _jobs(root, sel, systems)]
    all_rows, slot_parts, offset = [], collections.defaultdict(list), 0
    with mp.Pool(workers) as pool:
        for i, (rows, slots) in enumerate(pool.imap_unordered(_analyse_song, jobs, chunksize=2), 1):
            if slots is not None:
                slots["row"] = slots["row"] + offset
                for k, v in slots.items():
                    slot_parts[k].append(v)
            all_rows += rows
            offset += len(rows)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)} songs", flush=True)
    io.write_jsonl_atomic(d / "charts.jsonl", all_rows)
    io.write_npz_atomic(d / "slots.npz", **{k: np.concatenate(v) for k, v in slot_parts.items()})
    return {"charts": len(all_rows), "errors": sum(1 for r in all_rows if "error" in r)}


# ------------------------------------------------------------------ report

def _boot(values_by_song: dict[str, list[float]], reps: int = 1000, seed: int = 0):
    """Mean over songs (each song = mean of its charts) with a song-bootstrap 95% interval."""
    keys = [k for k, v in values_by_song.items() if v]
    if not keys:
        return None
    m = np.array([np.mean(values_by_song[k]) for k in keys])
    rng = np.random.default_rng(seed)
    bs = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(reps)]
    return float(m.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(keys)


METRICS = {
    "follow vocals": lambda c: c["follow"]["vocals"],
    "follow drums": lambda c: c["follow"]["drums"],
    "follow bass": lambda c: c["follow"]["bass"],
    "follow other": lambda c: c["follow"]["other"],
    "P(event | vocals only)": lambda c: c["p_event"]["vocals_only"],
    "P(event | drums only)": lambda c: c["p_event"]["drums_only"],
    "P(event | both)": lambda c: c["p_event"]["both"],
    "P(event | nothing)": lambda c: c["p_event"]["nothing"],
    "vocals-only minus drums-only": lambda c: (None if c["p_event"]["vocals_only"] is None or c["p_event"]["drums_only"] is None
                                               else c["p_event"]["vocals_only"] - c["p_event"]["drums_only"]),
    "logit vocals - drums": lambda c: c["logit"]["vocals"] - c["logit"]["drums"],
    "follow vocals @1/4": lambda c: c["follow_by_position"]["vocals"]["1/4"],
    "follow vocals @1/3+1/6": lambda c: _mean2(c["follow_by_position"]["vocals"]["1/3"], c["follow_by_position"]["vocals"]["1/6"]),
    "follow drums @1/4": lambda c: c["follow_by_position"]["drums"]["1/4"],
    "events: vocals only": lambda c: c["events_explained"]["vocals_only"],
    "events: drums only": lambda c: c["events_explained"]["drums_only"],
    "events: nothing": lambda c: c["events_explained"]["nothing"],
    "song: vocal onsets on a drum hit": lambda c: c["song"]["vocal_on_drum"],
    "song: vocal onsets off 1/1-1/2": lambda c: c["song"]["vocal_offbeat"],
    "song: drum onsets off 1/1-1/2": lambda c: c["song"]["drum_offbeat"],
    "song: vocal onsets per beat": lambda c: c["song"]["vocal_onsets_per_beat"],
    "P(head | 1/1-1/2 slot, nothing)": lambda c: c["pulse"]["p_head_strong_nothing"],
    "heads on 1/1-1/2": lambda c: c["pulse"]["head_share_strong"],
}


def _mean2(a, b):
    v = [x for x in (a, b) if x is not None]
    return float(np.mean(v)) if v else None


def _table(groups: dict[str, list[dict]], metrics=METRICS) -> list[str]:
    names = list(groups)
    lines = ["| metric | " + " | ".join(f"{g} (n={len({c['audio_sha256'] for c in groups[g]})})" for g in names) + " |",
             "|---|" + "---|" * len(names)]
    for mname, f in metrics.items():
        cells = []
        for g in names:
            vs = collections.defaultdict(list)
            for c in groups[g]:
                v = f(c["chart"])
                if v is not None and math.isfinite(v):
                    vs[c["audio_sha256"]].append(v)
            b = _boot(vs)
            cells.append("-" if b is None else f"{b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]")
        lines.append(f"| {mname} | " + " | ".join(cells) + " |")
    return lines


def _paired(rows: list[dict], system: str, set_name: str, metrics=METRICS) -> list[str]:
    """system minus the human chart of the same eval chart, song-bootstrap."""
    human = {r["chart_sha256"]: r for r in rows if r["source"] == "human"}
    sysr = [r for r in rows if r["source"] == system and r["set"] == set_name and r["chart_sha256"] in human]
    lines = [f"| metric | human | {system} | {system} - human |", "|---|---|---|---|"]
    for mname, f in metrics.items():
        h, s, d = (collections.defaultdict(list) for _ in range(3))
        for r in sysr:
            a, b = f(human[r["chart_sha256"]]["chart"]), f(r["chart"])
            if a is None or b is None:
                continue
            h[r["audio_sha256"]].append(a)
            s[r["audio_sha256"]].append(b)
            d[r["audio_sha256"]].append(b - a)
        bh, bs_, bd = _boot(h), _boot(s), _boot(d)
        if bd is None:
            continue
        lines.append(f"| {mname} | {bh[0]:.3f} | {bs_[0]:.3f} | {bd[0]:+.3f} [{bd[1]:+.3f}, {bd[2]:+.3f}] |")
    return lines, len({r["audio_sha256"] for r in sysr})


def _hypothesis(slots: dict, rows: list[dict], mask_rows: np.ndarray, reps: int = 100) -> tuple[list[str], dict]:
    """Do mappers follow vocals more where the drums help less?

    Within-chart: each window feature is z-scored inside its chart, so songs and mappers that simply follow
    vocals more cannot drive the result. Pooled logistic over slots of the selected charts:
        event ~ position + chart offset + V + D + B + O + V*z(f) + D*z(f)   for each window feature f
    with a song-bootstrap interval on the V*z(f) and D*z(f) terms.
    """
    keep = mask_rows[slots["row"]] & np.all(np.isfinite(slots["window"]), 1)
    row = slots["row"][keep]
    on = slots["onsets"][keep].astype(float)
    ev = slots["event"][keep].astype(float)
    cls = slots["cls"][keep]
    W = slots["window"][keep].astype(float)
    # within-chart z-scores
    Z = np.zeros_like(W)
    for j in range(W.shape[1]):
        s = np.bincount(row, W[:, j]); n = np.bincount(row); q = np.bincount(row, W[:, j] ** 2)
        mu = s / np.maximum(n, 1); sd = np.sqrt(np.maximum(q / np.maximum(n, 1) - mu ** 2, 1e-9))
        Z[:, j] = (W[:, j] - mu[row]) / sd[row]
    rate = np.bincount(row, ev) / np.maximum(np.bincount(row), 1)
    offset = np.log(np.clip(rate, 1e-3, 1 - 1e-3) / (1 - np.clip(rate, 1e-3, 1 - 1e-3)))[row]
    song = np.array([rows[i]["audio_sha256"] for i in range(len(rows))])[row]
    V, D = on[:, 3], on[:, 0]
    cols = [np.ones(len(ev))] + [(cls == c).astype(float) for c in range(1, len(T.CLASSES))]
    cols += [on[:, k] for k in range(4)]
    names = ["intercept"] + [f"pos {c}" for c in T.CLASSES[1:]] + list(T.STEMS)
    for j, f in enumerate(T.WINDOW_FEATURES):
        cols += [Z[:, j], V * Z[:, j], D * Z[:, j]]
        names += [f"z({f})", f"vocals x z({f})", f"drums x z({f})"]
    X = np.stack(cols, 1).astype(np.float32)

    def fit(weight, w=None, iters=25):
        """Weighted IRLS; a song bootstrap is a multinomial weight per song (warm-started from the full fit)."""
        w = np.zeros(X.shape[1]) if w is None else w.copy()
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(X @ w + offset, -30, 30)))
            r = weight * p * (1 - p)
            H = (X * r[:, None].astype(np.float32)).T @ X + np.eye(X.shape[1]) * 1e-3
            step = np.linalg.solve(H.astype(np.float64), X.T @ (weight * (p - ev)).astype(np.float32) + 1e-3 * w)
            w -= step
            if np.abs(step).max() < 1e-5:
                break
        return w
    w = fit(np.ones(len(ev)))
    songs, song_idx = np.unique(song, return_inverse=True)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(reps):
        counts = np.bincount(rng.integers(0, len(songs), len(songs)), minlength=len(songs)).astype(float)
        boots.append(fit(counts[song_idx], w, iters=4))
    boots = np.array(boots)
    lines = ["| term | coefficient | 95% CI |", "|---|---|---|"]
    out = {}
    for k, n in enumerate(names):
        if n.startswith(("vocals x", "drums x")) or n in T.STEMS:
            lo, hi = np.percentile(boots[:, k], [2.5, 97.5])
            lines.append(f"| {n} | {w[k]:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
            out[n] = (float(w[k]), float(lo), float(hi))
    # descriptive: P(event | vocals only) and P(event | drums only) by within-chart quintile of each feature
    desc = ["", "| feature quintile (within chart) | " + " | ".join(f"Q{i + 1}" for i in range(5)) + " |",
            "|---|" + "---|" * 5]
    vo, do = (V == 1) & (D == 0), (D == 1) & (V == 0)
    for j, f in enumerate(T.WINDOW_FEATURES):
        q = np.digitize(Z[:, j], np.percentile(Z[:, j], [20, 40, 60, 80]))
        pv = [ev[vo & (q == i)].mean() for i in range(5)]
        pd = [ev[do & (q == i)].mean() for i in range(5)]
        desc.append(f"| {f}: P(event given vocals only) | " + " | ".join(f"{x:.3f}" for x in pv) + " |")
        desc.append(f"| {f}: P(event given drums only) | " + " | ".join(f"{x:.3f}" for x in pd) + " |")
    return lines + desc, out


def report(root: Path) -> str:
    d = out_dir(root)
    rows = [json.loads(l) for l in open(d / "charts.jsonl")]
    rows = [r for r in rows if "error" not in r]
    cal = io.read_json(d / "calibration.json")
    md = ["# What do osu! charts follow? Vocals vs drums vs the rest", "",
          f"Detector lag calibrated on {cal['songs']} songs' human charts: " +
          ", ".join(f"{s} {v:+.1f} ms" for s, v in cal["lag_ms"].items()), ""]
    human = [r for r in rows if r["source"] == "human"]
    sample = [r for r in human if r["set"] == "sample"]
    groups = collections.defaultdict(list)
    for r in sample:
        groups[r["genre"]].append(r)
    order = [g for g in ("anime", "hip hop", "pop", "rock", "electronic", "video game", "metal", OTHER) if g in groups]
    md += ["## Human charts by genre (song-bootstrap 95% CI)", ""] + _table({g: groups[g] for g in order}) + [""]
    by_star = collections.defaultdict(list)
    for r in sample:
        by_star["<4★" if r["stars"] < 4 else ("4-5.5★" if r["stars"] < 5.5 else ">=5.5★")].append(r)
    md += ["## Human charts by difficulty", ""] + _table({k: by_star[k] for k in ("<4★", "4-5.5★", ">=5.5★") if k in by_star}) + [""]

    slots = dict(np.load(d / "slots.npz"))
    rows_all = [json.loads(l) for l in open(d / "charts.jsonl")]
    is_sample_human = np.array([r.get("source") == "human" and r.get("set") == "sample" and "error" not in r
                                for r in rows_all])
    lines, _ = _hypothesis(slots, rows_all, is_sample_human)
    md += ["## Hypothesis: vocals are followed more where the beat helps less (human sample, within-chart)", "",
           "Positive `vocals x z(f)` = vocal onsets are clicked more in windows where f is higher than usual for "
           "that chart. Window features: drum and vocal share of the mix (RMS), drum bar-to-bar repetition "
           "(cosine of the 1/8+1/6 onset pattern one bar apart), drum simplicity (share of drum onset strength on "
           "1/1 and 1/2), drum onsets per beat.", ""] + lines + [""]
    for g in ("anime", "hip hop"):
        m = is_sample_human & np.array([r.get("genre") == g for r in rows_all])
        if m.sum() > 20:
            lines, _ = _hypothesis(slots, rows_all, m, reps=50)
            md += [f"### {g} only", ""] + lines + [""]

    systems = sorted({(r["set"], r["source"]) for r in rows if r["source"] != "human"})
    for set_name, system in systems:
        lines, n = _paired(rows, system, set_name)
        md += [f"## {system} vs the human chart, {set_name} ({n} songs)", ""] + lines + [""]
        if set_name.startswith("val"):
            for g in ("anime", "hip hop", "pop", "rock", "electronic"):
                sub = [r for r in rows if r["genre"] == g]
                lines, n = _paired(sub, system, set_name)
                if n >= 5:
                    md += [f"### {g} ({n} songs)", ""] + lines + [""]
    text = "\n".join(md)
    (d / "report.md").write_text(text)
    return text


# ------------------------------------------------------------------ CLI

def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.v3.eval.tracking_dataset")
    p.add_argument("cmd", choices=["make-sets", "select", "features", "analyse", "report"])
    p.add_argument("--root")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--per-genre", type=int, default=150)
    p.add_argument("--eval-sets", default="val300")
    p.add_argument("--shard", type=int)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--systems", nargs="*", default=[], help="SET:SYSTEM pairs, e.g. val300:v3-full")
    a = p.parse_args(argv)
    root = _root(a.root)
    if a.cmd == "make-sets":
        print(json.dumps(make_sets(root, a.n)))
    elif a.cmd == "select":
        print(json.dumps(select(root, a.per_genre, tuple(s for s in a.eval_sets.split(",") if s))))
    elif a.cmd == "features":
        features(root, array_task(a.shard if a.shard is not None else 0), a.shards)
    elif a.cmd == "analyse":
        print(json.dumps(analyse(root, [tuple(s.split(":", 1)) for s in a.systems], cpu_count())))
    else:
        print(report(root))


if __name__ == "__main__":
    main()
