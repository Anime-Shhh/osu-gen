"""What a chart's clicks follow: the vocals, the drums, the bass or the rest of the music.

    python -m src.v3.eval.tracking chart --audio song.mp3 --osu a.osu [--osu b.osu ...] --cache DIR [--plot out.png]

The song is split into drums / bass / other / vocals with Demucs (htdemucs; cached per audio file). Each stem's
onsets are snapped to the chart's own beat grid (1/8 and 1/6 positions), and so are the chart's events: object
heads, slider repeats and tails (the moments a player acts on). Slots inside a hold cannot hold an event and are
left out, as are breaks (more than four beats without an event).

Per chart:
  * P(event | onset in a stem): how much of each stem the chart follows;
  * P(event | vocals but no drums) vs P(event | drums but no vocals): the clean vocals-vs-beat contrast;
  * the share of events explained by drums only / vocals only / both / bass-or-other only / nothing;
  * a logistic fit of event ~ stem onset strengths + metrical position, so on-beat bias is controlled for.
Per 16-beat window (the hypothesis that mappers follow vocals where the beat helps less): how prominent, how
repetitive and how simple the drums are, and the vocal / drum follow rates there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.v3.data import osu as OSU
from src.v3.data.grid import build_grid

STEMS = ("drums", "bass", "other", "vocals")
SR = 22050
HOP = 110                                             # 5 ms frames
FRAME_MS = 1000.0 * HOP / SR
GRID_TICKS = np.array([0, 6, 8, 12, 16, 18, 24, 30, 32, 36, 40, 42])     # of 48 per beat: 1/8 and 1/6
CLASSES = ("1/1", "1/2", "1/4", "1/3", "1/6", "1/8")
_CLASS_OF = {0: 0, 24: 1, 12: 2, 36: 2, 16: 3, 32: 3, 8: 4, 40: 4, 6: 5, 18: 5, 30: 5, 42: 5}
SNAP_MS = 25.0                                        # an onset this close to a slot belongs to it
GATE = 0.1                                            # a stem onset counts when the stem is within 20 dB of the mix
BREAK_BEATS = 4
WINDOW_BEATS = 16


# ---------------------------------------------------------------- separation

def _decode_stereo(src: Path | bytes, sr: int = 44100) -> np.ndarray:
    """Stereo float32 [2, n] via ffmpeg; bytes go through a pipe (same time base as the training features)."""
    import os
    ff = os.environ.get("OSU_FFMPEG", "ffmpeg")
    data = src if isinstance(src, (bytes, bytearray)) else None
    cmd = [ff, "-nostdin", "-v", "error", "-i", "pipe:0" if data is not None else str(src),
           "-map", "0:a:0", "-ac", "2", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    out = subprocess.run(cmd, input=data, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).reshape(-1, 2).T.copy()


_MODEL = {}


def _stub_torchaudio() -> None:
    """openunmix (imported by demucs) imports torchaudio, which separation never uses; the env has none."""
    try:
        import torchaudio  # noqa: F401
    except ImportError:
        import sys
        import types
        sys.modules["torchaudio"] = types.ModuleType("torchaudio")


def _demucs(device: str):
    if device not in _MODEL:
        _stub_torchaudio()
        from demucs.pretrained import get_model
        m = get_model("htdemucs")
        m.eval().to(device)
        _MODEL[device] = m
    return _MODEL[device]


def separate(path: Path, cache: Path, device: str | None = None) -> dict[str, np.ndarray]:
    """{'mix', 'drums', 'bass', 'other', 'vocals'}: mono float32 at SR. Cached by the audio's content hash."""
    path = Path(path)
    key = hashlib.sha1(path.read_bytes()).hexdigest()[:20]
    out = Path(cache) / f"{key}.npz"
    if out.exists():
        z = np.load(out)
        return {k: z[k].astype(np.float32) for k in z.files}
    stems = split_stems(path, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: v.astype(np.float16) for k, v in stems.items()})
    return stems


def split_stems(src: Path | bytes, device: str | None = None) -> dict[str, np.ndarray]:
    import librosa
    import torch
    _stub_torchaudio()
    from demucs.apply import apply_model
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    wav = _decode_stereo(src)
    ref = wav.mean(0)
    mu, sd = float(ref.mean()), float(ref.std()) + 1e-8
    model = _demucs(device)
    x = torch.from_numpy((wav - mu) / sd)[None].to(device)
    with torch.no_grad():
        y = apply_model(model, x, device=device, split=True, overlap=0.25, shifts=0, progress=False)[0]
    y = (y * sd + mu).mean(1).float().cpu().numpy()                      # [stems, n] mono
    stems = {name: librosa.resample(y[i], orig_sr=44100, target_sr=SR, res_type="soxr_hq")
             for i, name in enumerate(model.sources)}
    stems["mix"] = librosa.resample(wav.mean(0), orig_sr=44100, target_sr=SR, res_type="soxr_hq")
    return stems


# ---------------------------------------------------------------- audio features

@dataclass
class StemFeatures:
    env: dict[str, np.ndarray]          # onset strength per frame, scaled so the stem's 99th percentile is 1
    onsets_ms: dict[str, np.ndarray]    # gated onset times
    ratio: dict[str, np.ndarray]        # stem RMS / mix RMS per frame
    rms: dict[str, np.ndarray]          # RMS per frame (mix included)
    lag_ms: dict[str, float]            # detector lag: a stem's onset at chart time t is seen at t + lag
    shift_ms: float = 0.0               # chart time + shift = audio time (already folded into lag_ms)


# Detector lag against human charts on decoded audio, per stem (calibrate(); 5 ranked charts, to be replaced by
# the dataset-wide estimate).
DEFAULT_LAG_MS = {"drums": 33.0, "bass": 18.0, "other": 18.0, "vocals": 18.0}


def stem_features(stems: dict[str, np.ndarray], lag_ms: dict[str, float] | float = DEFAULT_LAG_MS) -> StemFeatures:
    import librosa
    lag = {s: float(lag_ms[s] if isinstance(lag_ms, dict) else lag_ms) for s in STEMS}
    rms = {k: librosa.feature.rms(y=v, frame_length=1024, hop_length=HOP)[0] for k, v in stems.items()}
    n = min(len(r) for r in rms.values())
    rms = {k: r[:n] for k, r in rms.items()}
    floor = 1e-3 * float(np.percentile(rms["mix"], 99)) + 1e-9
    env, onsets, ratio = {}, {}, {}
    for s in STEMS:
        e = librosa.onset.onset_strength(y=stems[s], sr=SR, hop_length=HOP, n_fft=512, n_mels=64, lag=1)[:n]
        e = e / (np.percentile(e, 99) + 1e-9)
        env[s] = e
        ratio[s] = rms[s] / np.maximum(rms["mix"], floor)
        peaks = librosa.onset.onset_detect(onset_envelope=e, sr=SR, hop_length=HOP, units="frames", backtrack=False,
                                           pre_max=6, post_max=6, pre_avg=40, post_avg=10, delta=0.08, wait=7,
                                           normalize=False)
        peaks = peaks[peaks < n]
        loud = (ratio[s][peaks] >= GATE) & (rms[s][peaks] >= floor)
        onsets[s] = peaks[loud] * FRAME_MS - lag[s]
    return StemFeatures(env, onsets, ratio, rms, lag)


def save_features(path: Path, feats: StemFeatures) -> None:
    """Envelopes, RMS and onsets with the detector lag removed again (so a later lag can be applied)."""
    arrays = {}
    for s in STEMS:
        arrays[f"env_{s}"] = feats.env[s].astype(np.float16)
        arrays[f"on_{s}"] = (feats.onsets_ms[s] + feats.lag_ms[s]).astype(np.float32)
    for k, v in feats.rms.items():
        arrays[f"rms_{k}"] = v.astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_features(path: Path, lag_ms: dict[str, float] | float = DEFAULT_LAG_MS) -> StemFeatures:
    z = np.load(path)
    lag = {s: float(lag_ms[s] if isinstance(lag_ms, dict) else lag_ms) for s in STEMS}
    rms = {k[4:]: z[k] for k in z.files if k.startswith("rms_")}
    floor = 1e-3 * float(np.percentile(rms["mix"], 99)) + 1e-9
    ratio = {s: rms[s] / np.maximum(rms["mix"], floor) for s in STEMS}
    return StemFeatures({s: z[f"env_{s}"].astype(np.float32) for s in STEMS},
                        {s: z[f"on_{s}"].astype(np.float64) - lag[s] for s in STEMS}, ratio, rms, lag)


def residuals(feats: StemFeatures, chart_texts: list, max_ms: float = 60.0) -> dict[str, np.ndarray]:
    """Signed distance from each stem onset to the nearest chart event (within max_ms), in ms.
    Items are chart texts or (text, shift_ms into audio time)."""
    res = {s: [] for s in STEMS}
    for item in chart_texts:
        text, shift = item if isinstance(item, tuple) else (item, 0.0)
        heads, others, _ = _events(OSU.parse_chart(text))
        ev = np.sort(np.concatenate([heads, others])) + shift
        for s in STEMS:
            on = feats.onsets_ms[s]
            i = np.clip(np.searchsorted(ev, on), 1, len(ev) - 1)
            d = np.where(np.abs(on - ev[i - 1]) <= np.abs(ev[i] - on), on - ev[i - 1], on - ev[i])
            res[s].append(d[np.abs(d) <= max_ms])
    return {s: np.concatenate(v) if v else np.zeros(0) for s, v in res.items()}


def calibrate(feats: StemFeatures, chart_texts: list, max_ms: float = 60.0) -> dict[str, float]:
    """Per-stem lag from human charts: the median residual, added to the lag already applied."""
    res = residuals(feats, chart_texts, max_ms)
    return {s: feats.lag_ms[s] + (float(np.median(res[s])) if len(res[s]) else 0.0) for s in STEMS}


# ---------------------------------------------------------------- chart side

@dataclass
class SlotTable:
    t_ms: np.ndarray        # [N] slot times
    beat: np.ndarray        # [N] beat index
    cls: np.ndarray         # [N] metrical class index into CLASSES
    col: np.ndarray         # [N] index into GRID_TICKS
    event: np.ndarray       # [N] bool: head, repeat or tail here
    head: np.ndarray        # [N] bool: an object starts here
    onset: dict             # stem -> [N] bool
    strength: dict          # stem -> [N] float (max scaled onset strength within +-15 ms)
    beat_ms: np.ndarray     # [B]
    meter: np.ndarray       # [B]


def _events(chart: OSU.Chart):
    heads, others, holds = [], [], []
    for o in chart.objects:
        heads.append(o.time_ms)
        if o.kind == OSU.SLIDER and math.isfinite(o.end_ms):
            span = (o.end_ms - o.time_ms) / max(1, o.spans)
            others += [o.time_ms + i * span for i in range(1, o.spans + 1)]
            holds.append((o.time_ms, o.end_ms))
        elif o.kind == OSU.SPINNER and math.isfinite(o.end_ms):
            holds.append((o.time_ms, o.end_ms))
    return np.array(heads), np.array(others), holds


def _snap(times: np.ndarray, slot_t: np.ndarray, tol: float) -> np.ndarray:
    """Index of the nearest slot for each time, -1 when none is within tol."""
    if len(times) == 0:
        return np.zeros(0, int)
    i = np.clip(np.searchsorted(slot_t, times), 1, len(slot_t) - 1)
    left = np.abs(times - slot_t[i - 1]) <= np.abs(slot_t[i] - times)
    j = np.where(left, i - 1, i)
    return np.where(np.abs(slot_t[j] - times) <= tol, j, -1)


def slot_table(chart: OSU.Chart, feats: StemFeatures) -> SlotTable:
    heads, others, holds = _events(chart)
    first, last = float(heads.min()), float(max(heads.max(), others.max() if len(others) else 0))
    grid = build_grid(chart.red_lines, first - 1.0, last + 1.0)
    t, beat, col = [], [], []
    for j in range(len(grid)):
        cols = np.flatnonzero((GRID_TICKS == 0) | (GRID_TICKS < grid.frac[j] * 48 - 1e-6))
        t.append(grid.start_ms[j] + GRID_TICKS[cols] / 48.0 * grid.beat_ms[j])
        beat.append(np.full(len(cols), j))
        col.append(cols)
    t, beat, col = np.concatenate(t), np.concatenate(beat), np.concatenate(col)
    cls = np.array([_CLASS_OF[int(k)] for k in GRID_TICKS[col]], np.int8)
    n = len(t)
    head = np.zeros(n, bool)
    event = np.zeros(n, bool)
    hi = _snap(heads, t, 30.0)
    head[hi[hi >= 0]] = True
    oi = _snap(others, t, 30.0)
    event[hi[hi >= 0]] = True
    event[oi[oi >= 0]] = True

    keep = np.ones(n, bool)
    for a, b in holds:                                   # inside a hold: nothing can be clicked
        keep &= ~((t > a + 10) & (t < b - 10) & ~event)
    ev_t = t[event]
    gap_beats = np.diff(ev_t) / grid.beat_ms[beat[event][:-1]]
    for k in np.flatnonzero(gap_beats > BREAK_BEATS):     # breaks
        keep &= ~((t > ev_t[k] + 1) & (t < ev_t[k + 1] - 1))
    keep &= (t >= first - 1) & (t <= last + 1)

    nf = len(feats.env["vocals"])
    win = 3                                              # +-15 ms
    onset, strength = {}, {}
    for s in STEMS:
        frames = np.clip(np.round((t + feats.lag_ms[s]) / FRAME_MS).astype(int), 0, nf - 1)
        o = np.zeros(n, bool)
        si = _snap(feats.onsets_ms[s], t, SNAP_MS)
        o[si[si >= 0]] = True
        onset[s] = o[keep]
        e = feats.env[s]
        strength[s] = np.max([e[np.clip(frames + d, 0, nf - 1)] for d in range(-win, win + 1)], axis=0)[keep]
    return SlotTable(t[keep], beat[keep], cls[keep], col[keep], event[keep], head[keep], onset, strength,
                     grid.beat_ms, grid.meter)


# ---------------------------------------------------------------- statistics

def _rate(x: np.ndarray, mask: np.ndarray):
    k = int(mask.sum())
    return (float(x[mask].mean()) if k else None), k


def _logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 30) -> np.ndarray:
    w = np.zeros(X.shape[1])
    reg = np.full(X.shape[1], l2)
    reg[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + reg * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def design(tab: SlotTable) -> tuple[np.ndarray, list[str]]:
    """Intercept, metrical class dummies (1/1 is the base), z-scored stem strengths."""
    cols, names = [np.ones(len(tab.t_ms))], ["intercept"]
    for c in range(1, len(CLASSES)):
        cols.append((tab.cls == c).astype(float))
        names.append(f"pos {CLASSES[c]}")
    for s in STEMS:
        x = tab.strength[s]
        cols.append((x - x.mean()) / (x.std() + 1e-9))
        names.append(s)
    return np.stack(cols, 1), names


def chart_stats(tab: SlotTable) -> dict:
    ev = tab.event.astype(float)
    V, D = tab.onset["vocals"], tab.onset["drums"]
    BO = tab.onset["bass"] | tab.onset["other"]
    out = {"slots": len(ev), "events": int(ev.sum()), "event_rate": float(ev.mean())}
    out["follow"] = {s: _rate(ev, tab.onset[s])[0] for s in STEMS}           # P(event | onset in stem)
    cats = {"vocals_only": V & ~D, "drums_only": D & ~V, "both": V & D, "bass_other_only": BO & ~V & ~D,
            "nothing": ~V & ~D & ~BO}
    out["p_event"] = {k: _rate(ev, m)[0] for k, m in cats.items()}
    out["n_slots"] = {k: int(m.sum()) for k, m in cats.items()}
    e = tab.event
    out["events_explained"] = {k: float((m & e).sum() / max(1, e.sum())) for k, m in cats.items()}
    # same contrast inside each metrical class, so on-beat bias cannot fake it
    out["by_position"] = {CLASSES[c]: {"vocals_only": _rate(ev, cats["vocals_only"] & (tab.cls == c))[0],
                                       "drums_only": _rate(ev, cats["drums_only"] & (tab.cls == c))[0]}
                          for c in range(len(CLASSES))}
    out["follow_by_position"] = {s: {CLASSES[c]: _rate(ev, tab.onset[s] & (tab.cls == c))[0]
                                     for c in range(len(CLASSES))} for s in ("vocals", "drums")}
    nbeats = max(1, len(np.unique(tab.beat)))
    out["song"] = {"vocal_on_drum": _rate(D.astype(float), V)[0],          # vocal onsets that coincide with a drum hit
                   "vocal_offbeat": _rate((tab.cls >= 2).astype(float), V)[0],   # vocal onsets off 1/1 and 1/2
                   "drum_offbeat": _rate((tab.cls >= 2).astype(float), D)[0],
                   "vocal_onsets_per_beat": float(V.sum() / nbeats), "drum_onsets_per_beat": float(D.sum() / nbeats)}
    strong = tab.cls <= 1                               # 1/1 and 1/2
    out["pulse"] = {"p_head_strong_nothing": _rate(tab.head.astype(float), strong & cats["nothing"])[0],
                    "p_head_strong": _rate(tab.head.astype(float), strong)[0],
                    "head_share_strong": float((tab.head & strong).sum() / max(1, tab.head.sum()))}
    X, names = design(tab)
    w = _logistic(X, ev)
    out["logit"] = dict(zip(names, map(float, w)))
    return out


WINDOW_FEATURES = ("drums_share", "vocals_share", "drum_bar_repeat", "drum_simple", "drum_onsets_per_beat")


def slot_arrays(tab: SlotTable, windows: list[dict]) -> dict[str, np.ndarray]:
    """Compact per-slot rows for pooled regressions: position, event, onsets, strengths, window features."""
    out = {"cls": tab.cls.astype(np.int8), "event": tab.event, "head": tab.head,
           "onsets": np.stack([tab.onset[s] for s in STEMS], 1),
           "strength": np.stack([tab.strength[s] for s in STEMS], 1).astype(np.float16)}
    wf = np.full((len(tab.t_ms), len(WINDOW_FEATURES)), np.nan, np.float32)
    wid = np.full(len(tab.t_ms), -1, np.int32)
    for i, w in enumerate(windows):
        m = (tab.beat >= w["beat0"]) & (tab.beat < w["beat0"] + WINDOW_BEATS)
        wf[m] = [np.nan if w.get(k) is None else w[k] for k in WINDOW_FEATURES]
        wid[m] = i
    out["window"] = wf
    out["window_id"] = wid
    return out


def window_stats(tab: SlotTable, feats_beat: dict | None = None) -> list[dict]:
    """Per 16-beat window: drum prominence / repetitiveness / simplicity and the follow rates."""
    ev = tab.event
    V, D = tab.onset["vocals"], tab.onset["drums"]
    rows = []
    beats = np.unique(tab.beat)
    nb = int(tab.beat.max()) + 1
    pat = np.zeros((nb, len(GRID_TICKS)))                # per-beat drum onset-strength pattern
    np.maximum.at(pat, (tab.beat, tab.col), tab.strength["drums"])
    for w0 in range(int(beats.min()), nb, WINDOW_BEATS):
        m = (tab.beat >= w0) & (tab.beat < w0 + WINDOW_BEATS)
        if m.sum() < WINDOW_BEATS * 6:
            continue
        bs = np.arange(w0, min(w0 + WINDOW_BEATS, nb))
        meter = int(tab.meter[w0]) if w0 < len(tab.meter) else 4
        P = pat[bs]
        nz = np.linalg.norm(P, axis=1) + 1e-9

        def cos(lag):
            if len(bs) <= lag:
                return None
            a, b = P[:-lag], P[lag:]
            return float(np.mean((a * b).sum(1) / (nz[:-lag] * nz[lag:])))
        simple = float(P[:, [0, 6]].sum() / (P.sum() + 1e-9))       # drum strength on 1/1 and 1/2
        row = {"beat0": w0, "slots": int(m.sum()), "event_rate": float(ev[m].mean()),
               "drum_onsets_per_beat": float(D[m].sum() / len(bs)),
               "vocal_onsets_per_beat": float(V[m].sum() / len(bs)),
               "drum_bar_repeat": cos(meter), "drum_beat_repeat": cos(1), "drum_simple": simple,
               "p_vocals_only": _rate(ev, m & V & ~D)[0], "n_vocals_only": int((m & V & ~D).sum()),
               "p_drums_only": _rate(ev, m & D & ~V)[0], "n_drums_only": int((m & D & ~V).sum()),
               "follow_vocals": _rate(ev, m & V)[0], "follow_drums": _rate(ev, m & D)[0]}
        if feats_beat is not None:
            row.update({k: float(np.mean(v[bs])) for k, v in feats_beat.items()})
        rows.append(row)
    return rows


def beat_loudness(tab: SlotTable, feats: StemFeatures) -> dict[str, np.ndarray]:
    """Per-beat stem share of the mix (RMS ratio), for window features."""
    nb = int(tab.beat.max()) + 1
    out = {f"{s}_share": np.zeros(nb) for s in STEMS}
    nf = len(feats.rms["mix"])
    for b in range(nb):
        m = tab.beat == b
        if not m.any():
            continue
        a = int((tab.t_ms[m].min() + feats.shift_ms) / FRAME_MS)
        z = int((tab.t_ms[m].max() + feats.shift_ms) / FRAME_MS) + 1
        a, z = max(0, a), min(nf, max(a + 1, z))
        mix = float(np.sqrt(np.mean(feats.rms["mix"][a:z] ** 2))) + 1e-9
        for s in STEMS:
            out[f"{s}_share"][b] = float(np.sqrt(np.mean(feats.rms[s][a:z] ** 2))) / mix
    return out


def shifted(feats: StemFeatures, shift_ms: float) -> StemFeatures:
    """The features seen from a chart whose times need +shift_ms to land in audio time."""
    if not shift_ms:
        return feats
    return StemFeatures(feats.env, {s: v - shift_ms for s, v in feats.onsets_ms.items()}, feats.ratio, feats.rms,
                        {s: v + shift_ms for s, v in feats.lag_ms.items()}, feats.shift_ms + shift_ms)


def analyse(chart_text: str, feats: StemFeatures, windows: bool = True, shift_ms: float = 0.0) -> dict:
    chart = OSU.parse_chart(chart_text)
    feats = shifted(feats, shift_ms)
    tab = slot_table(chart, feats)
    out = {"chart": chart_stats(tab)}
    if windows:
        out["windows"] = window_stats(tab, beat_loudness(tab, feats))
    out["_table"] = tab
    return out


# ---------------------------------------------------------------- picture

def plot(path: Path, stems: dict, feats: StemFeatures, charts: list[tuple[str, SlotTable]], t0: float, t1: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(STEMS) + 1, 1, figsize=(14, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1] * len(STEMS) + [0.25 * len(charts) + 0.5]})
    for ax, s in zip(axes, STEMS):
        ft = np.arange(len(feats.env[s])) * FRAME_MS / 1000 - feats.lag_ms[s] / 1000     # chart time
        m = (ft >= t0) & (ft <= t1)
        ax.plot(ft[m], feats.env[s][m], lw=0.7, color="0.3")
        on = feats.onsets_ms[s] / 1000
        on = on[(on >= t0) & (on <= t1)]
        ax.vlines(on, 0, 1.2, color="tab:red", lw=0.8, alpha=0.6)
        ax.set_ylabel(s, rotation=0, ha="right")
        ax.set_ylim(0, 1.3)
        ax.set_yticks([])
    tab0 = charts[0][1]
    ax = axes[-1]
    for k, (name, tab) in enumerate(charts):
        tt = tab.t_ms[tab.event] / 1000
        hh = tab.head[tab.event]
        tt, hh = tt[(tt >= t0) & (tt <= t1)], hh[(tt >= t0) & (tt <= t1)]
        ax.scatter(tt[hh], np.full(hh.sum(), k), s=14, color="tab:blue")
        ax.scatter(tt[~hh], np.full((~hh).sum(), k), s=14, facecolors="none", edgecolors="tab:blue")
    ax.set_yticks(range(len(charts)), [c[0] for c in charts])
    ax.set_ylim(-0.6, len(charts) - 0.4)
    beats = tab0.t_ms[(tab0.cls == 0)] / 1000
    for a in axes:
        for b in beats[(beats >= t0) & (beats <= t1)]:
            a.axvline(b, color="0.85", lw=0.5, zorder=0)
    axes[-1].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- CLI

def _fmt(x):
    return "  -  " if x is None else f"{x:5.2f}"


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.v3.eval.tracking")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chart")
    c.add_argument("--audio", type=Path, required=True)
    c.add_argument("--osu", type=Path, action="append", required=True)
    c.add_argument("--cache", type=Path, required=True)
    c.add_argument("--device", default=None)
    c.add_argument("--json", type=Path)
    c.add_argument("--plot", type=Path)
    c.add_argument("--plot-range", type=float, nargs=2, default=(60.0, 70.0))
    a = p.parse_args(argv)
    stems = separate(a.audio, a.cache, a.device)
    feats = stem_features(stems)
    results, tables = {}, []
    for path in a.osu:
        r = analyse(path.read_text(encoding="utf-8", errors="replace"), feats)
        tables.append((path.stem, r.pop("_table")))
        results[str(path)] = r
        s = r["chart"]
        print(f"\n{path.name}: {s['events']} events / {s['slots']} slots")
        print("  P(event | onset in stem): " + "  ".join(f"{k} {_fmt(v)}" for k, v in s["follow"].items()))
        print("  P(event | ...):          " + "  ".join(f"{k} {_fmt(v)}" for k, v in s["p_event"].items()))
        print("  events explained by:     " + "  ".join(f"{k} {_fmt(v)}" for k, v in s["events_explained"].items()))
        print("  logit:                   " + "  ".join(f"{k} {v:+.2f}" for k, v in s["logit"].items() if k in STEMS))
    if a.json:
        a.json.write_text(json.dumps(results, indent=1))
    if a.plot:
        plot(a.plot, stems, feats, tables, *a.plot_range)


if __name__ == "__main__":
    main()
