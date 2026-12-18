"""Vocals-vs-beat measurements on synthetic stems: snapping, detector lag, audio-time shifts, follow rates."""
import unittest

import numpy as np

from src.v3.eval import tracking as T

BEAT = 500.0                      # 120 BPM
OFFSET = 1000.0
N_BEATS = 64


def _chart(times, sliders=()):
    lines = ["osu file format v14", "", "[General]", "Mode: 0", "", "[Difficulty]", "SliderMultiplier:1.4",
             "SliderTickRate:1", "", "[TimingPoints]", f"{OFFSET},{BEAT},4,2,0,60,1,0", "", "[HitObjects]"]
    objs = [(t, f"256,192,{int(t)},1,0") for t in times]
    for t, beats in sliders:       # SV 1, 1.4 * 100 px per beat
        objs.append((t, f"100,100,{int(t)},2,0,L|{100 + int(140 * beats)}:100,1,{140 * beats}"))
    lines += [o for _, o in sorted(objs)]
    return "\n".join(lines) + "\n"


def _feats(drums, vocals, lag=0.0, n_ms=OFFSET + BEAT * (N_BEATS + 4)):
    nf = int(n_ms / T.FRAME_MS) + 1
    env = {s: np.zeros(nf, np.float32) for s in T.STEMS}
    for s, on in (("drums", drums), ("vocals", vocals)):
        idx = np.round((np.asarray(on) + lag) / T.FRAME_MS).astype(int)
        env[s][idx] = 1.0
    ones = np.ones(nf, np.float32)
    on = {"drums": np.asarray(drums, float), "vocals": np.asarray(vocals, float), "bass": np.zeros(0), "other": np.zeros(0)}
    return T.StemFeatures(env, on, {s: ones for s in T.STEMS}, {**{s: ones for s in T.STEMS}, "mix": ones},
                          {s: lag for s in T.STEMS})


class TrackingTest(unittest.TestCase):
    def setUp(self):
        self.beats = OFFSET + BEAT * np.arange(N_BEATS)
        self.drums = self.beats                              # a kick on every beat
        self.vocals = self.beats[::2] + BEAT / 4             # a syllable on the 1/4 after every other beat

    def test_drum_follower(self):
        r = T.analyse(_chart(self.beats), _feats(self.drums, self.vocals))["chart"]
        self.assertEqual(r["follow"]["drums"], 1.0)
        self.assertEqual(r["p_event"]["drums_only"], 1.0)
        self.assertEqual(r["p_event"]["vocals_only"], 0.0)
        self.assertEqual(r["song"]["vocal_on_drum"], 0.0)
        self.assertEqual(r["song"]["vocal_offbeat"], 1.0)
        self.assertGreater(r["logit"]["drums"], r["logit"]["vocals"])

    def test_vocal_follower_and_holds(self):
        r = T.analyse(_chart(self.vocals), _feats(self.drums, self.vocals))["chart"]
        self.assertEqual(r["follow"]["vocals"], 1.0)
        self.assertEqual(r["p_event"]["drums_only"], 0.0)
        self.assertEqual(r["follow_by_position"]["vocals"]["1/4"], 1.0)
        # a one-beat slider: its tail counts as an event, the slots inside it are not available
        tab = T.analyse(_chart([], sliders=[(t, 1) for t in self.beats[::4]]), _feats(self.drums, self.vocals))["_table"]
        inside = (tab.t_ms > self.beats[0] + 10) & (tab.t_ms < self.beats[1] - 10)
        self.assertFalse(inside.any())
        self.assertTrue(tab.event[np.isclose(tab.t_ms, self.beats[1])].all())

    def test_lag_and_shift(self):
        # onsets seen 30 ms late by the detector: with the lag declared, they still land on the beat
        f = _feats(self.drums + 30.0, self.vocals + 30.0)
        f = T.StemFeatures(f.env, {s: v - 30.0 for s, v in f.onsets_ms.items()}, f.ratio, f.rms, {s: 30.0 for s in T.STEMS})
        self.assertEqual(T.analyse(_chart(self.beats), f)["chart"]["follow"]["drums"], 1.0)
        # a chart 20 ms early in its own time base, moved into audio time by shift_ms
        early = _chart(self.beats - 20.0).replace(f"{OFFSET},", f"{OFFSET - 20.0},")
        self.assertEqual(T.analyse(early, _feats(self.drums, self.vocals), shift_ms=20.0)["chart"]["follow"]["drums"], 1.0)
        # calibration recovers a detector lag from human events
        raw = _feats(self.drums + 25.0, self.vocals + 25.0)
        lag = T.calibrate(raw, [_chart(self.beats)])
        self.assertAlmostEqual(lag["drums"], 25.0, delta=1.0)

    def test_windows_and_slot_arrays(self):
        r = T.analyse(_chart(self.beats), _feats(self.drums, self.vocals))
        self.assertEqual(len(r["windows"]), N_BEATS // T.WINDOW_BEATS)
        self.assertAlmostEqual(r["windows"][0]["drum_bar_repeat"], 1.0, places=5)
        sa = T.slot_arrays(r["_table"], r["windows"])
        self.assertEqual(sa["onsets"].shape, (len(r["_table"].t_ms), 4))
        self.assertTrue((sa["window_id"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
