# osu-gen

An osu! beatmap generator: audio → playable osu!standard beatmap. v3 is a three-stage cascade, trained from scratch on about 130k ranked
charts:

- **T** predicts a beat grid from the audio.
- **R** generates the rhythm on that grid with masked discrete diffusion.
- **G** generates positions and slider shapes with rectified flow.

On 300 held-out charts, v3's rhythm style (snap divisors, rhythm patterns, density) is at human level, its
fast-pattern recall matches how well two human mappers agree with each other, and it hits a requested star rating
to within 0.06★ on average (two human charts for the same song differ by 0.28★).

> Output is a **draft for human review**. osu!'s Ranking Criteria prohibit generated hit objects and timing in Ranked maps.

## Make a beatmap

Two ways to run it, both free:

- **In your browser, nothing to install:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Anime-Shhh/osu-gen/blob/main/notebooks/osu-gen-colab.ipynb)
  It runs on Google's free GPU, so it works on any computer (Mac, AMD, laptops). Click **Runtime → Run all**,
  upload a song, and the `.osz` downloads. You need a Google account. Setup takes under a minute per session, and
  on the free T4 GPU a difficulty takes about 50 seconds (four difficulties of a full song: about 3 minutes).
- **The Windows app:** faster after the first install, private (songs never leave your PC), one-click import into
  osu!, and it updates itself. Instructions below.

### Windows app (beta)

You need Windows 10 or 11 (64-bit). With an NVIDIA graphics card (GTX 16-series, RTX 20-series or newer, 4 GB or
more) a difficulty takes about a minute; without one, or with an older card, the app runs on the CPU, several
times slower.

1. Download `osu-gen-<version>.zip` from the [latest release](https://github.com/Anime-Shhh/osu-gen/releases/latest)
   and extract it to a folder (for example `C:\osu-gen`). Keep the folder where it is after installing; the app
   lives there.
2. Double-click **`start.bat`**. The first run installs Python, PyTorch and the app into that folder and downloads
   the model: about 3.5 GB to download (roughly 10 minutes) and 10 GB of disk with an NVIDIA GPU (about 1 GB and
   2 GB without one). If Windows shows "Windows protected your PC", click **More info → Run anyway**. It also adds
   an **osu-gen** shortcut to your desktop and Start menu; use that from now on.
3. A page opens in your browser. Drop in a song (mp3, ogg, wav, flac, m4a), check the title and artist, pick the
   difficulties and click **Generate**.
4. Click **Open in osu!**, or double-click the `.osz` in the `output` folder, to import the map.

Later runs start in seconds. Everything runs on your computer; songs are never uploaded. To uninstall, delete the
folder and the two osu-gen shortcuts.

- **Updates:** when a new release is out, the app shows a banner. Click **Update**: it downloads the new version
  (about 1 MB of code), restarts, and keeps your maps, settings, Python and model. If a release brings new model
  weights, they download once (about 470 MB). If an update ever misbehaves, you can go back to the previous
  version: run `.venv\Scripts\python -m src.v3.app.update apply --rollback` in the folder. The check
  is one anonymous request to GitHub at startup; set `OSU_GEN_NO_UPDATE_CHECK=1` to turn it off.
- **Options:** besides the presets you can add your own difficulties (any name, 1.0 to 8.0★), set the mapper name,
  add a background image, and preview each difficulty in the browser before importing it.
- **Style (Map details → Style):** which era the map should feel like (2007–2011 up to today: older eras have fewer
  sliders and tighter spacing), fewer or more sliders (about 27% / 37% / 55%), and AR, OD, HP, circle size and slider
  velocity. Everything defaults to automatic; the models were trained with these values, so they shape the map
  itself, not only the file's settings (a bigger circle size gives tighter spacing, faster sliders longer jumps).
- **Command line:** `start.bat generate "song.mp3" --difficulties Hard Insane Expert`. Presets are Easy, Normal,
  Hard, Insane, Expert and Expert+; add `--stars 5.2` for any other rating, `--creator NAME` and
  `--background image.jpg` for the map's details, and `--era 2014 --sliders more --cs 4.5 --sv 1.8` (also `--ar`,
  `--od`, `--hp`) for style.
- **Linux / macOS:** `./start.sh` does the same (macOS runs on the CPU).
- **Problems or feedback:** [open an issue](https://github.com/Anime-Shhh/osu-gen/issues/new/choose). There are forms
  for bugs and for map quality.
- **Model weights** are downloaded from [Hugging Face](https://huggingface.co/anime-shh/osu-beatmap-generator-v3)
  under CC BY-NC 4.0: free to use with credit, not for sale.

![v3 pipeline](docs/v3/architecture.png)

## Results (val300)

300 held-out charts, one map per chart, each generated with that chart's own stars / AR / OD / CS / HP / era.
Every v3 variant gets the same budget of 16 candidates and the same selection rule (valid, then closest to
target stars). Intervals are 95% song-grouped bootstrap. `human-other` scores a second human mapper's chart against the
reference. Only 73 of the 300 charts have such a partner within 0.5★, so this row is a ceiling estimate on a
subset. Both v3 rows use the current inference defaults (2026-11-30). Full table, including earlier runs:
[docs/v3/results/val300.md](docs/v3/results/val300.md).

| System | F1@10 ms | F1@25 ms | ≤¼-beat pair recall | Valid | Star MAE |
|---|---|---|---|---|---|
| human vs human (73 charts) | 0.707 [0.667, 0.742] | 0.732 [0.705, 0.759] | 0.516 [0.396, 0.628] | 1.000 | 0.275 |
| **v3 full (T → R → G)** | **0.615** [0.592, 0.637] | **0.677** [0.663, 0.691] | **0.556** [0.511, 0.598] | **0.997** | **0.063** |
| v3, oracle grid (human red lines) | 0.683 [0.669, 0.695] | 0.683 [0.669, 0.695] | 0.564 [0.521, 0.605] | 0.997 | 0.066 |

Style: paired excess distance over the human reference on the same songs. 0 means human-level, lower is better.

| Metric | human-other | v3 full |
|---|---|---|
| snap-divisor JS | 0.000 | 0.002 |
| rhythm trigram JS | 0.000 | 0.005 |
| spacing W1 | 0.025 | 0.048 |
| turn-angle W1 | −0.020 | 0.042 |
| stack-rate diff | 0.015 | −0.046 |
| slider curve-type JS | 0.000 | 0.008 |
| slider length W1 (px) | 2.5 | −13.0 |
| density W1 (objects/min) | 0.4 | −1.8 |
| SV changes W1 (/min) | −0.1 | 3.8 |
| new combo on downbeat diff | −0.02 | 0.06 |
| object-kind mix JS | 0.001 | 0.000 |
| sliders shorter than one circle radius (rate diff) | 0.006 | 0.016 |
| jump size in circle radii W1 | −0.03 | 0.28 |
| on-screen overlap rate W1 | −0.002 | −0.001 |

Structure, medians per map (second human mapper in brackets): v3 has 1.10× the human object count [1.09×],
40% sliders [44%], 6% of sliders shorter than one circle radius [2%], median jump 3.3 circle radii [3.7],
2.9% of objects overlapping an earlier object still on screen [3.1%], and 44% of doubles exactly stacked [41%].

**Findings**

- **Generating rhythm on a beat grid is what puts it at human level.** Every onset R emits sits on one of the 24
  slots of a beat, so snap divisors, rhythm trigrams, kind mix and density all match human charts, and fast
  patterns (doubles, triples, streams) are recalled as often as a second human mapper would.
- **The learned timing stage costs little at 25 ms:** 0.683 → 0.677. At 10 ms it costs more (0.683 → 0.615),
  roughly the spread between human mappers' own offsets for the same song (onset-lag IQR 7 ms across human grids).
- **Rejection sampling, not the model, gives sub-human star error.** The first candidate alone has a star MAE of
  0.23.
- **Teacher-generated geometry did not measurably help G.** G (human + synthetic) and G0 (human-only) were
  indistinguishable on every metric in the pre-fix run.
- **The sampler matters as much as the weights.** Fixing the order in which R reveals tokens (same checkpoint)
  added 0.05 F1 and removed the 13% over-density.
- **Placement overlap is fixed at sampling time.** Without retraining, G's declutter step brings on-screen overlap
  from 9.5% to the human level (2.9% vs 3.1%) at no F1 cost. Moving doubles, triples and streams as one shape
  keeps their spacing human-like and the star error at 0.063
  ([first version](docs/v3/results/declutter-2026-11-29.md), [current](docs/v3/results/geometry-2026-11-30.md)).

## Architecture

All three learned stages share one block design: a pre-norm DiT with RMSNorm, SwiGLU, RoPE and AdaLN-zero
conditioning, using PyTorch SDPA attention. Each stage has its own dilated depthwise-conv front end over shared
130-d audio features. The features are 128 log-mel bands, spectral flux and RMS at 22.05 kHz with hop 110
(≈4.99 ms).

**T — timing (16M parameters, 8×384).**
- *Network:* conv front end at 5 ms, stride-4 downsample to a 20 ms transformer, transposed conv back to 5 ms
  with a skip connection.
- *Outputs:* per-frame beat and downbeat logits, plus an 80-bin log-tempo class.
- *Labels:* osu! red lines, so the tempo head learns which tempo octave a mapper would choose.
- *Tempo fit:* precision comes from a deterministic fit in [src/v3/infer/tempo.py](src/v3/infer/tempo.py), not
  the network:
  1. Peak picking.
  2. Per-candidate period refinement by phase coherence.
  3. Weighted least-squares grid fit, scored by a strong-peak coverage term.
  4. Segmentation into multiple red lines only when some 8 s window stops fitting a single grid.

**R — rhythm (51M parameters, 12×512): masked discrete diffusion (MDLM).**
- *Tokens:* one token per beat. Each beat has 24 slots, the union of 1/16 and 1/12, so ¼-beat doubles and
  triplets are explicit tokens.
- *Per-beat state:*
  - an onset pattern from a vocabulary of 119 human patterns, which covers 99.95% of training beats;
  - for each onset: kind, duration class, repeat count, new combo, stack;
  - a slider-velocity class per beat.
- *Unmasking order:* attributes stay masked until their beat's pattern is revealed.
- *Audio input:* sampled at the 24 slot times of every beat.
- *Sampling:* 32 steps with classifier-free guidance (scale 1.5).
- *Legalizer:* a rule-based legalizer turns tokens into timed objects and resolves hold collisions.

**G — placement (49M parameters, 12×512): rectified flow.**
- *State per object:* head (x, y), plus 32 unit heading vectors at equal arc-length steps for sliders.
- *Slider length:* pixel length is given by SV × duration, so path length is exact by construction:
  `path = head + cumsum(heading · L / 32)`.
- *Training:* velocity prediction with self-conditioning.
- *Constrained sampling:* late in sampling, the predicted clean state is projected and re-noised consistently.
  The projection enforces exact stacks and translates combo groups into the legal footprint (heads inside
  512×384, slider bodies inside osu!'s visible area).
- *Training data:* human charts plus flagged teacher-generated geometry variants. G0 is the matched human-only
  ablation.

**Export and selection.**
- *Export:* native curve fitting (linear → perfect arc → Bézier), red and green lines, `.osu` v14.
- *Checks:* footprint and overlap validity, and rosu-pp star rating.
- *Selection:* 4 rhythm × 4 placement candidates. The valid candidate closest to the target stars wins.

## Data

Built by Phase 0 ([src/v3/data](src/v3/data)) from public ranked-map archives.

- **Scale:** 34,413 songs.
  - Rhythm: 130,617 train / 5,873 val / 5,741 test charts.
  - Placement: 132,492 human charts, plus 124,630 synthetic geometry variants in train only.
  - Timing: 96,068 train charts.
- **Leakage control:** cross-split duplicates are found by binary audio fingerprints, robust to trims and
  tempo/pitch-warped versions such as nightcore. Splits are song-grouped. 440 leak groups
  were removed from evaluation.
- **Offset audit:** a per-source and per-encoder offset audit corrects encoder-delay offsets; 258 songs with
  unreliable offsets are quarantined.
- **Pre-flight gates:** grid coverage, objects on grid, and slider-path round trips must pass before any GPU
  training starts.

## Training

| Stage | Steps | GPU-h (A100 40GB) | Selection metric |
|---|---|---|---|
| T | 113k | 20 | grid drift pass rate (the released checkpoint); now the offset-invariant shape-pass rate |
| R | 405k | 40 | onset F1@25 on fixed validation crops |
| G / G0 | 373k / 371k | 35 / 35 | spacing / turn W1 + out-of-bounds rate |

- 2-GPU DDP with bf16 autocast (weight-cast cache disabled so the no-grad self-conditioning pass keeps gradients).
- AdamW with a warmup-stable-decay schedule (linear decay over the last 20% of steps), EMA weights for evaluation.
- The step budget comes from a throughput probe and a GPU-hour budget.
- Every run is crash-safe and resumable from `last.pt`, and runs from an immutable source snapshot.
- On Slurm, training starts only after a full-data sweep (every chart's first, last and random crop) and a
  2-rank bf16 DDP smoke test pass.

## Usage

```bash
# Inference, one difficulty; writes .osu, .osz and report.json. --pack takes the released model pack
# (python -m src.v3.app download fetches it); training run directories work too.
python -m src.v3.infer.pipeline --audio song.mp3 --out out/song --stars 5.0 --pack models/v3-beta-1 \
    --title "Title" --artist "Artist"          # --candidates 4x4  --cfg 1.5  --seed 0
#   or: --timing runs/v3-timing-base --rhythm runs/v3-rhythm-base --placement runs/v3-placement-base

# Build the model pack from training runs (maintainers)
python -m src.v3.app.pack export --timing runs/v3-timing-base --rhythm runs/v3-rhythm-base \
    --placement runs/v3-placement-base --out models/v3-beta-1

# Training a stage
python -m src.v3.train.run rhythm --run-dir runs/v3-rhythm-base --data $V3_DATA_ROOT --budget-gpu-hours 40

# Tests
python -m pytest tests/v3
```

Inference needs under 2 GB of GPU memory (1.0 GB peak allocation for a 3-minute song with 16 candidates). It also runs on CPU, much
more slowly. The Slurm drivers in [scripts/amarel/v3](scripts/amarel/v3) cover Phase 0, training
(`submit_training.sh`), evaluation (`submit_eval.sh`) and progress (`status.sh`).

## Layout

| Path | Contents |
|---|---|
| `src/v3/data` | Phase 0: audio features, chart parsing, grid encoding, dedup, offset audit, manifests |
| `src/v3/models` | `timing.py`, `rhythm.py`, `placement.py`, shared `blocks.py` |
| `src/v3/train` | trainer (`loop.py`), per-stage data and losses, pre-flight sweep |
| `src/v3/infer` | tempo fit, legalizer, export, end-to-end pipeline |
| `src/v3/eval` | val300 harness, metrics, song-grouped bootstrap |
| `src/v3/app` | local app: model pack download, web page, command line |
| `docs/v3` | architecture figure and evaluation results |
| `scripts/amarel/v3` | Slurm drivers for data, training, evaluation |

Earlier designs (v1, v2) and their experiments are kept on the
[`legacy-pre-v3`](https://github.com/Anime-Shhh/osu-gen/tree/legacy-pre-v3) branch.

## Status and next steps

Phases 0–4 of the plan are complete: data, evaluation harness, pilot, training, and integration plus evaluation.

**Fixed after Phase 4** ([diagnosis](docs/v3/results/diagnosis-2026-11-28.md)). Play-testing found a slider
flood that the Phase 4 metrics did not measure: about 95% of objects were sliders (humans 50%), many shorter than
one circle radius.
- **Cause:** R's sampler revealed duration, repeat and SV tokens before an onset's kind. Training only ever shows
  those tokens next to a slider, so the model read them as "slider". The sampler now reveals attributes in
  dependency order: pattern, then kind, then duration and repeats, then SV.
- **Effect:** same weights, slider share 35%, density at the human level, F1@25 0.632 → 0.680.
- **Also fixed:** near-duplicate onsets 1–8 ms apart (a partial beat before a red line), which caused the skewed
  oracle-grid spacing interval.
- **New metrics:** the harness now reports structure metrics: kind mix, short sliders, jump size, spread and
  on-screen overlap.
- **Sampling settings:** an ablation over guidance scale and pattern temperature
  ([results](docs/v3/results/ablation-r-sampling-val100.md)) found no setting that beats the default.
- **On-screen overlap:** G's sampler now pushes each head off earlier objects still on screen, which brings overlap
  from 9.5% to 1.0% [human 2.8%] and removes the "object 3 under object 1" pattern
  ([details](docs/v3/results/declutter-2026-11-29.md)). `--no-declutter` turns it off.

**Geometry and object mix (2026-11-30).** Play-testing showed maps packed toward the centre and doubles/triples
pulled apart. All of these are inference-time changes; the weights are unchanged.
- **Era conditioning:** inference defaulted to an era bucket the models were never trained on, which compressed
  maps toward the centre. It now defaults to the newest trained bucket. Mean distance from the playfield centre
  on test songs went from 112–132 px to 140–168 px (human charts for one of those songs: 143–167 px).
- **Bursts move as one shape:** the declutter step now treats compact doubles, triples and streams (≤ ¼ beat
  apart and within one circle of each other) as rigid groups, so it no longer pushes their notes apart. Doubles
  that land within a quarter radius of a stack snap to an exact stack.
- **Long sliders fold:** slider bodies too long for the screen are mirrored at the edges with their length
  kept, so timing is unchanged. This targets the one val300 chart that had no valid candidate.
- **Slider share:** R's kind probabilities are calibrated (0.450 predicted vs 0.451 true under training-style
  masking), but its sampler drew too few sliders (0.41 on human onset patterns). A slider-logit offset of 0.4,
  chosen on 200 validation crops outside val300, brings that to 0.446 (true 0.442).
- **New metric:** the harness reports how far apart doubles are (stacked, overlapping, apart).
- **val300 with all of these** ([details](docs/v3/results/geometry-2026-11-30.md)): star MAE 0.132 → 0.063,
  overlap 1.0% → 2.9% [human 3.1%], doubles stacked 39% → 44% [41%], ¼-beat jumps 1.47 → 1.16 radii [1.24],
  slider share 0.36 → 0.40 [0.44], F1 unchanged.

**Vocals vs beat (rap songs)** ([details](docs/v3/results/vocals-vs-beat.md)). Human mappers anchor on the
drums in every genre; hip-hop mappers follow vocals the most. At the human tempo v3 follows vocals as often as
human mappers do, hip hop included. The rap problem is tempo: T picks half or double the human tempo on 15 of
60 held-out hip-hop songs (1–5 of 60 in other genres), and hip hop is 1.4% of the training charts.

Open items:

- tempo octave on hip hop (T picks half or double the human tempo on 25% of hip-hop songs);
- one 8★ val300 chart has no valid candidate: its 800–3200 px sliders still leave the screen after export;
- doubles style is less consistent within a map than a human's (humans tend to stack all near doubles or offset
  all of them);
- slider share still below human (0.40 vs 0.44), lowest on some 4.5★ maps;
- realism-classifier and memorization metrics;
- audio-intervention tests;
- ablations (era conditioning, R scale or seed);
- the one-time held-out test-set run with a blind A/B.

## License

The code is released under the [MIT License](LICENSE). Copies and substantial portions must keep the copyright
notice. The trained weights are published separately on
[Hugging Face](https://huggingface.co/anime-shh/osu-beatmap-generator-v3) under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial, with credit). Training data and
audio are not distributed.
