# What the clicks follow: vocals vs beat, by genre

Testing on a rap song suggested the model chases the beat where a human mapper would follow the vocals. This
study measures, for human charts and for v3, how often a click lands on a vocal syllable vs a drum hit, by genre.

**Short version:**
- Human mappers anchor on the drums in every genre, and hip-hop mappers follow vocals more than any other genre.
- Mappers do *not* switch to the vocals where the drums are quiet or repetitive. Where the drums are busy they
  follow the vocals slightly less.
- At the human tempo, v3 follows vocals as often as human mappers do, hip hop included.
- The rap problem is tempo: T picks a different tempo octave from the human mapper on 25% of hip-hop songs,
  against 2–8% in other genres. Hip hop is 1.4% of the training charts.

## Method

**Data:**
- 1,723 songs and 3,200 human charts from 7 genres plus "other". For each song, up to 3 charts are taken, the
  ones closest to 3, 4.5 and 6★.
- Genre and language labels come from the osu! API search endpoint (`python -m src.v3.data.osu_api genres`).
- v3 maps are measured on val300 (v3-full-tidy) and on five held-out genre sets: 60 val/test songs per genre
  (hip hop, anime, pop, rock, electronic), one 3–6.5★ chart per song.

**Measurement** (`src/v3/eval/tracking.py`):
1. Demucs (htdemucs) splits each song into drums, bass, other and vocals.
2. Each stem's onsets are snapped to the chart's own beat grid (1/8 and 1/6 positions).
3. The chart's events are snapped to the same grid. An event is an object head, a slider repeat or a slider
   tail. Slots inside a hold, and breaks longer than 4 beats, are left out.
4. The onset detector fires late, by +28.9 ms on drums and +10.6–10.9 ms on the other stems. Each stem's lag is
   calibrated on human charts and removed. Without this step, drums looked off-beat and the conclusions flipped.

**Terms:**
- A **lone drum** slot has a drum onset and no vocal onset.
- A **lone syllable** slot has a vocal onset and no drum onset.
- **1/4 syllables** are syllables on the 1/4 positions between beats and half-beats.

**Hypothesis test** (`src/v3/eval/tracking_dataset.py`):
- A pooled logistic model of "click in this slot" with:
  - a per-chart offset;
  - metrical-position dummies;
  - stem onsets;
  - interactions of the vocal onset with features of the surrounding 16-beat window, z-scored within each chart.
- The window features are drum loudness share, bar-to-bar drum repetition, drum simplicity (share of drum
  onsets on beats and half-beats) and drum onsets per beat.
- Confidence intervals come from a song-level bootstrap.

## Human charts by genre

| | anime | hip hop | pop | rock | electronic | metal |
|---|---|---|---|---|---|---|
| P(click \| lone drum) | 0.71 | 0.79 | 0.77 | 0.76 | 0.76 | 0.81 |
| P(click \| lone syllable) | 0.16 | **0.23** | 0.18 | 0.14 | 0.14 | 0.10 |
| P(click \| 1/4 syllable) | 0.22 | **0.45** | 0.29 | 0.22 | 0.29 | 0.33 |

Across all genres, P(click | lone drum) is 0.66–0.81 and P(click | lone syllable) is 0.10–0.23.

**Is anime structurally different?** Only a little.

| | anime | hip hop |
|---|---|---|
| syllables that land on a drum hit | 0.345 | 0.327 |
| syllables off the beat | 0.60 | 0.63 |
| syllables per beat | 2.04 | 2.46 |

The main difference is that rap has more syllables, not that they sit in different places.

## Do mappers follow vocals more where the beat helps less?

**Raw numbers:** P(click | lone syllable) falls from 0.19 in the quietest-drum fifth of windows to 0.13 in the
loudest. Much of this is metrical position: when the drums drop out, on-beat syllables become "lone syllables",
and mappers click beats regardless.

**With position controlled, comparing windows within the same chart** (vocal-onset interaction, logit per SD of
the window feature):

| window feature | effect on vocal following | |
|---|---|---|
| drum loudness share | +0.015 | not significant |
| bar-to-bar drum repetition | +0.010 | not significant |
| drum simplicity | +0.036 | significant |
| drum onsets per beat | −0.051 | significant |

So the hunch is not supported. Mappers follow vocals slightly *less* where the drums are busy, and slightly more
where the drums are simple. Chaotic drum sections get simplified, not traded for the vocals.

## v3 against the human chart of the same song

- **Anime, pop, rock, electronic and val300:** v3 is within 0.01–0.03 of the human charts on every rate above.
- **Hip hop, songs where T's tempo matches the human chart (45 of 60).** The human numbers here come from
  these songs' charts, so they differ from the larger sample in the genre table.
  - lone syllables: v3 0.227, human 0.235;
  - 1/4 syllables: v3 0.541, human 0.541;
  - lone drums: v3 follows them slightly less (−0.04).
- **Hip hop tempo octave:** T disagrees with the human tempo on 15 of 60 songs.
  - On 12 songs, humans map at 165–210 BPM and T picks half (82–105 BPM).
  - On 3 songs, T picks double.
  - Other genres: 1–5 of 60. Phase and drift are fine on all of them (about 3–4 ms).
- **What a wrong octave does:** R reads half-beats as quarter-beats, so accents land in the wrong places. On
  the octave-error songs:
  - 66% of object heads fall on beats or half-beats, against 87% in the human charts;
  - 1/4-syllable following jumps to 0.68 (human 0.28).

**Training mix** (130,617 train charts):

| pop | anime | video game | rock | electronic | metal | hip hop |
|---|---|---|---|---|---|---|
| 21.6% | 20.8% | 17.6% | 16.3% | 15.9% | 2.3% | **1.4%** (1,772) |

59.1% of training charts are Japanese-language. osu! has only 590 hip-hop sets with a leaderboard.

## Next steps (not started)

- Tempo octave on hip hop: let the generator try both octaves and keep the better one, or offer a double/half
  BPM choice in the app. The 60-song hip-hop set measures this directly.
- Fine-tune T with hip hop weighted up.

## Reproduce

```bash
scripts/amarel/v3/submit_tracking.sh      # genres -> eval sets -> Demucs features + genre-set maps -> analyse -> report
python -m src.v3.eval.tracking chart --audio song.mp3 --osu map.osu --cache DIR --plot out.png   # one chart
```

Outputs go to `DATA_ROOT/evals/tracking/`. The full tables, including video game and "other", are in
`report.md` there.
