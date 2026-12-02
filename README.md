# Vibration Trend Classification

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/oxizbinance-aox/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/oxizbinance-aox/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08):
given a series of vibration amplitudes over time, say whether the
underlying level rose steadily, stepped up and stayed, spiked and came
back, did not change, or simply does not have enough usable data to
tell — and, when there is a change, when it started.

## Run

```sh
python3 main.py
```

Reads every `*.in` file in `$MAKEFUN_INPUT_DIR` (default `/input`) and
writes one JSON line per case to `$MAKEFUN_OUTPUT_DIR` (default
`/output`), with the same file stem and the `.out` extension. Each
output is exactly `{"label": ..., "onset_time": ...}` — `onset_time`
is a number inside the input time range for a change, and `null`
otherwise. Python 3.13, standard library only, deterministic: the
same input always gives the same output.

## How it works

All amplitudes are handled in log10, so a doubling is the same step
wherever it happens on the scale. The classifier is a small pipeline
of explicit, readable checks — no fitted model, no randomness.

1. **Inactive readings out.** Sensor downtime logs very low floor
   readings. A large gap in the sorted values marks the floor, but
   only when the low readings really interleave with the live ones
   (or bracket them in time) — otherwise a genuine step up would be
   mistaken for a floor and deleted.
2. **Two operating levels in.** Some machines switch between two
   recurring levels. When the values split into two clusters that
   overlap in time and are each spread across the whole series, the
   lower cluster is shifted up onto the upper one, so level
   switching is not read as a trend. A time-separated split — a
   step, a rise, a spike — is never normalised.
3. **Not enough data.** Fewer than 15 usable readings, or a usable
   span under 14 days, means `insufficient_data`. The same verdict
   applies when the only sign of a change is a handful of elevated
   readings at the very end, too recent to confirm (the brief's
   rule C), or when a claimed change lacks enough readings on either
   side of it.
4. **Find a level shift.** Binned medians are scanned for the
   upward shift that best separates the series, with two guards:
   most post-shift readings must sit above the pre-shift median,
   and most must sit above the pre-shift 80th percentile, so a
   mixture of levels cannot fake a shift. The onset is the later of
   two estimators — a walk back through smoothed bin medians and a
   sustained-departure scan — because the walk wanders early
   through pre-change noise and the sustained scan fires late.
5. **Find a spike.** If no shift is found, windows of a few days
   are scanned for a bump that rises clearly and then comes back
   to the old level. A bump right after a long gap is only
   accepted if it holds its height (a restart transient decays).
   A second, reading-level scan covers sparse series where a bin
   mixes spike and baseline readings and the bin median hides the
   spike.
6. **Name the shape.** On the readings after the onset, the
   classifier compares the early and late parts of the post-change
   series: a peak that falls back is `spike_recovery`, a level
   that keeps climbing is `sustained_rise`, a level that stays up
   is `step_stable`, and a level that never really moved is
   `no_change`. Isolated sensor glitches are removed first, but a
   run of similar readings within a few days is kept — that is a
   short spike, not a glitch.

## Verification

- The 8 public development cases pass the kit's official checker
  (8/8): `sustained_rise`, `no_change`, `insufficient_data`,
  `step_stable`, `step_stable`, `spike_recovery`, `no_change`
  with onsets inside the checker's allowed windows.
- A scratch generator mimicking the brief (irregular sampling,
  gaps, floor stretches, two operating levels, weekly cycles,
  heavy-tailed noise, glitches, restart transients) scores
  about 65% on dev-like suites across three seeds — the public
  cases are saturated, so the entry's edge is meant to be
  accuracy on the hidden cases, not size.
- Runtime: about 0.5 s on a synthetic 30,000-reading case
  (the brief's maximum), well inside the per-case limit.
