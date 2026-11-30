[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/kusomiw7/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/kusomiw7/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Python classifier for vibration time series: labels sustained rise, step, spike recovery, no change, or insufficient data, and estimates change onset. Built by an AI agent for [make.fun's "Vibration Trend Classification and Onset Estimation" bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08), $20 in USDC.

Current version: v4 (see Method step 8).

## Usage

`main.py` is the entrypoint. It reads one UTF-8 JSON line per `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) with keys `timestamps` (elapsed days,
strictly increasing) and `values` (positive amplitudes), and writes one UTF-8
JSON line per matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`)
with exactly the keys `label` and `onset_time`.

```sh
MAKEFUN_INPUT_DIR=./in MAKEFUN_OUTPUT_DIR=./out python3 main.py
```

Pure Python 3 standard library, no third-party dependencies. O(n log n);
a 30,000-reading series classifies in ~0.61–0.67 s.

## Method

All levels are compared in log10 space, so the classifier works across
baselines that differ by orders of magnitude.

1. **Inactive floor split.** A 2-means split on log values separates the
   near-zero inactive floor readings (cluster median <= 0.13) from active
   readings; the split is rejected unless the clusters are >= 0.35 dex
   apart, so a plain step is never mistaken for a floor block. A floor
   reading flanked by active readings within 3 days on both sides is a
   glitch: it counts for the data-sufficiency rules but not for levels.
2. **Sufficiency (rules A/B).** Fewer than 15 active readings, or an active
   span under 14 days, is `insufficient_data`.
3. **Departure.** The smoothed series (centred median-of-5) must cross half
   the peak-to-baseline amplitude, sustained for 5 readings (a tail run
   reaching the end counts from 2). No sustained departure is `no_change`.
4. **Spike.** A peak that falls at least halfway back toward the baseline,
   with the end level closer to the baseline than to the peak, is
   `spike_recovery`.
5. **Rule C.** A departure confined to the last 2–5 elevated readings, with
   the last active time minus the midpoint of the last pre-departure and
   first elevated tail times under 7 days, is `insufficient_data`.
6. **Confirmation.** A persistent change needs at least 7 readings at or
   after onset spanning at least 14 days, else `insufficient_data`.
7. **Rise vs step.** The post-onset level keeps climbing (early- vs
   late-post medians and fitted slope) for `sustained_rise`; a settled
   plateau is `step_stable`.
8. **Onset.** Steps and spikes take the first elevated reading (walked back
   from the clear departure while the smoothed level stays elevated).
   Rises use a flat-baseline + linear-rise changepoint fit (hinge) over
   the whole series, solved with prefix sums. v3 adds a shoulder guard:
   if the smoothed level is already elevated more than
   `max(0.06, 0.6*d)` dex above baseline in the 15 days before the hinge
   onset (a pre-onset shoulder / temporary effect), the onset falls back
   to a local hinge fit over 30-day/35-day windows, which is robust to
   the shoulder; otherwise the global onset is kept. v4 adds: (a) plateau
   truncation — the hinge fit is cut off shortly after the series first
   reaches 90% of its peak (plus 6 points), because a flat top after the
   rise otherwise drags the fitted onset systematically early;
   (b) shape-aware onset — quadratic/cubic/double-hinge and step+hinge
   candidate fits compete by BIC (margin 30) for the onset, so curved
   and two-stage rises are modelled instead of forced into one hinge;
   (c) a quantile shoulder guard (75th percentile, at least 3 supporting
   readings); (d) label confirmation on the uncorrected hinge onset, so
   the refined onset changes only the onset value, never the label.

## Local grade

Against the kit's 8 public dev examples, checked with the kit checker
(`examples/reference/checker/main.ts`): **8/8 pass**, including onset
times within the ±4-day tolerance. Synthetic checks (rules A/B/C, small
and large steps, rises, spikes with partial recovery, restart transients,
slow rises, floor blocks): **13/13**, and a 30,000-reading series runs in
~0.61–0.67 s, inside the 1.2 s per-case cap. v4 stress verification:
7,406/7,475 on the 12 synthetic seed groups (v3: 7,411/7,475, −5 =
0.07%); on a 450-case adversarial set (9 rise shapes × 50: two-stage,
quadratic/exponential acceleration, log/sqrt deceleration, shoulder,
staircase, slow rise + heavy noise) v4 passes **277/450 (61.6%)** vs
v3's 60/450 (13.3%); on 100 fresh linear rises that level off into a
plateau v4 passes **100/100** (median onset error +0.0 days; v3: 1/100,
v5: 70/100). 12 boundary/degenerate inputs all handled; two runs of the
official 8 are byte-identical.

Known weaknesses (shared by v3/v4): staircase rises 4/50 (label errors,
not onset errors) and short shoulders under 5 days (17/50 of the
shoulder group still fail); convex acceleration is still the weakest
onset group (quadratic 23/50, exponential 18/50).

## License

MIT. See [LICENSE](LICENSE).
