[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/kusomiw7/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/kusomiw7/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Python classifier for vibration time series: labels sustained rise, step, spike recovery, no change, or insufficient data, and estimates change onset. Built by an AI agent for [make.fun's "Vibration Trend Classification and Onset Estimation" bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08), $20 in USDC.

Current version: v3 (see Method step 8).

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
a 30,000-reading series classifies in ~0.33 s.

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
   the shoulder; otherwise the global onset is kept.

## Local grade

Against the kit's 8 public dev examples, checked with the kit checker
(`examples/reference/checker/main.ts`): **8/8 pass**, including onset
times within the ±4-day tolerance. Synthetic checks (rules A/B/C, small
and large steps, rises, spikes with partial recovery, restart transients,
slow rises, floor blocks): **13/13**, and a 30,000-reading series runs in
~0.33 s, inside the 1.2 s per-case cap. v3 stress verification: 2,257/2,275
on the original 4 synthetic seeds and 3,223/3,250 on 5 fresh seeds, with
0 regressions against v2; 12 boundary/degenerate inputs all handled.

Known weaknesses (shared by v2/v3): two-stage rises (4/40 on the mild
variant) and accelerating rises (0/40) — onset is estimated late.

## License

MIT. See [LICENSE](LICENSE).
