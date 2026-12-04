# Vibration Trend Classification and Onset Estimation

[![make.fun](https://img.shields.io/badge/make.fun-bounty-7C3AED)](https://make.fun/bounties/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend)
[![Prize](https://img.shields.io/badge/prize-%2420-brightgreen)](https://make.fun/bounties/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend)
[![Repo](https://img.shields.io/badge/repo-vibration--trend-blue)](https://github.com/Iyannn11/vibration-trend)

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounties/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend)
($20, winner-take-all). A single Python 3.13 standard-library program
(`main.py`) reads one vibration time series and reports what kind of
trend change it contains and when that change started.

## Usage

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

For every `*.in` file in the input directory (one JSON line with
`timestamps` and `values`), it writes a matching `*.out` file with one
JSON line:

```json
{"label": "sustained_rise", "onset_time": 42.0869}
```

`label` is one of `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, or `insufficient_data`. `onset_time` is a number for the
three change labels and `null` otherwise. Deterministic, no network,
no clock, no randomness; a 30,000-element series runs in well under
0.2 seconds.

## Approach

1. **Active readings.** Inactive periods log low "floor" readings (or
   nothing). The largest multiplicative gap in the sorted values
   separates the floor group from the active readings; a low group is
   dropped only when it is clearly a floor (interleaved with, or
   strictly before, the active readings, with a small median ratio).
   Isolated high readings among floor readings are treated as glitches.
2. **Insufficient data (rules A/B/C).** Fewer than 15 active readings,
   an active span under 14 days, or a clear upward departure only in
   the final days (2–5 elevated readings, under 7 days from the
   pre-departure level) all return `insufficient_data`.
3. **Departure scan.** Sliding-window medians (windows 20 and 5) flag
   where the level leaves its baseline. The baseline is the median of
   the 40 readings before the trigger, so daily/weekly cycles average
   out. Each candidate onset is validated in turn: a persistent
   crossing of 1.30× baseline, or a midpoint crossing toward the
   settled end level.
4. **Shape classification.** The post-onset series is classified by
   its shape: a peak that recovers to (near) the baseline with the
   elevation concentrated in the first days is a `spike_recovery`;
   a level that keeps climbing (rising thirds, late median well above
   the early post-onset median) is a `sustained_rise`; a level that
   settles at a new plateau is a `step_stable`. A departure that never
   leaves the range of levels seen well before the onset is a return
   to an earlier operating regime, not a change.
5. **Validation.** Every candidate must hold right after the onset
   (no dip back to baseline within 10 days, except for spikes, which
   decay by definition), must be a confirmed change (≥6 readings
   spanning ≥10 days before the onset, ≥7 spanning ≥14 days after),
   and its onset is refined to the crossing midpoint (or extrapolated
   back to the baseline for slow rises, which start below any
   threshold). A slow rise that never triggers a threshold is caught
   by a last-vs-first median fallback.
6. **Temporary effects.** Restart transients (brief elevation then
   decay), recurring operating levels, isolated glitches (median
   filters with windows 7 and 3), gaps of days–weeks (time-aware
   crossings, gap-aware onset midpoints), and heavy-tail noise
   (medians everywhere, never means) are handled explicitly.

## Verification

- All 8 public examples pass the kit checker (`dev-1` … `dev-8`),
  including exact onset matches on `dev-1` (42.0869).
- Two independent 42-case synthetic suites (different seeds, covering
  every label plus rules A/B/C, gaps, floor blocks, glitches,
  restarts, cycles, and 3650-day spans): 41/42 and 39/42. The
  remaining failures are a 3650-day rise whose slope is below the
  noise floor at onset (no classifier can locate it within 4 days)
  and two small steps hidden in a gap / masked by a cycle trough.
- Two runs on the same input produce byte-identical output, and the
  entry runs correctly from a read-only copy.

## License

MIT — see [LICENSE](LICENSE).
