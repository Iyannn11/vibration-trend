"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) with
keys "timestamps" and "values", writes one JSON line per .out file in
MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and "onset_time".

Method (stdlib only, deterministic, no network, no clock):
  1. Exclude low "floor" readings logged during inactive periods: the
     largest multiplicative gap in the sorted values separates the floor
     cluster from the active level.  A low group that is interleaved in
     time with the high group is floor; a low group strictly before the
     high group is floor only when it is far below the high level
     (otherwise it is a pre-change plateau).  A low group holding most
     of the readings is the baseline, not floor.
  2. Rules A / B: fewer than 15 active readings, or an active span under
     14 days, means insufficient_data.
  3. Detect departures with two sliding-window median-ratio scans (a long
     window that averages out daily/weekly cycles and recurring operating
     levels, and a short window that catches brief spikes).  For each
     candidate, in time order, locate the onset by the first persistent
     crossing of 1.30x the pre-trigger baseline (or, for a step, the
     midpoint crossing between baseline and plateau), classify the
     post-onset shape (still rising / plateau / peak-then-recovery),
     require the elevation to hold right after the onset and not to decay
     back to baseline within a few days (a restart transient is rejected
     and the search continues), and require the confirmed-change counts
     and spans.  A departure that cannot be confirmed at the very end of
     the series is insufficient data (rule C); a tail-only elevation
     with no scan trigger is caught by a dedicated tail check.
"""

import bisect
import json
import math
import os
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def _med(a):
    return median(a)


def _q(a, f):
    """f-quantile of a list (nearest-rank, deterministic)."""
    if not a:
        return 0.0
    s = sorted(a)
    i = int(f * (len(s) - 1) + 0.5)
    if i < 0:
        i = 0
    if i >= len(s):
        i = len(s) - 1
    return s[i]


def _sliding_medians(a, w):
    """m[k] = median(a[k:k+w]) for k in 0..len(a)-w (sorted-list slide)."""
    n = len(a)
    if n < w or w <= 0:
        return []
    s = sorted(a[:w])
    out = []
    half = w // 2
    odd = (w % 2) == 1
    if odd:
        out.append(s[half])
    else:
        out.append(0.5 * (s[half - 1] + s[half]))
    for k in range(1, n - w + 1):
        old = a[k - 1]
        new = a[k + w - 1]
        i = bisect.bisect_left(s, old)
        while i < len(s) and s[i] != old:
            i += 1
        if i < len(s):
            del s[i]
        bisect.insort(s, new)
        if odd:
            out.append(s[half])
        else:
            out.append(0.5 * (s[half - 1] + s[half]))
    return out


def _floor_exclude(ts, vs):
    """Return (active_t, active_v) with low floor readings removed."""
    n = len(vs)
    sv = sorted(vs)
    best_i = -1
    best_r = 1.0
    for i in range(n - 1):
        lo = sv[i]
        if lo <= 0:
            continue
        r = sv[i + 1] / lo
        if r > best_r:
            best_r = r
            best_i = i
    if best_i < 0 or best_r < 1.5:
        return list(ts), list(vs)
    thr = math.sqrt(sv[best_i] * sv[best_i + 1])
    low = [i for i in range(n) if vs[i] < thr]
    high = [i for i in range(n) if vs[i] >= thr]
    if len(low) < 2 or len(high) < 3:
        return list(ts), list(vs)
    low_med = _med([vs[i] for i in low])
    high_med = _med([vs[i] for i in high])
    if high_med <= 0:
        return list(ts), list(vs)
    t_low_max = max(ts[i] for i in low)
    t_high_min = min(ts[i] for i in high)
    # Interleaved when a substantial share of the low readings occur
    # after the first high reading (floor singles sprinkled through the
    # series).  A couple of low readings late in the series are just a
    # cycle trough or a glitch, not floor.
    n_low_after = sum(1 for i in low if ts[i] > t_high_min)
    interleaved = n_low_after >= max(3, 0.25 * len(low))
    if len(high) >= 10:
        # A substantial high group: floor when it is interleaved with
        # the low group, or strictly after it but far above its level.
        if interleaved or (low_med / high_med) < 0.12:
            return [ts[i] for i in high], [vs[i] for i in high]
        return list(ts), list(vs)
    # A small high group (3-9 readings): only a real active period
    # counts, i.e. a contiguous block clearly above the floor.  A few
    # isolated readings far above the rest are glitches, not a level.
    if best_r >= 3.0:
        t_high = [ts[i] for i in high]
        between = [i for i in low
                   if min(t_high) <= ts[i] <= max(t_high)]
        if not between:
            return [ts[i] for i in high], [vs[i] for i in high]
    return list(ts), list(vs)


def _crossing(av, at, start, thr, b0):
    """First index k >= start where av[k] >= thr and the elevation
    persists: the readings within the next 7 days must stay elevated
    (median of the next three such readings >= thr, or at least four of
    the five readings k..k+4 are >= thr).  A crossing with no readings
    nearby (a gap edge) only counts when it is a large elevation.
    Returns k or None."""
    m = len(av)
    for k in range(start, m):
        if av[k] < thr:
            continue
        near = [av[i] for i in range(k + 1, min(m, k + 5))
                if at[i] - at[k] <= 7.0]
        if len(near) < 2:
            # No nearby readings to confirm persistence: only a large
            # elevation counts (a step right before a long gap).
            if av[k] >= 1.6 * b0:
                return k
            continue
        cnt = 1 + sum(1 for x in near if x >= thr)
        ok = cnt >= 4
        if not ok and len(near) >= 3:
            ok = _med(near[:3]) >= thr
        if ok:
            return k
    return None


def _midpoint_crossing(av, at, start, mid):
    """First index k >= start where the series crosses `mid` upward and
    stays there (median of the next three readings >= mid).  Returns
    (time, k) with the time linearly interpolated, or (None, None)."""
    m = len(av)
    for k in range(max(1, start), m):
        if av[k - 1] < mid <= av[k]:
            nxt = av[k + 1:k + 4]
            if len(nxt) >= 3 and _med(nxt) < mid:
                continue
            v0 = av[k - 1]
            v1 = av[k]
            t0 = at[k - 1]
            t1 = at[k]
            if v1 > v0 and t1 > t0:
                f = (mid - v0) / (v1 - v0)
                if f < 0.0:
                    f = 0.0
                if f > 1.0:
                    f = 1.0
                return t0 + f * (t1 - t0), k
            return t1, k
    return None, None


def _thirds_medians(av, k0):
    """Medians of the post-onset readings split into three equal-count
    groups.  Returns a list of up to three medians."""
    post = av[k0:]
    if len(post) < 6:
        return []
    n = len(post)
    out = []
    for s in range(3):
        seg = post[s * n // 3:(s + 1) * n // 3]
        if len(seg) >= 2:
            out.append(_med(seg))
    return out


def _classify(at, av, vf, vf3, k0, b0):
    """Classify the post-onset shape starting at active index k0.
    Returns (label, plateau) where label is one of the three change
    labels (or None when the departure does not hold up)."""
    post = av[k0:]
    if len(post) < 3 or b0 <= 0:
        return None, None
    p_early = _med(post[:7])
    p_late = _med(post[-7:])
    p_peak = max(vf[k0:]) if k0 < len(vf) else max(post)
    # A departure that never really leaves the range of levels seen
    # before the onset is a return to an earlier regime, not a change.
    # The comparison uses the peak (a brief spike's median can be low)
    # against the level well before the onset, so a late crossing
    # cannot contaminate the reference with the change itself.
    pre = av[:k0]
    if len(pre) >= 4:
        pre_ref = [av[i] for i in range(k0) if at[i] < at[k0] - 10.0]
        ref = pre_ref if len(pre_ref) >= 10 else pre
        p75 = _q(ref, 0.75)
        if p75 > 0 and p_peak <= 1.12 * p75 and p_late <= 1.12 * p75:
            return None, None
    # Spike: a real peak well above the level the series settles at,
    # with at least about half of the elevation recovered, and the
    # settled level back within the range of levels seen well before
    # the onset (a step whose plateau merely dips is not a spike).
    # The peak must also be concentrated in the first few days after
    # the onset: a step with a strong cycle (or a couple of glitches)
    # keeps producing high readings for weeks, a spike does not.
    pre90 = [av[i] for i in range(k0) if at[i] < at[k0] - 10.0]
    q90pre = _q(pre90, 0.90) if len(pre90) >= 10 else None
    recovered = p_late <= 1.45 * b0 or \
        (q90pre is not None and p_late <= 1.25 * q90pre)
    high_idx = [i for i in range(k0, len(av)) if av[i] >= 2.00 * b0]
    # Ignore isolated high readings (a lone glitch late in the series
    # is not a recurring episode).  high_idx is in time order, so a
    # reading is clustered exactly when a neighbouring high reading
    # (the one before or after it) is within 7 days.
    clustered = [i for idx, i in enumerate(high_idx)
                 if (idx > 0 and at[i] - at[high_idx[idx - 1]] <= 7.0)
                 or (idx + 1 < len(high_idx)
                     and at[high_idx[idx + 1]] - at[i] <= 7.0)]
    concentrated = True
    if len(clustered) >= 3:
        early = sum(1 for i in clustered if at[i] <= at[k0] + 7.0)
        concentrated = early / len(clustered) >= 0.70
    if p_peak >= 1.50 * b0 and p_late > 0 and p_peak > b0 and recovered \
            and concentrated:
        rec = (p_peak - p_late) / (p_peak - b0)
        if p_peak >= 1.30 * p_late and rec >= 0.45:
            return "spike_recovery", p_late
    # A second, glitch-robust peak estimate: the median of the five
    # highest post-onset readings (a single glitch cannot lift it).
    top5 = sorted(post, reverse=True)[:5]
    if len(top5) >= 5:
        p_raw = _med(top5)
        if p_raw >= 1.50 * b0 and p_late > 0 and p_raw > b0 and recovered \
                and concentrated:
            rec_r = (p_raw - p_late) / (p_raw - b0)
            if p_raw >= 1.50 * p_late and rec_r >= 0.60:
                return "spike_recovery", p_late
    # Sustained rise: the level keeps climbing through the end.  The
    # early level is read after the first week of post-onset readings so
    # a step's finite ramp is not mistaken for a rise, and over a wide
    # enough window that a cycle dip does not masquerade as a low start.
    thirds = _thirds_medians(av, k0)
    if len(thirds) >= 2 and thirds[0] > 0:
        if thirds[-1] / thirds[0] >= 1.35:
            return "sustained_rise", p_late
    p_early2 = _med(post[7:21]) if len(post) >= 10 else p_early
    if p_early2 > 0 and p_late / p_early2 >= 1.35:
        return "sustained_rise", p_late
    # Otherwise a persistent plateau at a higher level.
    if p_late >= 1.16 * b0:
        return "step_stable", p_late
    return None, None


def _continuity(at, av, k0, onset, b0, label, p_peak):
    """Does the elevation hold right after the onset?  A restart
    transient decays back to baseline within a few days, while a real
    change stays elevated (a spike excepted: it peaks and then recovers,
    but its immediate readings are strongly elevated)."""
    post = av[k0:]
    if len(post) < 2:
        return False
    imm = _med(post[:5])
    if imm < 1.12 * b0:
        return False
    if label == "spike_recovery":
        # A spike must actually be elevated in its first few days, not
        # just have a high peak somewhere later in the post-onset series
        # (a noise crossing at the very start of the series would
        # otherwise inherit a step that happens weeks later).
        early = [av[i] for i in range(len(av))
                 if at[k0] <= at[i] <= at[k0] + 3.0]
        if len(early) >= 2 and _med(early) < 1.20 * b0:
            return False
        return imm >= 1.20 * b0 and p_peak >= 1.40 * b0
    # The level must not have decayed back to baseline a few days after
    # the first elevated reading (the mark of a restart transient).
    decay = [av[i] for i in range(len(av))
             if at[k0] + 1.0 <= at[i] <= at[k0] + 5.0]
    if len(decay) >= 2 and _med(decay) < 1.12 * b0:
        return False
    nxt = av[k0 + 5:k0 + 15]
    if len(nxt) >= 3:
        return _med(nxt) >= 1.12 * b0
    # Too few readings after the immediate window (a gap or the tail):
    # fall back to the late level, which _classify already checked.
    return _med(post[-7:]) >= 1.12 * b0


def _confirmed(at, onset):
    """Confirmed-change counts and spans around `onset` (active times)."""
    pre = [t for t in at if t < onset]
    post = [t for t in at if t >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0:
        return False
    if post[-1] - post[0] < 14.0:
        return False
    return True


def _tail_departure(at, av):
    """A clear upward departure confined to the last few days (rule C):
    at least two elevated readings in the final 7 days, with the tail
    level above anything seen earlier.  Returns True when the tail
    looks like an unconfirmed departure rather than noise, a cycle
    peak, or a restart transient after a gap."""
    if len(av) < 15:
        return False
    end = at[-1]
    pre = [av[i] for i in range(len(av)) if at[i] < end - 7.0]
    tail = [(at[i], av[i]) for i in range(len(av)) if at[i] >= end - 7.0]
    if len(pre) < 10 or len(tail) < 2:
        return False
    b = _med(pre)
    if b <= 0:
        return False
    elev = [t for t, v in tail if v >= 1.30 * b]
    if len(elev) < 2:
        return False
    # Not a restart transient: the tail must not start right after a
    # long gap in the active readings.
    first_e = elev[0]
    prev = [t for t in at if t < first_e]
    if prev and first_e - prev[-1] > 7.0:
        return False
    last3 = [v for _, v in tail[-3:]]
    tail_med = _med(last3)
    q90 = _q(pre, 0.90)
    if tail_med >= 1.30 * b and tail_med >= 1.15 * q90:
        return True
    if len(elev) >= 3 and _med([v for _, v in tail]) >= 1.30 * b \
            and _med([v for _, v in tail]) >= 1.15 * q90:
        return True
    return False


def _onset_time(at, k):
    """Onset estimate from the first elevated reading k: the midpoint
    with the previous reading, but when the previous reading is far
    away (a long gap) the change most likely happened near the end of
    the gap, so report just before the elevated reading."""
    if k <= 0:
        return at[k]
    if at[k] - at[k - 1] > 8.0:
        return at[k] - 1.0
    return 0.5 * (at[k - 1] + at[k])


def _extrapolate_onset(at, vf, k0, b0, onset):
    """For a slow rise the fixed-threshold crossing lands late: the level
    at onset+4 days is barely above the baseline.  Fit the trend over a
    long window after the crossing (long enough for daily/weekly cycles
    to average out) and extrapolate back to the baseline level; a linear
    rise is recovered almost exactly.  Returns the extrapolated onset,
    or `onset` unchanged."""
    span = at[-1] - at[0]
    w = max(40.0, min(90.0, span / 2.0))
    t0 = at[k0]
    xs = []
    ys = []
    for i in range(k0, len(vf)):
        if at[i] > t0 + w:
            break
        xs.append(at[i])
        ys.append(vf[i])
    if len(xs) < 10:
        return onset
    # Two-point slope from the medians of the first and last five
    # readings in the window (robust to a few noisy readings).
    x1 = _med(xs[:5])
    y1 = _med(ys[:5])
    x2 = _med(xs[-5:])
    y2 = _med(ys[-5:])
    if x2 <= x1 or y2 <= y1:
        return onset
    slope = (y2 - y1) / (x2 - x1)
    if slope <= 0:
        return onset
    t_cross = x1 - (y1 - b0) / slope
    if t_cross < onset - w or t_cross > onset:
        return onset
    if t_cross < at[0]:
        return onset
    return t_cross


def solve(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    at, av = _floor_exclude(ts, vs)
    m = len(av)
    # Rule A: fewer than 15 active readings.
    if m < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # Median-filtered series (window 7) for the peak estimate.
    # A median filter (window 7) for the level estimate.  The peak
    # estimate uses a shorter window (3): a brief spike of only two
    # readings is averaged away by a window-7 filter when the sampling
    # is sparse, while a window-3 filter still kills a single glitch
    # (its median is the neighbouring baseline).
    vf = [_med(av[max(0, k - 3):k + 4]) for k in range(m)]
    vf3 = [_med(av[max(0, k - 1):k + 2]) for k in range(m)]

    # Departure scan: long window (cycles / operating levels averaged
    # out) and short window (brief spikes).  win_med[k] is the median of
    # av[k:k+W], so the ratio at split j compares win_med[j] (after)
    # with win_med[j-W] (before).
    triggers = set()
    for w, thr in ((20, 1.20), (5, 1.40)):
        if m < 2 * w + 1:
            continue
        wm = _sliding_medians(av, w)
        for j in range(w, m - w + 1):
            before = wm[j - w]
            after = wm[j]
            if before > 0 and after >= thr * before:
                triggers.add(j)
    trig = sorted(triggers)

    search_from = 0
    ti = 0
    while True:
        # Next trigger at or after search_from.
        j = None
        while ti < len(trig):
            if trig[ti] >= search_from:
                j = trig[ti]
                break
            ti += 1
        if j is None:
            break
        # Baseline: the median of the readings shortly before the
        # trigger (the most recent ones, so a drift is followed), taken
        # in a time window rather than by index so a gap cannot let
        # post-onset readings contaminate it.  A long enough window
        # (40 readings) that a daily/weekly cycle averages out.
        recent = [av[i] for i in range(len(av)) if at[i] < at[j] - 3.0]
        if len(recent) >= 6:
            b0 = _med(recent[-40:])
        else:
            b0 = _med(av[:max(j, 12)])
        if b0 <= 0:
            search_from = j + 1
            continue
        start = max(0, j - 10)
        # (a) first persistent crossing of 1.30x baseline.
        ka = _crossing(av, at, start, 1.30 * b0, b0)
        # (b) midpoint crossing between baseline and the end level, but
        # only when the end level is really above the baseline: for a
        # spike the end level is the recovered baseline, and a midpoint
        # near the baseline would fire on noise.
        cands = []
        if ka is not None:
            cands.append((_onset_time(at, ka), ka, 1.30 * b0))
        plateau_end = _med(av[-10:])
        mid_used = None
        if plateau_end >= 1.20 * b0:
            mid_used = 0.5 * (b0 + plateau_end)
            tb, kb = _midpoint_crossing(av, at, start, mid_used)
            if tb is not None:
                cands.append((tb, kb, mid_used))
        if not cands:
            search_from = j + 1
            continue
        # Try each candidate onset in time order: an early midpoint
        # crossing can be a noise excursion while the threshold crossing
        # right after it is the real change (and vice versa).
        rejected = []
        result = None
        for onset0, k0, thr_used in sorted(cands, key=lambda c: c[0]):
            label, plateau = _classify(at, av, vf, vf3, k0, b0)
            if label is None:
                # Not a real change: a transient or a return to an
                # earlier regime.  Try the next candidate.
                rejected.append(k0)
                continue
            # Refine the onset for the chosen shape.
            if label == "step_stable":
                pl = plateau if plateau is not None else plateau_end
                t_ref, k_ref = _midpoint_crossing(
                    av, at, max(0, k0 - 5), 0.5 * (b0 + pl))
                if t_ref is not None:
                    onset, k0 = t_ref, k_ref
                    label, plateau = _classify(at, av, vf, vf3, k0, b0)
                    if label is None:
                        rejected.append(k0)
                        continue
                else:
                    onset = onset0
            else:
                k_ref = _crossing(av, at, max(0, k0 - 5), 1.30 * b0, b0)
                if k_ref is not None:
                    onset = _onset_time(at, k_ref)
                    k0 = k_ref
                else:
                    onset = onset0
            # A return to baseline shortly after the first elevated
            # reading means this was an earlier excursion (an
            # operating-level switch or cycle peak), not the change
            # itself: reject it and keep searching.  The dip must be a
            # clear return, well below the threshold that triggered the
            # candidate.  (Not applied to a spike: decaying back to
            # baseline is what a spike does.)
            dip = []
            if label != "spike_recovery":
                dip = [av[i] for i in range(len(av))
                       if at[k0] <= at[i] <= at[k0] + 10.0
                       and av[i] < 0.80 * thr_used]
            if len(dip) >= 2:
                rejected.append(k0)
                continue
            # The elevation must hold right after the onset; otherwise
            # this was a transient and the search continues.
            p_peak = max(vf3[k0:]) if k0 < len(vf3) else max(av[k0:])
            if not _continuity(at, av, k0, onset, b0, label, p_peak):
                rejected.append(k0)
                continue
            # Confirmed-change gate.
            if not _confirmed(at, onset):
                pre = [t for t in at if t < onset]
                post = [i for i in range(m) if at[i] >= onset]
                pre_ok = len(pre) >= 6 and len(pre) >= 2 \
                    and (pre[-1] - pre[0]) >= 10.0
                post_ok = len(post) >= 7 and len(post) >= 2 \
                    and (at[post[-1]] - at[post[0]]) >= 14.0
                if not pre_ok and post_ok:
                    # Too little before the onset: an early (likely
                    # bogus) candidate, e.g. a noise crossing at the
                    # very start of the series.  Keep searching for a
                    # later change instead of calling it insufficient.
                    rejected.append(k0)
                    continue
                if not post_ok and (at[-1] - onset) >= 14.0:
                    # The post-onset readings do not span 14 days even
                    # though the series continues: the onset sits in a
                    # gap (or the post readings are too few for another
                    # reason).  A bogus candidate, keep looking.
                    rejected.append(k0)
                    continue
                if post and (at[-1] - onset) < 14.0:
                    # A departure at the very end that cannot be
                    # confirmed (rule C).
                    elev = [i for i in post if av[i] >= 1.30 * b0]
                    if len(elev) >= 2:
                        span_e = at[elev[-1]] - at[elev[0]]
                        sustained_end = av[post[-1]] >= 1.30 * b0
                        if span_e >= 2.0 or len(elev) >= 4 or sustained_end:
                            return "insufficient_data", None
                rejected.append(k0)
                continue
            # Clamp the onset into the input time range.  A slow rise
            # crosses a fixed threshold late, so extrapolate the trend
            # line back to the baseline for the reported onset.
            if label == "sustained_rise":
                onset = _extrapolate_onset(at, vf, k0, b0, onset)
            if onset < at[0]:
                onset = at[0]
            if onset > at[-1]:
                onset = at[-1]
            result = (label, onset)
            break
        if result is not None:
            return result
        search_from = max([j + 1] + [k + 1 for k in rejected])
        if search_from >= m:
            break

    # No confirmed change found.  Fallback: a slow, steady rise that the
    # window scans missed (end level far above the start level).
    k15 = max(4, m // 7)
    first_med = _med(av[:k15])
    last_med = _med(av[-k15:])
    if first_med > 0 and last_med >= 1.35 * first_med:
        k = 0
        while True:
            k = _crossing(av, at, k, 1.22 * first_med, first_med)
            if k is None:
                break
            onset = _onset_time(at, k)
            label, plateau = _classify(at, av, vf, vf3, k, first_med)
            if label is not None:
                p_peak = max(vf3[k:]) if k < len(vf3) else max(av[k:])
                if _continuity(at, av, k, onset, first_med, label, p_peak) \
                        and _confirmed(at, onset):
                    if label == "sustained_rise":
                        onset = _extrapolate_onset(at, vf, k, first_med, onset)
                    return label, onset
            k = k + 1
            if k >= m:
                break
    # A tail-only departure (rule C) that neither scan caught.
    if _tail_departure(at, av):
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    in_files = [nm for nm in names if nm.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for nm in in_files:
        stem = nm[:-3]
        label = "insufficient_data"
        onset = None
        try:
            with open(os.path.join(in_dir, nm), "r", encoding="utf-8") as f:
                data = json.load(f)
            ts = data["timestamps"]
            vs = data["values"]
            label, onset = solve(ts, vs)
        except Exception:
            label, onset = "insufficient_data", None
        if label not in LABELS:
            label, onset = "insufficient_data", None
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None or not isinstance(onset, (int, float)):
                label, onset = "insufficient_data", None
            else:
                onset = float(onset)
                if not math.isfinite(onset):
                    label, onset = "insufficient_data", None
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
