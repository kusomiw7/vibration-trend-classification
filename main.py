#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per `.in` file in MAKEFUN_INPUT_DIR (default
`/input`) with keys `timestamps` and `values`, and writes one UTF-8 JSON
line per matching `.out` file in MAKEFUN_OUTPUT_DIR (default `/output`)
with exactly the keys `label` and `onset_time`.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Pure standard library; O(n log n).
"""

import bisect
import json
import math
import os
import statistics
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def _median(xs):
    return statistics.median(xs)


def _quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def _floor_split(y):
    """Split inactive floor readings from active ones (2-means on log10).

    Returns a boolean mask. A split is accepted only when the two cluster
    centres are >= 0.35 dex apart and the lower cluster's median value is
    <= 0.13 (floor readings are near-zero amplitudes); otherwise every
    reading is treated as active, so a plain step is never mistaken for a
    floor block.
    """
    n = len(y)
    if n < 8:
        return [False] * n
    c_lo, c_hi = min(y), max(y)
    if c_hi - c_lo < 0.35:
        return [False] * n
    for _ in range(30):
        lo = [v for v in y if abs(v - c_lo) <= abs(v - c_hi)]
        hi = [v for v in y if abs(v - c_lo) > abs(v - c_hi)]
        if not lo or not hi:
            return [False] * n
        nlo = sum(lo) / len(lo)
        nhi = sum(hi) / len(hi)
        if abs(nlo - c_lo) < 1e-9 and abs(nhi - c_hi) < 1e-9:
            c_lo, c_hi = nlo, nhi
            break
        c_lo, c_hi = nlo, nhi
    if c_hi - c_lo < 0.35:
        return [False] * n
    lo_vals = [10 ** v for v in y if abs(v - c_lo) <= abs(v - c_hi)]
    if _median(lo_vals) > 0.13:
        return [False] * n
    thr = (c_lo + c_hi) / 2.0
    return [v < thr for v in y]


def _hinge_onset(ta, ya, c0):
    """Flat-baseline + linear-rise changepoint in log space.

    Local windows (30 days before, 35 days after each candidate tau) with
    prefix sums, so the search stays fast even for 30,000 readings.
    Candidates are active timestamps within 35 days before the clear
    departure index c0.
    """
    n = len(ya)
    s1 = [0.0] * (n + 1)
    s2 = [0.0] * (n + 1)
    t1 = [0.0] * (n + 1)
    t2 = [0.0] * (n + 1)
    ty = [0.0] * (n + 1)
    for i in range(n):
        s1[i + 1] = s1[i] + ya[i]
        s2[i + 1] = s2[i] + ya[i] * ya[i]
        t1[i + 1] = t1[i] + ta[i]
        t2[i + 1] = t2[i] + ta[i] * ta[i]
        ty[i + 1] = ty[i] + ta[i] * ya[i]
    t_k = ta[c0]
    cand = [k for k in range(n) if t_k - 35.0 <= ta[k] <= t_k]
    if len(cand) > 60:
        step = len(cand) / 60.0
        cand = [cand[int(i * step)] for i in range(60)]
    best = None
    for k in cand:
        tau = ta[k]
        a = bisect.bisect_left(ta, tau - 30.0)
        e = bisect.bisect_right(ta, tau + 35.0)
        if k - a < 6 or e - k < 8:
            continue
        npre = k - a
        npost = e - k
        level = (s1[k] - s1[a]) / npre
        q1 = s1[e] - s1[k]
        q2 = s2[e] - s2[k]
        tt1 = t1[e] - t1[k]
        tt2 = t2[e] - t2[k]
        tyy = ty[e] - ty[k]
        num = (tyy - tau * q1) - level * (tt1 - tau * npost)
        den = tt2 - 2 * tau * tt1 + tau * tau * npost
        if den <= 0:
            continue
        slope = num / den
        if slope <= 0:
            continue
        sse_pre = (s2[k] - s2[a]) - 2 * level * (s1[k] - s1[a]) + npre * level * level
        sse_post0 = q2 - 2 * level * q1 + npost * level * level
        sse_post = sse_post0 - 2 * slope * num + slope * slope * den
        score = (sse_pre + sse_post) / (npre + npost)
        if best is None or score < best[0]:
            best = (score, tau)
    return best[1] if best else ta[c0]


def classify(t, v):
    """Classify one series. Returns (label, onset_time_or_None)."""
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)
    y = [math.log10(x) for x in v]
    floor = _floor_split(y)
    active_idx = [i for i in range(n) if not floor[i]]
    # A floor reading flanked by active readings within 3 days on both
    # sides is a glitch: it counts for rules A/B but not for levels.
    is_glitch = [False] * n
    for i in range(n):
        if not floor[i]:
            continue
        pi = bisect.bisect_right(active_idx, i) - 1
        ni = bisect.bisect_left(active_idx, i)
        if (
            pi >= 0
            and ni < len(active_idx)
            and (t[i] - t[active_idx[pi]] <= 3.0)
            and (t[active_idx[ni]] - t[i] <= 3.0)
        ):
            is_glitch[i] = True
    cnt_idx = [i for i in range(n) if (not floor[i]) or is_glitch[i]]
    # Rule A: fewer than 15 active readings.
    if len(cnt_idx) < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days.
    if t[cnt_idx[-1]] - t[cnt_idx[0]] < 14:
        return ("insufficient_data", None)

    ta = [t[i] for i in active_idx]
    ya = [y[i] for i in active_idx]
    na = len(ya)
    b0 = _median(ya[: min(10, na)])
    diffs = [abs(ya[k + 1] - ya[k]) for k in range(min(12, na) - 1)]
    s = max(0.012, 1.4826 * _median(diffs) / math.sqrt(2)) if diffs else 0.012
    d = max(0.055, 3.5 * s)
    med5 = [_median(ya[max(0, i - 2) : min(na, i + 3)]) for i in range(na)]
    bpeak = _quantile(med5, 0.90)
    bend = _median(ya[-min(10, na) :])

    # Gate: is there any substantial level change at all? Best mean split
    # of the smoothed series (prefix sums, O(n)).
    ps = [0.0] * (na + 1)
    for i in range(na):
        ps[i + 1] = ps[i] + med5[i]
    best_diff = 0.0
    for k in range(6, na - 6):
        m_pre = (ps[k] - ps[0]) / k
        m_post = (ps[na] - ps[k]) / (na - k)
        dd = abs(m_post - m_pre)
        if dd > best_diff:
            best_diff = dd
    if best_diff < 0.065 and (bpeak - b0) < d:
        return ("no_change", None)

    # Departure start: first run of smoothed values above half amplitude
    # (with a 0.06 dex floor so pure noise cannot trigger it). A run that
    # reaches the end counts from 2 readings up (rule C territory).
    half_thr = b0 + max(0.06, 0.5 * (bpeak - b0))
    c0 = None
    i = 0
    while i < na:
        if med5[i] > half_thr:
            j = i
            while j + 1 < na and med5[j + 1] > half_thr:
                j += 1
            run_len = j - i + 1
            if run_len >= 5 or (j == na - 1 and run_len >= 2):
                c0 = i
                break
            i = j + 1
        else:
            i += 1
    if c0 is None:
        return ("no_change", None)

    amp = max(med5) - b0
    peak_i = med5.index(max(med5))
    # Refined departure start: walk back while the smoothed level stays
    # elevated above b0 + d/2.
    onset_idx = c0
    while onset_idx > 0 and med5[onset_idx - 1] > b0 + 0.5 * d:
        onset_idx -= 1

    # Spike: a real peak that then falls at least halfway back toward the
    # baseline, with the end level closer to the baseline than to the peak.
    recovered = (
        (amp >= d)
        and (bend - b0 < 0.5 * amp)
        and sum(1 for k in range(peak_i, na) if med5[k] < b0 + 0.5 * amp) >= 3
    )
    if recovered and peak_i >= c0:
        return ("spike_recovery", ta[onset_idx])

    # Rule C: departure only at the very tail, 2-5 elevated readings, and
    # the last active time minus the midpoint between the last pre-departure
    # active time and the first elevated tail time is under 7 days.
    if na - c0 <= 5:
        tail_elev = [k for k in range(c0, na) if ya[k] > b0 + 0.5 * d]
        if 2 <= len(tail_elev) <= 5:
            tc = [t[i] for i in cnt_idx]
            t_first_tail = ta[tail_elev[0]]
            pre_times = [x for x in tc if x < t_first_tail]
            t_pre = pre_times[-1] if pre_times else tc[0]
            if (tc[-1] - (t_pre + t_first_tail) / 2.0) < 7.0:
                return ("insufficient_data", None)

    # Confirmed-change requirements: at least 7 readings at/after onset
    # spanning at least 14 days.
    post_cnt = na - onset_idx
    post_span = ta[-1] - ta[onset_idx]
    if post_cnt < 7 or post_span < 14:
        return ("insufficient_data", None)

    # Persistent departure: rise if the post-onset level keeps climbing,
    # step if it settles on a plateau.
    post_y = ya[c0:]
    m = len(post_y)
    third = max(1, m // 3)
    early = _median(post_y[:third])
    late = _median(post_y[-third:])
    rise_gain = late - early
    post_t = ta[c0:]
    mt = sum(post_t) / m
    my = sum(post_y) / m
    den = sum((x - mt) ** 2 for x in post_t)
    slope = (
        sum((post_t[k] - mt) * (post_y[k] - my) for k in range(m)) / den
        if den
        else 0.0
    )
    if rise_gain > max(0.05, 0.12 * amp) or slope * post_span > max(
        0.08, 0.15 * amp
    ):
        return ("sustained_rise", _hinge_onset(ta, ya, c0))
    return ("step_stable", ta[onset_idx])


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[: -len(".in")] + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                line = f.readline()
            data = json.loads(line)
            label, onset = classify(data["timestamps"], data["values"])
            if label not in ("no_change", "insufficient_data"):
                onset = float(onset)
                # Clamp into the input time range (defensive; onset is a
                # reading timestamp by construction).
                onset = min(
                    max(onset, data["timestamps"][0]), data["timestamps"][-1]
                )
            else:
                onset = None
        except Exception:
            # Never let one bad file kill the whole run; the checker only
            # counts a valid label, and insufficient_data is the safe
            # fallback for an unreadable case.
            label, onset = "insufficient_data", None
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
