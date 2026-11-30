#!/usr/bin/env python3
"""Vibration trend classification and onset estimation, v4.
Keeps the v3 classifier and JSON I/O; adds (a) plateau truncation in
_global_hinge, (b) shape-aware onset (quadratic-hinge / double-hinge
fits with BIC selection), (c) a quantile shoulder guard, and (d) label
confirmation on the uncorrected hinge onset (the refined onset must
not change the label, only its value). Standard library only.
"""
import bisect
import json
import math
import os
import statistics
import sys
LABELS=("sustained_rise","step_stable","spike_recovery","no_change","insufficient_data")
def _median(xs):
    return statistics.median(xs)
def _quantile(xs,q):
    s=sorted(xs)
    if not s:return 0.0
    pos=q*(len(s)-1);lo=int(math.floor(pos));hi=int(math.ceil(pos))
    if lo==hi:return s[lo]
    return s[lo]*(hi-pos)+s[hi]*(pos-lo)
def _floor_split(y):
    n=len(y)
    if n<8:return [False]*n
    c_lo,c_hi=min(y),max(y)
    if c_hi-c_lo<0.35:return [False]*n
    for _ in range(30):
        lo=[v for v in y if abs(v-c_lo)<=abs(v-c_hi)]
        hi=[v for v in y if abs(v-c_lo)>abs(v-c_hi)]
        if not lo or not hi:return [False]*n
        nlo=sum(lo)/len(lo);nhi=sum(hi)/len(hi)
        if abs(nlo-c_lo)<1e-9 and abs(nhi-c_hi)<1e-9:
            c_lo,c_hi=nlo,nhi;break
        c_lo,c_hi=nlo,nhi
    if c_hi-c_lo<0.35:return [False]*n
    lo_vals=[10**v for v in y if abs(v-c_lo)<=abs(v-c_hi)]
    if _median(lo_vals)>0.13:return [False]*n
    thr=(c_lo+c_hi)/2.0
    return [v<thr for v in y]
def _hinge_onset(ta,ya,c0):
    n=len(ya)
    s1=[0.0]*(n+1);s2=[0.0]*(n+1);t1=[0.0]*(n+1);t2=[0.0]*(n+1);ty=[0.0]*(n+1)
    for i in range(n):
        s1[i+1]=s1[i]+ya[i];s2[i+1]=s2[i]+ya[i]*ya[i];t1[i+1]=t1[i]+ta[i];t2[i+1]=t2[i]+ta[i]*ta[i];ty[i+1]=ty[i]+ta[i]*ya[i]
    t_k=ta[c0];cand=[k for k in range(n) if t_k-35.0<=ta[k]<=t_k]
    if len(cand)>60:
        step=len(cand)/60.0;cand=[cand[int(i*step)] for i in range(60)]
    best=None
    for k in cand:
        tau=ta[k];a=bisect.bisect_left(ta,tau-30.0);e=bisect.bisect_right(ta,tau+35.0)
        if k-a<6 or e-k<8:continue
        npre=k-a;npost=e-k;level=(s1[k]-s1[a])/npre
        q1=s1[e]-s1[k];q2=s2[e]-s2[k];tt1=t1[e]-t1[k];tt2=t2[e]-t2[k];tyy=ty[e]-ty[k]
        num=(tyy-tau*q1)-level*(tt1-tau*npost);den=tt2-2*tau*tt1+tau*tau*npost
        if den<=0:continue
        slope=num/den
        if slope<=0:continue
        sse_pre=(s2[k]-s2[a])-2*level*(s1[k]-s1[a])+npre*level*level
        sse_post0=q2-2*level*q1+npost*level*level
        sse_post=sse_post0-2*slope*num+slope*slope*den
        score=(sse_pre+sse_post)/(npre+npost)
        if best is None or score<best[0]:best=(score,tau)
    return best[1] if best else ta[c0]
def _trunc_end(ya, c0):
    """End index (exclusive) of the plateau-truncated fit domain.

    The hinge model (flat + one slope) has no plateau term, so a flat
    top after the rise drags the fitted slope down and pushes the
    onset early (~13 d median on plain linear rises). Fit only up to
    the first index past 90% of peak (+6 points of margin). Returns
    len(ya) when no truncation applies (truncated length must stay
    > 15 and c0 must be inside it).
    """
    n = len(ya)
    peak = max(ya)
    base0 = _median(ya[:min(10, n)])
    thr90 = base0 + 0.9 * (peak - base0)
    end = n
    for i in range(n):
        if ya[i] >= thr90:
            end = min(n, i + 6)
            break
    if end > 15 and c0 < end:
        return end
    return n


def _solven(m, r):
    """Solve a small (3x3 or 4x4) linear system by Gaussian elimination
    with partial pivoting. Returns None when (near-)singular."""
    n = len(r)
    a = [m[i][:] + [r[i]] for i in range(n)]
    for col in range(n):
        piv = col
        for i in range(col + 1, n):
            if abs(a[i][col]) > abs(a[piv][col]):
                piv = i
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        pv = a[col][col]
        for i in range(col + 1, n):
            f = a[i][col] / pv
            if f:
                for j in range(col, n + 1):
                    a[i][j] -= f * a[col][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = a[i][n]
        for j in range(i + 1, n):
            s -= a[i][j] * x[j]
        x[i] = s / a[i][i]
    return x


BIC_MARGIN = 30.0
_SHAPE_GRID_Q = 60
_SHAPE_GRID_D = 30
# Diagnostics of the last _shape_onset call (decision audit only;
# never affects classification). Keys: src, bic_gain, t1, t2, s1,
# jump, flat, step_fired, s_tr, s_gain (v6 P5: best step+hinge
# rise-start and its BIC gain over linear, even when the S model
# does not win -- the P5 second opinion reads these).
_LAST_SHAPE = {}


def _cont_kink_ok(tn, yn, tr, d):
    """True when tr is a continuous kink (slope change, no level
    jump) followed by a sustained climb. Guards shape onsets
    against staircase steps, which jump at tr and then flatten."""
    j0 = bisect.bisect_left(tn, tr - 2.0)
    j1 = bisect.bisect_left(tn, tr)
    j2 = bisect.bisect_right(tn, tr + 2.0)
    j3 = bisect.bisect_right(tn, tr + 5.0)
    j4 = bisect.bisect_left(tn, tr + 15.0)
    j5 = bisect.bisect_left(tn, min(tr + 30.0, tn[-1]))
    pre_r = yn[j0:j1]; post_r = yn[j1:j2]
    early = yn[j1:j3]; late = yn[j4:j5]
    if not pre_r or not post_r or len(late) < 2:
        return False
    jump_r = _median(post_r) - _median(pre_r)
    climb = _median(late) - _median(early)
    return (jump_r < max(0.06, 0.6 * d)
            and climb >= max(0.04, 0.5 * d))


# --- v6 P5: short-shoulder second opinion (independent switch) ---
# When the primary onset is a shoulder step (or pre-shoulder noise),
# the step+hinge model often recovers the true rise start but its
# BIC gain is below BIC_MARGIN, so it never wins. P5 lets it override
# the primary onset only when: its rise start is > _P5_MIN_SHIFT days
# later, its BIC gain clears _P5_MIN_GAIN, and it is a continuous
# kink (not itself a step). It only ever moves the onset LATER.
_P5_ENABLED = False
_P5_MIN_GAIN = 10.0
_P5_MIN_SHIFT = 4.0


# --- v6: module-level shape fits (refactored out of _shape_onset so the
# P2 blocked-CV gate can refit the same families on training folds).
# A PS dict holds u in [0,1] over the fit domain plus prefix sums of u
# powers and y. Each _fit_*_ps returns (sse, kind, params) or None;
# params carry everything _predict needs. Behaviour is identical to
# the v4 inner functions (same normal equations, same guards).
def _ps_build(u, y):
    n = len(y)
    pu = [0.0] * (n + 1); pu2 = [0.0] * (n + 1)
    pu3 = [0.0] * (n + 1); pu4 = [0.0] * (n + 1)
    pu5 = [0.0] * (n + 1); pu6 = [0.0] * (n + 1)
    py = [0.0] * (n + 1); puy = [0.0] * (n + 1)
    pu2y = [0.0] * (n + 1); pu3y = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    for i in range(n):
        ui = u[i]; yi = y[i]
        u2 = ui * ui; u3 = u2 * ui; u4 = u3 * ui; u5 = u4 * ui
        pu[i + 1] = pu[i] + ui; pu2[i + 1] = pu2[i] + u2
        pu3[i + 1] = pu3[i] + u3; pu4[i + 1] = pu4[i] + u4
        pu5[i + 1] = pu5[i] + u5; pu6[i + 1] = pu6[i] + u5 * ui
        py[i + 1] = py[i] + yi; puy[i + 1] = puy[i] + ui * yi
        pu2y[i + 1] = pu2y[i] + u2 * yi
        pu3y[i + 1] = pu3y[i] + u3 * yi; py2[i + 1] = py2[i] + yi * yi
    return {"u": u, "y": y, "n": n, "pu": pu, "pu2": pu2, "pu3": pu3,
            "pu4": pu4, "pu5": pu5, "pu6": pu6, "py": py, "puy": puy,
            "pu2y": pu2y, "pu3y": pu3y, "py2": py2}


def _ps_post(ps, j):
    n = ps["n"]
    return (n - j, ps["pu"][n] - ps["pu"][j], ps["pu2"][n] - ps["pu2"][j],
            ps["pu3"][n] - ps["pu3"][j], ps["pu4"][n] - ps["pu4"][j],
            ps["py"][n] - ps["py"][j], ps["puy"][n] - ps["puy"][j],
            ps["pu2y"][n] - ps["pu2y"][j])


def _fit_quad_ps(ps, tau_u, gain_thr):
    """y = b + s1*h + s2*h^2, h = max(0, u-tau)."""
    n = ps["n"]
    u = ps["u"]
    j = bisect.bisect_right(u, tau_u)
    m, su, su2, su3, su4, _sy, suy, su2y = _ps_post(ps, j)
    if m < 8:
        return None
    t = tau_u
    sh = su - t * m
    sh2 = su2 - 2 * t * su + t * t * m
    sh3 = su3 - 3 * t * su2 + 3 * t * t * su - t ** 3 * m
    sh4 = su4 - 4 * t * su3 + 6 * t * t * su2 - 4 * t ** 3 * su \
        + t ** 4 * m
    shy = suy - t * _sy
    sh2y = su2y - 2 * t * suy + t * t * _sy
    beta = _solven([[n, sh, sh2], [sh, sh2, sh3], [sh2, sh3, sh4]],
                   [ps["py"][n], shy, sh2y])
    if beta is None:
        return None
    s1, s2 = beta[1], beta[2]
    h_end = 1.0 - t
    if s1 < 0 or s1 + 2 * s2 * h_end < 0:
        return None
    if s1 * h_end + s2 * h_end * h_end < gain_thr:
        return None
    sse = ps["py2"][n] - (beta[0] * ps["py"][n] + beta[1] * shy
                          + beta[2] * sh2y)
    if sse < 1e-12:
        sse = 1e-12
    return (sse, "quad", (beta[0], s1, s2, t))


def _fit_double_ps(ps, t1_u, t2_u, gain_thr):
    """y = b + s1*max(0, u-t1) + s2*max(0, u-t2)."""
    n = ps["n"]
    u = ps["u"]
    j1 = bisect.bisect_right(u, t1_u)
    j2 = bisect.bisect_right(u, t2_u)
    m1, su1, su2_1, _a, _b, sy1, suy1, _c = _ps_post(ps, j1)
    m2, su2, su2_2, _d, _e, sy2, suy2, _f = _ps_post(ps, j2)
    if m2 < 8:
        return None
    t1, t2 = t1_u, t2_u
    sh1 = su1 - t1 * m1
    sh1_2 = su2_1 - 2 * t1 * su1 + t1 * t1 * m1
    sh2 = su2 - t2 * m2
    sh2_2 = su2_2 - 2 * t2 * su2 + t2 * t2 * m2
    sh1h2 = su2_2 - (t1 + t2) * su2 + t1 * t2 * m2
    sh1y = suy1 - t1 * sy1
    sh2y = suy2 - t2 * sy2
    beta = _solven([[n, sh1, sh2], [sh1, sh1_2, sh1h2],
                    [sh2, sh1h2, sh2_2]],
                   [ps["py"][n], sh1y, sh2y])
    if beta is None:
        return None
    s1, s2 = beta[1], beta[2]
    if s1 < 0 or s1 + s2 < 0:
        return None
    if s1 * (1.0 - t1) + s2 * (1.0 - t2) < gain_thr:
        return None
    sse = ps["py2"][n] - (beta[0] * ps["py"][n] + beta[1] * sh1y
                          + beta[2] * sh2y)
    if sse < 1e-12:
        sse = 1e-12
    return (sse, "double", (beta[0], s1, s2, t1, t2))


def _fit_cubic_ps(ps, tau_u, gain_thr):
    """y = b + s1*h + s2*h^2 + s3*h^3, h = max(0, u-tau)."""
    n = ps["n"]
    u = ps["u"]
    j = bisect.bisect_right(u, tau_u)
    m = n - j
    if m < 10:
        return None
    su = ps["pu"][n] - ps["pu"][j]; su2 = ps["pu2"][n] - ps["pu2"][j]
    su3 = ps["pu3"][n] - ps["pu3"][j]; su4 = ps["pu4"][n] - ps["pu4"][j]
    su5 = ps["pu5"][n] - ps["pu5"][j]; su6 = ps["pu6"][n] - ps["pu6"][j]
    sy = ps["py"][n] - ps["py"][j]; suy = ps["puy"][n] - ps["puy"][j]
    su2y = ps["pu2y"][n] - ps["pu2y"][j]
    su3y = ps["pu3y"][n] - ps["pu3y"][j]
    t = tau_u
    nt = -t
    tp = [1.0, nt, nt * nt, nt ** 3, nt ** 4, nt ** 5, nt ** 6]
    S = [m, su, su2, su3, su4, su5, su6]
    SY = [sy, suy, su2y, su3y]
    Sh = [0.0] * 7
    for k in range(7):
        s = 0.0
        for jj in range(k + 1):
            s += math.comb(k, jj) * tp[k - jj] * S[jj]
        Sh[k] = s
    Shy = [0.0] * 4
    for k in range(4):
        s = 0.0
        for jj in range(k + 1):
            s += math.comb(k, jj) * tp[k - jj] * SY[jj]
        Shy[k] = s
    beta = _solven([[n, Sh[1], Sh[2], Sh[3]],
                    [Sh[1], Sh[2], Sh[3], Sh[4]],
                    [Sh[2], Sh[3], Sh[4], Sh[5]],
                    [Sh[3], Sh[4], Sh[5], Sh[6]]],
                   [ps["py"][n], Shy[1], Shy[2], Shy[3]])
    if beta is None:
        return None
    s1, s2, s3 = beta[1], beta[2], beta[3]
    h_end = 1.0 - t
    for hh in (0.0, 0.5 * h_end, h_end):
        if s1 + 2 * s2 * hh + 3 * s3 * hh * hh < 0:
            return None
    if s3 != 0:
        hv = -s2 / (3 * s3)
        if 0.0 < hv < h_end and \
                s1 + 2 * s2 * hv + 3 * s3 * hv * hv < 0:
            return None
    if s1 * h_end + s2 * h_end * h_end + s3 * h_end ** 3 < gain_thr:
        return None
    sse = ps["py2"][n] - (beta[0] * ps["py"][n] + beta[1] * Shy[1]
                          + beta[2] * Shy[2] + beta[3] * Shy[3])
    if sse < 1e-12:
        sse = 1e-12
    return (sse, "cubic", (beta[0], s1, s2, s3, t))


def _fit_step_ps(ps, ts_u, tr_u, gain_thr, d):
    """y = b + h*1[u>=ts] + s*max(0, u-tr) (shoulder + rise)."""
    n = ps["n"]
    u = ps["u"]
    j_s = bisect.bisect_right(u, ts_u)
    j_r = bisect.bisect_right(u, tr_u)
    n_s = n - j_s
    if n_s < 3:
        return None
    m_r, su_r, su2_r, _a, _b, sy_r, suy_r, _c = _ps_post(ps, j_r)
    if m_r < 8:
        return None
    t = tr_u
    sh = su_r - t * m_r
    sh2 = su2_r - 2 * t * su_r + t * t * m_r
    shy = suy_r - t * sy_r
    sy_s = ps["py"][n] - ps["py"][j_s]
    beta = _solven([[n, n_s, sh], [n_s, n_s, sh], [sh, sh, sh2]],
                   [ps["py"][n], sy_s, shy])
    if beta is None:
        return None
    h, s = beta[1], beta[2]
    if h < max(0.06, 0.6 * d) or s < 0:
        return None
    if s * (1.0 - t) < gain_thr:
        return None
    sse = ps["py2"][n] - (beta[0] * ps["py"][n] + beta[1] * sy_s
                          + beta[2] * shy)
    if sse < 1e-12:
        sse = 1e-12
    return (sse, "step-hinge", (beta[0], h, s, ts_u, tr_u))


# --- v6 P3: power / exponential hinge (soft-anchored baseline) ---
# y = b + A*f(t, tau), f a power or exponential basis normalised so
# f = 0 at tau and f = 1 at the domain end:
#   power: f = ((u-tau)/(1-tau))^p,  p in POWER_GRID
#   exp:   f = expm1(k*(u-tau)/(1-tau))/expm1(k),  k in EXP_GRID
# The intercept is soft-anchored to the stable baseline estimate b0
# (it must not float freely per candidate onset): the fit minimises
# J = SSE + lam*(b - b0)^2 with lam = min(30, baseline_count), the
# number of points before tau. BIC uses J with k = 4 parameters.
# Onset-profile guard: when the J profile over tau is wide (several
# candidate onsets >8 days apart within 6 BIC points), the onset is
# not identifiable from the data, so a marginal BIC advantage is not
# enough to move it -- a wide profile needs gain > 2*BIC_MARGIN.
# Performance: the grid search runs on <= _P3_BINS equal-time bin
# summaries; only the top few candidates are refined on raw data.
# v6: p > 2.0 dropped (measured, see NOTES.md): a power law with
# a flat start cannot identify its own onset -- the fit pushes
# tau up to 38 days early while fitting the steep part well
# (b2: power-p3 onset median -18 d, 1/50 within +-4 d, while
# exp-k3 recovers +4 d). p <= 2.0 keeps the onset identified.
POWER_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
EXP_GRID = (0.5, 1.0, 2.0, 3.0, 4.0)
_P3_BINS = 96
_P3_TAU_GRID = 24
_P3_REFINE_TOP = 3
_P3_PROFILE_MAX_WIDTH = 8.0
_P3_PROFILE_BIC = 6.0
_P3_PROFILE_GAIN_MULT = 2.0
# Nesting preference: a P3 candidate within this many BIC points of
# the best family is preferred when it clears BIC_MARGIN on its own
# (the unconstrained family's advantage is likely noise-fitting).
_P3_NEST_MARGIN = 24.0


def _bin_series(u, y, max_bins):
    """Equal-time bin summaries: (u_mean, y_mean, weight) per bin."""
    n = len(y)
    if n <= max_bins:
        return list(u), list(y), [1.0] * n
    u0, u1 = u[0], u[-1]
    span = u1 - u0
    if span <= 0:
        return list(u), list(y), [1.0] * n
    nb = min(max_bins, n)
    sums_u = [0.0] * nb
    sums_y = [0.0] * nb
    cnts = [0] * nb
    for ui, yi in zip(u, y):
        b = int((ui - u0) / span * nb)
        if b >= nb:
            b = nb - 1
        sums_u[b] += ui
        sums_y[b] += yi
        cnts[b] += 1
    ub, yb, wb = [], [], []
    for b in range(nb):
        if cnts[b] > 0:
            ub.append(sums_u[b] / cnts[b])
            yb.append(sums_y[b] / cnts[b])
            wb.append(float(cnts[b]))
    return ub, yb, wb


def _powexp_basis(u_val, tau_u, shape, par):
    if u_val <= tau_u:
        return 0.0
    uu = (u_val - tau_u) / (1.0 - tau_u)
    if shape == "power":
        return uu ** par
    return math.expm1(par * uu) / math.expm1(par)


def _fit_powexp(u, y, w, tau_u, shape, par, gain_thr, b0_hat, lam):
    """Soft-anchored fit of y = b + A*f(u; tau, par).
    Returns (J, kind, params) or None. J = SSE + lam*(b-b0_hat)^2."""
    n = len(y)
    if n < 8 or tau_u >= 1.0:
        return None
    s0 = s1 = s2 = sy = sfy = syy = 0.0
    for ui, yi, wi in zip(u, y, w):
        f = _powexp_basis(ui, tau_u, shape, par)
        s0 += wi
        s1 += wi * f
        s2 += wi * f * f
        sy += wi * yi
        sfy += wi * f * yi
        syy += wi * yi * yi
    beta = _solven([[s0 + lam, s1], [s1, s2]],
                   [sy + lam * b0_hat, sfy])
    if beta is None:
        return None
    b, a = beta[0], beta[1]
    if a < 0:
        return None
    if a < gain_thr:
        return None
    sse = (syy - 2.0 * b * sy - 2.0 * a * sfy + b * b * s0
           + 2.0 * b * a * s1 + a * a * s2)
    if sse < 0.0:
        sse = 0.0
    j = sse + lam * (b - b0_hat) ** 2
    if j < 1e-12:
        j = 1e-12
    return (j, shape, (b, a, tau_u, par))


def _p3_search(u, y, cand_u, gain_thr, b0):
    """Grid-search power/exp hinges on binned summaries, refine the
    best few on raw data. Returns (best_power, best_exp), each
    (J, kind, params) or None. cand_u: candidate onset u values."""
    n = len(y)
    ub, yb, wb = _bin_series(u, y, _P3_BINS)
    # lam per tau from the raw pre-onset point count
    results = {"power": [], "exp": []}
    for tau_u in cand_u:
        lam = min(30, bisect.bisect_left(u, tau_u))
        if lam < 3:
            continue
        for p in POWER_GRID:
            r = _fit_powexp(ub, yb, wb, tau_u, "power", p, gain_thr,
                            b0, lam)
            if r is not None:
                results["power"].append(r)
        for k in EXP_GRID:
            r = _fit_powexp(ub, yb, wb, tau_u, "exp", k, gain_thr,
                            b0, lam)
            if r is not None:
                results["exp"].append(r)
    best = {}
    for kind in ("power", "exp"):
        cands = sorted(results[kind], key=lambda r: r[0])
        cands = cands[:_P3_REFINE_TOP]
        refined = None
        for r in cands:
            _j, _k, (b, a, tau_u, par) = r
            lam = min(30, bisect.bisect_left(u, tau_u))
            rr = _fit_powexp(u, y, [1.0] * n, tau_u, kind, par,
                             gain_thr, b0, lam)
            if rr is not None and (refined is None
                                   or rr[0] < refined[0]):
                refined = rr
        best[kind] = refined
    return best["power"], best["exp"]


def _p3_profile_width(u, y, tau_u, shape, par, gain_thr, b0, j_min):
    """Width (days, in the caller's time units this is u-span scaled
    by the caller) of the tau range whose J is within _P3_PROFILE_BIC
    BIC points of the best J for this (shape, par). The caller passes
    u already scaled to [0,1] and converts the width with the domain
    span. Returns the width in u units."""
    n = len(y)
    # coarse tau scan over the domain (stride to ~40 points)
    idx = list(range(6, max(7, n - 7)))
    if len(idx) > 40:
        st = len(idx) / 40.0
        idx = [idx[int(i * st)] for i in range(40)]
    thresh = j_min * math.exp(_P3_PROFILE_BIC / max(1, n))
    good = []
    for k in idx:
        tu = u[k]
        lam = min(30, bisect.bisect_left(u, tu))
        if lam < 3:
            continue
        r = _fit_powexp(u, y, [1.0] * n, tu, shape, par, gain_thr,
                        b0, lam)
        if r is not None and r[0] <= thresh:
            good.append(tu)
    if not good:
        return 0.0
    return max(good) - min(good)


def _shape_onset(tn, yn, c0, hinge, b0, d):
    """Fit quadratic-hinge, cubic-hinge, double-hinge and step+hinge
    shape models on the (plateau-truncated) smoothed series; pick by
    BIC.

    With u = time scaled to [0, 1] over the domain:
      L: y = b + s*max(0, u-tau)                 (the linear hinge)
      Q: y = b + s1*h + s2*h^2, h = max(0, u-tau)
      C: y = b + s1*h + s2*h^2 + s3*h^3 (strongly convex/concave)
      D: y = b + s1*max(0, u-t1) + s2*max(0, u-t2)
      S: y = b + h*1[u>=ts] + s*max(0, u-tr)     (shoulder + rise)
    All fits use prefix sums of u powers (O(1) per candidate) and a
    small linear solve. Returns (onset_time, source, bic_gain) with
    source in 'quad' / 'cubic' / 'double' / 'double-step' /
    'step-hinge' / 'power' / 'exp' when that model beats L by
    BIC_MARGIN, else (None, 'linear', bic_gain). A D win whose first
    kink is a level jump followed by a flat segment is a step
    followed by a rise: the onset is the second kink ('double-step').
    v6 P3 adds power and exponential hinges (soft-anchored baseline,
    searched on binned summaries, refined on raw data); a winning P3
    family is subject to the onset-profile guard (a wide profile
    needs gain > 2*BIC_MARGIN, else the candidate is dropped)."""
    _LAST_SHAPE["s_tr"] = None
    _LAST_SHAPE["s_gain"] = 0.0
    n = len(yn)
    if n < 20 or c0 < 6 or hinge is None:
        return (None, "linear", 0.0)
    span = tn[-1] - tn[0]
    if span <= 0:
        return (None, "linear", 0.0)
    u = [(x - tn[0]) / span for x in tn]
    ps = _ps_build(u, yn)
    mean = ps["py"][n] / n
    null = ps["py2"][n] - n * mean * mean
    if null <= 1e-12:
        return (None, "linear", 0.0)
    sse_l = hinge[1] * null
    if sse_l <= 0:
        return (None, "linear", 0.0)
    bic_l = n * math.log(sse_l / n) + 3.0 * math.log(n)
    gain_thr = max(0.05, d)
    cand = [k for k in range(6, min(c0 + 4, n - 7))]
    if not cand:
        return (None, "linear", 0.0)
    if len(cand) > _SHAPE_GRID_Q:
        step = len(cand) / float(_SHAPE_GRID_Q)
        cand = [cand[int(i * step)] for i in range(_SHAPE_GRID_Q)]

    def _cont_kink_ok_local(tr):
        return _cont_kink_ok(tn, yn, tr, d)

    best_q = None
    for k in cand:
        r = _fit_quad_ps(ps, u[k], gain_thr)
        if r is not None and (best_q is None or r[0] < best_q[0]):
            best_q = (r[0], tn[k])
    best_c = None
    for k in cand:
        r = _fit_cubic_ps(ps, u[k], gain_thr)
        if r is not None and (best_c is None or r[0] < best_c[0]):
            best_c = (r[0], tn[k])
    dcand = cand
    if len(dcand) > _SHAPE_GRID_D:
        step = len(dcand) / float(_SHAPE_GRID_D)
        dcand = [dcand[int(i * step)] for i in range(_SHAPE_GRID_D)]
    best_d = None
    for i1, k1 in enumerate(dcand):
        for k2 in dcand[i1 + 1:]:
            if tn[k2] - tn[k1] < 5.0:
                continue
            r = _fit_double_ps(ps, u[k1], u[k2], gain_thr)
            if r is not None and (best_d is None or r[0] < best_d[0]):
                best_d = (r[0], k1, k2, r[2][1])
    best_s = None
    for i_s, k_s in enumerate(dcand):
        for k_r in dcand[i_s + 1:]:
            if tn[k_r] - tn[k_s] < 3.0:
                continue
            r = _fit_step_ps(ps, u[k_s], u[k_r], gain_thr, d)
            if r is not None and (best_s is None or r[0] < best_s[0]):
                best_s = (r[0], tn[k_s], tn[k_r])
    # v6 P5: record the best step+hinge rise-start and its BIC gain
    # for the second opinion in _rise_onset, even when the S model
    # does not win (gain below BIC_MARGIN) or its tr fails the
    # continuous-kink check (the P5 override re-checks it itself).
    _LAST_SHAPE["s_tr"] = best_s[2] if best_s is not None else None
    _LAST_SHAPE["s_gain"] = (bic_l - (n * math.log(best_s[0] / n)
                                      + 5.0 * math.log(n))
                             if best_s is not None else 0.0)
    _LAST_SHAPE["s_ts"] = best_s[1] if best_s is not None else None
    if best_s is not None and not _cont_kink_ok_local(best_s[2]):
        # A staircase's second step fails the continuous-kink check
        # (it jumps at tr and then flattens); a genuine shoulder+rise
        # passes it.
        best_s = None
    # v6 P3: power / exponential hinges (soft-anchored baseline).
    # Searched on binned summaries, refined on raw data; each family
    # competes by BIC (k = 4) against the linear hinge.
    pcand = cand
    if len(pcand) > _P3_TAU_GRID:
        step = len(pcand) / float(_P3_TAU_GRID)
        pcand = [pcand[int(i * step)] for i in range(_P3_TAU_GRID)]
    p3p, p3e = _p3_search(u, yn, [u[k] for k in pcand], gain_thr, b0)
    cands = []
    if best_q is not None:
        cands.append((n * math.log(best_q[0] / n) + 4.0 * math.log(n),
                      "quad", best_q))
    if best_c is not None:
        cands.append((n * math.log(best_c[0] / n) + 5.0 * math.log(n),
                      "cubic", best_c))
    if best_d is not None:
        cands.append((n * math.log(best_d[0] / n) + 5.0 * math.log(n),
                      "double", best_d))
    if best_s is not None:
        cands.append((n * math.log(best_s[0] / n) + 5.0 * math.log(n),
                      "step-hinge", (best_s[0], best_s[2])))
    for r in (p3p, p3e):
        if r is not None:
            j, kind, params = r
            bic = n * math.log(j / n) + 4.0 * math.log(n)
            onset_t = tn[0] + params[2] * span
            cands.append((bic, kind, (j, onset_t, params[2],
                                      params[3])))
    if not cands:
        return (None, "linear", 0.0)
    # Pick the best family. P3 nesting preference: power/exp are
    # constrained models (no linear term, soft-anchored baseline)
    # whose onset is better identified than the unconstrained
    # quad/cubic; when a P3 candidate clears the BIC margin on its
    # own and is within _P3_NEST_MARGIN of the best family, prefer
    # it -- the unconstrained advantage is likely noise-fitting
    # (b1: quad's free linear term shifts its onset +6 days late
    # while power-p2 recovers it, yet quad wins BIC by ~11 points).
    # A winning P3 family is subject to the onset-profile guard (a
    # wide profile means the onset is not identifiable, so a marginal
    # BIC advantage cannot move it far). A rejected P3 candidate is
    # dropped and the selection repeats among the rest.
    winner = None
    while cands:
        bic_best, src, best = min(cands, key=lambda x: x[0])
        p3_cands = [c for c in cands if c[1] in ("power", "exp")]
        if p3_cands:
            bic_p3, src_p3, best_p3 = min(p3_cands,
                                          key=lambda x: x[0])
            if (bic_p3 <= bic_best + _P3_NEST_MARGIN
                    and bic_l - bic_p3 > BIC_MARGIN):
                bic_best, src, best = bic_p3, src_p3, best_p3
        gain = bic_l - bic_best
        if gain <= BIC_MARGIN:
            return (None, "linear", gain)
        if src in ("power", "exp"):
            w_u = _p3_profile_width(u, yn, best[2], src, best[3],
                                    gain_thr, b0, best[0])
            if (w_u * span > _P3_PROFILE_MAX_WIDTH
                    and gain <= _P3_PROFILE_GAIN_MULT * BIC_MARGIN):
                cands = [c for c in cands
                         if not (c[0] == bic_best and c[1] == src
                                 and c[2] == best)]
                continue
        winner = (bic_best, src, best, gain)
        break
    if winner is None:
        return (None, "linear", 0.0)
    bic_best, src, best, gain = winner
    if src in ("quad", "cubic", "step-hinge", "power", "exp"):
        return (best[1], src, gain)
    # double: a first kink that is a level jump followed by a flat
    # segment is a step (shoulder), not a rise; the onset is then the
    # second kink. A genuine slow first stage rises gradually, so its
    # level just after the first kink is still near baseline and it
    # keeps climbing toward the second kink.
    t1 = tn[best[1]]; t2 = tn[best[2]]
    i_pre = bisect.bisect_left(tn, t1 - 8.0)
    i_t1 = bisect.bisect_left(tn, t1)
    i_t1p = bisect.bisect_right(tn, t1 + 4.0)
    i_t2m = bisect.bisect_left(tn, t2 - 4.0)
    i_t2 = bisect.bisect_left(tn, t2)
    pre = yn[i_pre:i_t1]
    post = yn[i_t1:i_t1p]
    mid = yn[i_t2m:i_t2]
    if pre and post and mid:
        jump = _median(post) - _median(pre)
        flat = abs(_median(mid) - _median(post))
        _LAST_SHAPE.update(t1=t1, t2=t2, s1=best[3], jump=jump,
                           flat=flat)
        if jump >= max(0.06, 0.6 * d) and flat < max(0.03, 0.3 * d):
            if _cont_kink_ok_local(t2):
                _LAST_SHAPE["step_fired"] = True
                return (t2, "double-step", gain)
    _LAST_SHAPE["step_fired"] = False
    return (t1, "double", gain)


def _global_hinge(ta, ya, c0, trunc=True):
    """Compare common-domain hinge and step residuals, rather than fitting
    different 30/35-day windows. Center time for numerical stability.
    Prefix sums give O(n) work, with an intercept fitted jointly with slope.

    trunc=True (default) fits on the plateau-truncated domain: the
    onset fit must not see a long flat top, or a step looks like a
    steep rise. trunc=False fits the full domain: the LABEL gates
    (strong_rise, step guard) must see the whole series, or a step
    passes strong_rise on its 6-point truncated tail. The two hinges
    are deliberately different objects.
    """
    n = len(ya)
    if n < 15 or c0 < 6:
        return None
    if trunc:
        _end = _trunc_end(ya, c0)
        if _end < n:
            ta = ta[:_end]
            ya = ya[:_end]
            n = _end
    t = [x-ta[0] for x in ta]
    sy=[0.0]*(n+1); sy2=[0.0]*(n+1); st=[0.0]*(n+1)
    st2=[0.0]*(n+1); sty=[0.0]*(n+1)
    for i,(x,y) in enumerate(zip(t,ya)):
        sy[i+1]=sy[i]+y; sy2[i+1]=sy2[i]+y*y
        st[i+1]=st[i]+x; st2[i+1]=st2[i]+x*x; sty[i+1]=sty[i]+x*y
    mean=sy[n]/n
    null=max(0.0,sy2[n]-sy[n]*mean)
    best=None; best_step=math.inf
    for k in range(6,min(c0+4,n-7)):
        tau=t[k]; m=n-k
        sx=st[n]-st[k]-tau*m
        sx2=st2[n]-st2[k]-2*tau*(st[n]-st[k])+tau*tau*m
        sxy=sty[n]-sty[k]-tau*(sy[n]-sy[k])
        den=sx2-sx*sx/n
        if den>1e-12:
            num=sxy-sx*mean
            if num>0:
                slope=num/den; err=max(0.0,null-num*num/den)
                if best is None or err<best[0]:
                    best=(err,k,slope,mean-slope*sx/n)
        if sy[n]-sy[k] > m*sy[k]/k:
            e=max(0.0,sy2[n]-sy[k]*sy[k]/k-(sy[n]-sy[k])**2/m)
            best_step=min(best_step,e)
    if best is None or null<1e-12:
        return None
    err,k,slope,base=best
    return (ta[k],err/null,best_step/null,slope,base)


def _short_recovered_spike(ta, ya, b0, d):
    """A median-of-five needs five elevated points in v1. Retain an
    isolated, clearly supported shorter excursion (>=3 actual readings),
    but never interpret a single-point artifact as a change.
    """
    n=len(ya); threshold=b0+max(d,0.085)
    i=6; best=None
    while i<n:
        if ya[i]<=threshold:
            i+=1; continue
        j=i+1
        while j<n and ya[j]>threshold: j+=1
        if j-i>=3 and n-j>=3:
            peak=_median(ya[i:j]); amp=peak-b0
            # Require a stable pre-event baseline and actual recovery in
            # the final observations, not just one low reading.
            pre=_median(ya[max(0,i-8):i]); end=_median(ya[-min(5,n-j):])
            low=sum(x<b0+0.5*amp for x in ya[j:])
            if amp>=max(0.10,1.3*d) and abs(pre-b0)<max(d,0.35*amp) and end<b0+0.45*amp and low>=3:
                if best is None or amp>best[0]:best=(amp,i)
        i=j
    return None if best is None else best[1]


def _rise_onset(ta, ya, med5, c0, hinge, b0, d):
    """Onset for a sustained rise, v4: shape-aware + shoulder-guarded.

    First the shape models (_shape_onset) may replace the linear hinge
    onset with a quadratic- or double-hinge onset when BIC clearly
    prefers the complex model (curved or two-stage rises). Then the
    shoulder guard: if the smoothed level is already well above the
    baseline in the 15 days before the onset, fall back to the local
    hinge onset. The guard uses the 75th percentile of the pre-window
    deviations (not the max, which fires on a single noisy reading)
    and requires at least 3 readings above threshold. A 'double-step'
    onset already skipped its shoulder, so no guard is applied to it.

    Returns (onset, source); source in 'linear' / 'quad' / 'double' /
    'double-step' / 'power' / 'exp' / 'guard' / 'p5'.
    """
    g = hinge[0]
    src = "linear"
    end = _trunc_end(med5, c0)
    onset4, src4, _bg = _shape_onset(ta[:end], med5[:end], c0, hinge,
                                     b0, d)
    if onset4 is not None:
        g = onset4
        src = src4
    if src in ("double-step", "step-hinge"):
        return (g, src)
    pre = [med5[i] for i in range(len(ta)) if g - 15.0 <= ta[i] < g]
    if pre:
        thr = max(0.06, 0.6 * d)
        dev = sorted(x - b0 for x in pre)
        shoulder = _quantile(dev, 0.75)
        support = sum(1 for x in dev if x > thr)
        if shoulder > thr and support >= 3:
            return (_hinge_onset(ta, ya, c0), "guard")
    # v6 P5: short-shoulder second opinion. The step+hinge model
    # often recovers the true rise start after a shoulder step, but
    # its BIC gain is below BIC_MARGIN so it never wins. Let it
    # override the primary onset only when: its rise start is
    # meaningfully later, its fit is decent, its step is a genuine
    # level jump (not a two-stage slope change -- a1's S-step jump
    # is <=0.05, a shoulder's is ~0.09+), and its rise start is a
    # continuous kink (not itself a step). It only ever moves the
    # onset later.
    if _P5_ENABLED:
        s_tr = _LAST_SHAPE.get("s_tr")
        s_ts = _LAST_SHAPE.get("s_ts")
        s_gain = _LAST_SHAPE.get("s_gain", 0.0)
        if (s_tr is not None and s_ts is not None
                and s_gain > _P5_MIN_GAIN
                and s_tr > g + _P5_MIN_SHIFT):
            pre_j = [med5[i] for i in range(end)
                     if s_ts - 6.0 <= ta[i] < s_ts]
            post_j = [med5[i] for i in range(end)
                      if s_ts <= ta[i] < s_ts + 3.0]
            flat_a = [med5[i] for i in range(end)
                      if s_ts + 1.0 <= ta[i] < s_ts + 4.0]
            flat_b = [med5[i] for i in range(end)
                      if s_ts + 7.0 <= ta[i] < s_ts + 12.0]
            step = (_median(post_j) - _median(pre_j)
                    if pre_j and post_j else 0.0)
            flat = (_median(flat_b) - _median(flat_a)
                    if flat_a and flat_b else 9.9)
            # A shoulder is a step followed by a FLAT segment; a
            # concave rise is steep at the start but keeps climbing
            # (flat 0.04-0.10), and a two-stage rise has no step at
            # all. Measured: jump>0.06 & flat<0.03 fires on 32/50 d,
            # 0/50 a1/c1/c2, 1/50 a2.
            if (step > max(0.06, 0.6 * d) and flat < 0.03
                    and _cont_kink_ok(ta[:end], med5[:end], s_tr, d)):
                return (s_tr, "p5")
    return (g, src)


def classify(t,v):
    n=len(t)
    if n!=len(v) or any(not math.isfinite(x) for x in t) or any(not math.isfinite(x) or x<=0 for x in v):
        return ("insufficient_data",None)
    if n<4:return ("insufficient_data",None)
    y=[math.log10(x) for x in v];floor=_floor_split(y)
    active_idx=[i for i in range(n) if not floor[i]]
    is_glitch=[False]*n
    for i in range(n):
        if not floor[i]:continue
        pi=bisect.bisect_right(active_idx,i)-1;ni=bisect.bisect_left(active_idx,i)
        if pi>=0 and ni<len(active_idx) and (t[i]-t[active_idx[pi]]<=3.0) and (t[active_idx[ni]]-t[i]<=3.0):is_glitch[i]=True
    cnt_idx=[i for i in range(n) if (not floor[i]) or is_glitch[i]]
    if len(cnt_idx)<15:return ("insufficient_data",None)
    if t[cnt_idx[-1]]-t[cnt_idx[0]]<14:return ("insufficient_data",None)
    ta=[t[i] for i in active_idx];ya=[y[i] for i in active_idx];na=len(ya)
    if na<2:return ("insufficient_data",None)
    b0=_median(ya[:min(10,na)]);diffs=[abs(ya[k+1]-ya[k]) for k in range(min(12,na)-1)]
    s=max(0.012,1.4826*_median(diffs)/math.sqrt(2)) if diffs else 0.012
    d=max(0.055,3.5*s)
    med5=[_median(ya[max(0,i-2):min(na,i+3)]) for i in range(na)]
    bpeak=_quantile(med5,0.90);bend=_median(ya[-min(10,na):])
    # Rule C must run before smoothing can erase a 2-point tail.
    k=na
    tail_thr=b0+max(d,0.06)
    while k>0 and ya[k-1]>tail_thr:k-=1
    short_tail=False
    if 2<=na-k<=5 and k>0:
        tc=[t[i] for i in cnt_idx]
        before=bisect.bisect_left(tc,ta[k])-1
        if before>=0 and tc[-1]-(tc[before]+ta[k])/2<7.0:
            short_tail=True
    short_spike=_short_recovered_spike(ta,ya,b0,d)
    ps=[0.0]*(na+1)
    for i in range(na):ps[i+1]=ps[i]+med5[i]
    best_diff=0.0
    for k in range(6,na-6):
        m_pre=(ps[k]-ps[0])/k;m_post=(ps[na]-ps[k])/(na-k);dd=abs(m_post-m_pre)
        if dd>best_diff:best_diff=dd
    if best_diff<0.065 and (bpeak-b0)<d:
        return ("spike_recovery",ta[short_spike]) if short_spike is not None else (("insufficient_data",None) if short_tail else ("no_change",None))
    half_thr=b0+max(0.06,0.5*(bpeak-b0));c0=None;i=0
    while i<na:
        if med5[i]>half_thr:
            j=i
            while j+1<na and med5[j+1]>half_thr:j+=1
            run_len=j-i+1
            if run_len>=5 or (j==na-1 and run_len>=2):c0=i;break
            i=j+1
        else:i+=1
    if c0 is None:
        return ("spike_recovery",ta[short_spike]) if short_spike is not None else (("insufficient_data",None) if short_tail else ("no_change",None))
    amp=max(med5)-b0;peak_i=med5.index(max(med5));onset_idx=c0
    while onset_idx>0 and med5[onset_idx-1]>b0+0.5*d:onset_idx-=1
    recovered=(amp>=d) and (bend-b0<0.5*amp) and sum(1 for k in range(peak_i,na) if med5[k]<b0+0.5*amp)>=3
    if recovered and peak_i>=c0:return ("spike_recovery",ta[onset_idx])
    if short_spike is not None:
        return ("spike_recovery",ta[short_spike])
    if short_tail:
        return ("insufficient_data",None)
    if na-c0<=5:
        tail_elev=[k for k in range(c0,na) if ya[k]>b0+0.5*d]
        if 2<=len(tail_elev)<=5:
            tc=[t[i] for i in cnt_idx];t_first_tail=ta[tail_elev[0]];pre_times=[x for x in tc if x<t_first_tail];t_pre=pre_times[-1] if pre_times else tc[0]
            if (tc[-1]-(t_pre+t_first_tail)/2.0)<7.0:return ("insufficient_data",None)
    # Two hinges: the label gates use the full-domain hinge (v3
    # behaviour; a truncated step would pass strong_rise), while the
    # onset refinement uses the plateau-truncated hinge (the shape
    # models' BIC baseline is defined on that domain).
    hinge = _global_hinge(ta, med5, c0, trunc=False)
    hinge_on = _global_hinge(ta, med5, c0, trunc=True)
    rise_onset, rise_src = (_rise_onset(ta, ya, med5, c0, hinge_on,
                                        b0, d)
                            if hinge_on is not None else (None, "none"))
    strong_rise=(hinge is not None and hinge[1]<0.20 and hinge[1]<0.65*hinge[2] and hinge[3]*(ta[-1]-hinge[0])>=max(0.10,2*d))
    if strong_rise:
        # Confirmation is decided on the uncorrected hinge onset: the
        # refined onset must not change the label, only its value (a
        # corrected onset earlier than the hinge onset must not flip
        # insufficient_data into sustained_rise).
        rise_idx=bisect.bisect_left(ta,hinge[0]);post_cnt=na-rise_idx;post_span=ta[-1]-ta[rise_idx]
        if post_cnt>=7 and post_span>=14:
            # The reported onset itself must also satisfy the gate;
            # otherwise fall back to the hinge onset.
            r_idx=bisect.bisect_left(ta,rise_onset);r_cnt=na-r_idx;r_span=ta[-1]-ta[r_idx]
            if r_cnt>=7 and r_span>=14:
                return ("sustained_rise",rise_onset)
            return ("sustained_rise",hinge[0])
    post_cnt=na-onset_idx;post_span=ta[-1]-ta[onset_idx]
    if post_cnt<7 or post_span<14:return ("insufficient_data",None)
    post_y=ya[c0:];m=len(post_y);third=max(1,m//3);early=_median(post_y[:third]);late=_median(post_y[-third:]);rise_gain=late-early;post_t=ta[c0:];mt=sum(post_t)/m;my=sum(post_y)/m;den=sum((x-mt)**2 for x in post_t)
    slope=sum((post_t[k]-mt)*(post_y[k]-my) for k in range(m))/den if den else 0.0
    if rise_gain>max(0.05,0.12*amp) or slope*post_span>max(0.08,0.15*amp):
        # A sharp level shift with a noisy plateau can have a positive
        # fitted slope; only override the old rule when the step fit wins
        # decisively on the same domain.
        if hinge is not None and hinge[2]<0.12 and hinge[2]<0.35*hinge[1]:
            return ("step_stable",ta[onset_idx])
        if hinge is not None and hinge[1]<0.35 and hinge[1]<0.8*hinge[2]:
            return ("sustained_rise",rise_onset)
        # v4: prefer the shape-model onset when it was confidently
        # selected; otherwise keep v3's local hinge.
        if rise_src in ("quad", "cubic", "double", "double-step",
                        "step-hinge", "power", "exp", "p5"):
            return ("sustained_rise", rise_onset)
        return ("sustained_rise",_hinge_onset(ta,ya,c0))
    return ("step_stable",ta[onset_idx])
def main():
    in_dir=os.environ.get("MAKEFUN_INPUT_DIR","/input");out_dir=os.environ.get("MAKEFUN_OUTPUT_DIR","/output");os.makedirs(out_dir,exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):continue
        in_path=os.path.join(in_dir,name);out_path=os.path.join(out_dir,name[:-len(".in")]+".out")
        try:
            with open(in_path,"r",encoding="utf-8") as f:line=f.readline()
            data=json.loads(line);label,onset=classify(data["timestamps"],data["values"])
            if label not in ("no_change","insufficient_data"):
                onset=float(onset);onset=min(max(onset,data["timestamps"][0]),data["timestamps"][-1])
            else:onset=None
        except Exception:label,onset="insufficient_data",None
        with open(out_path,"w",encoding="utf-8") as f:f.write(json.dumps({"label":label,"onset_time":onset})+"\n")
    return 0
if __name__=="__main__":sys.exit(main())
