"""Vibration trend classifier: label + onset for an irregular vibration series.

Reads one JSON line per case ({"timestamps": [...], "values": [...]}) from
MAKEFUN_INPUT_DIR (default /input) and writes {"label", "onset_time"} per
case to MAKEFUN_OUTPUT_DIR (default /output), same stem.

Method, all in log10 amplitude (ratios, not absolutes, drive every test):
  1. Split off low floor readings: the largest low gap (>=0.5 dex) whose
     low cluster sits >=0.5 dex under the median AND is bracketed by,
     overlaps, or is a small scattered minority against the upper level
     (a clean time-prefix low cluster is a step, not floor).
  2. Drop isolated glitches: a reading far (>0.35 dex) from the medians on
     BOTH sides is a glitch, not a level. Counts for rules A/B keep them.
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data.
  4. Change search on binned medians with a linear trend removed: the best
     upward level shift (step / rise), else a bump-and-recovery window
     (spike). A restart transient right after a long gap never counts.
  5. Shape of the post-onset segment decides step vs rise vs spike;
     onset is the first sustained departure from the pre level.
  6. Rule C: a 2-5 reading upward tail inside 7 days, with no earlier
     confirmed change, is insufficient_data (unless it is a transient
     decay or a return to an earlier high regime).
Only the Python standard library; deterministic; no clock, no randomness.
"""

import json
import math
import os


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def fit_line(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    return slope, my - slope * mx


def classify(ts, vs):
    pairs = sorted(zip(ts, vs))
    t = [p[0] for p in pairs]
    y = [math.log10(p[1]) if p[1] > 0 else -6.0 for p in pairs]
    n = len(t)
    if n == 0:
        return "insufficient_data", None

    # 1. floor / inactive split at the largest low gap. A low cluster is
    # floor only if it is bracketed in time by the upper level (an
    # inactive dip), overlaps it in time (interleaved levels / floor
    # readings), or is a small scattered minority -- never a clean
    # time-prefix, which is how a genuine big step looks.
    ys = sorted(y)
    cands = []
    for i in range(1, n):
        gap = ys[i] - ys[i - 1]
        if gap < 0.35:
            continue
        lo = ys[:i]
        if len(lo) < 2 or len(lo) > 0.6 * n:
            continue
        if med(ys) - med(lo) < 0.5:
            continue
        cands.append((gap, 0.5 * (ys[i - 1] + ys[i])))
    cands.sort(key=lambda c: c[1])  # lowest gap first: the floor is the
    # lowest cluster by definition, so its gap is the lowest big gap. A
    # big step's gap sits ABOVE it; trying the largest gap first lets a
    # step's gap pass the overlap gate on the strength of interleaved
    # floor readings and delete the whole pre-step level as "floor".
    thr = None
    for gap, thr_c in cands:
        lo_t = [t[j] for j in range(n) if y[j] <= thr_c]
        hi_t = [t[j] for j in range(n) if y[j] > thr_c]
        lo_min, lo_max = min(lo_t), max(lo_t)
        hi_min, hi_max = min(hi_t), max(hi_t)
        bracketed = hi_min < lo_min and hi_max > lo_max
        # overlap must be REAL interleave, not one stray low reading
        # (a lone post-change glitch) stretching the low cluster's range:
        # several low readings strictly inside the upper time range,
        # spread over a good part of the span.
        inside = [x for x in lo_t if hi_min < x < hi_max]
        overlap_ok = (len(inside) >= 3
                      and max(inside) - min(inside) >= 0.2 * (t[-1] - t[0]))
        blocks = 1
        for a, b in zip(lo_t, lo_t[1:]):
            if b - a > 3.0:
                blocks += 1
        minority = len(lo_t) <= 0.2 * n and (hi_min < lo_min or blocks >= 2)
        # short upper cluster: a genuine confirmed step/rise cannot have
        # its upper level span under 14 days, so a big gap with a short
        # upper cluster is floor + a brief active tail (rule B territory).
        short_hi = gap >= 0.75 and hi_max - hi_min < 14
        if bracketed or overlap_ok or minority or short_hi:
            thr = thr_c
            break
    act = [i for i in range(n) if thr is None or y[i] > thr]
    at = [t[i] for i in act]
    ay = [y[i] for i in act]

    # 1b. two operating levels: if the active values split (Otsu) into
    # two clusters whose centres sit >=0.3 dex apart and whose time
    # centres coincide, the lower one is a second operating level, not
    # the baseline -- NORMALISE it up onto the upper level (shift by the
    # centre gap) instead of dropping it: dropping erases the pre-change
    # baseline whenever the pre-change readings happen to sit in the
    # lower cluster, which makes a real step invisible. (Time-separated
    # clusters are a step/rise, never levels: their time medians sit
    # far apart. No within-cluster tightness test: a weekly cycle plus
    # a spike inflates the within variance past any fixed cap, while
    # the centre gap + time-centre tests already separate levels from
    # steps and rises.)
    m0 = len(ay)
    if m0 >= 20:
        order = sorted(range(m0), key=lambda j: ay[j])
        sy = [ay[j] for j in order]
        st = [at[j] for j in order]
        pref = [0.0]
        pref2 = [0.0]
        for v in sy:
            pref.append(pref[-1] + v)
            pref2.append(pref2[-1] + v * v)
        best_ss, best_i = None, None
        imin = (m0 + 4) // 5  # ceil(20%): both clusters >=20% of readings
        for i in range(imin, m0 - imin + 1):
            ss = (pref2[i] - pref[i] ** 2 / i) + \
                 (pref2[m0] - pref2[i] - (pref[m0] - pref[i]) ** 2 / (m0 - i))
            if best_ss is None or ss < best_ss:
                best_ss, best_i = ss, i
        if best_ss is not None:
            lo_c = pref[best_i] / best_i
            hi_c = (pref[m0] - pref[best_i]) / (m0 - best_i)
            lo_t = st[:best_i]
            hi_t = st[best_i:]
            overlap = min(max(lo_t), max(hi_t)) - max(min(lo_t), min(hi_t))
            med_gap = abs(med(lo_t) - med(hi_t))
            # both clusters must SPAN most of the series: a long spike
            # is a time-localised cluster (its readings span days, not
            # the series), and normalising it onto the baseline would
            # erase the spike itself. (Steps/rises fail the med_gap
            # test; spikes fail this span test.)
            span_ok = (max(lo_t) - min(lo_t) >= 0.5 * (t[-1] - t[0])
                       and max(hi_t) - min(hi_t) >= 0.5 * (t[-1] - t[0]))
            # and both clusters must be TIGHT relative to their
            # separation: a spike plus the baseline's upper tail can
            # look like a second cluster to Otsu, but the upper
            # cluster's scatter is then as big as the gap itself, while
            # true operating levels are tight clusters well apart.
            # (Tested per cluster, not pooled: the big tight lower
            # cluster would otherwise hide a loose upper one.)
            var_lo = max(0.0, pref2[best_i] / best_i - lo_c * lo_c)
            var_hi = max(0.0, (pref2[m0] - pref2[best_i]) / (m0 - best_i)
                         - hi_c * hi_c)
            sig_max = max(var_lo, var_hi) ** 0.5
            if (hi_c - lo_c >= 0.3 and overlap >= 0.3 * (t[-1] - t[0])
                    and med_gap <= 0.2 * (t[-1] - t[0]) and span_ok
                    and sig_max <= 0.5 * (hi_c - lo_c)):
                gap_c = hi_c - lo_c
                lo_set = set(order[j] for j in range(best_i))
                ay = [v + gap_c if j in lo_set else v
                      for j, v in enumerate(ay)]

    # 2. rules A / B on the full active set (glitches keep their timestamps).
    if len(act) < 15 or at[-1] - at[0] < 14:
        return "insufficient_data", None

    # 3. drop isolated glitches for level work only. A reading far from
    # the medians on BOTH sides is a glitch -- UNLESS another reading
    # within 5 days deviates the same way from the local baseline: that
    # is a run (a short spike), not an isolated sensor error, and
    # dropping it would erase the spike itself.
    keep = []
    m = len(act)
    for j in range(m):
        nb = []
        if j > 0:
            nb.append(med(ay[max(0, j - 2):j]))
        if j < m - 1:
            nb.append(med(ay[j + 1:j + 3]))
        if nb and min(abs(ay[j] - b) for b in nb) > 0.35:
            base = med(nb)
            sgn = 1 if ay[j] > base else -1
            support = False
            # scan outward in time order and stop past 5 days (the
            # series is time-sorted, so this is a small local window
            # even for very dense series).
            for k in range(j - 1, -1, -1):
                if at[j] - at[k] > 5.0:
                    break
                if sgn * (ay[k] - base) > 0.2:
                    support = True
                    break
            if not support:
                for k in range(j + 1, m):
                    if at[k] - at[j] > 5.0:
                        break
                    if sgn * (ay[k] - base) > 0.2:
                        support = True
                        break
            if support:
                keep.append(j)
            continue
        keep.append(j)
    if len(keep) < 0.6 * m:  # "glitches" everywhere means structure: keep all
        keep = list(range(m))
    ct = [at[j] for j in keep]
    cy = [ay[j] for j in keep]
    if len(ct) < 15:
        return "insufficient_data", None

    # 4. bin medians (RAW -- no linear detrend: detrending a series
    # that contains a step tilts the fitted line and shrinks the step
    # in the detrended series, and it inflates the pre median so the
    # up-guard rejects real steps).
    span = ct[-1] - ct[0]
    nb = max(24, min(120, len(ct) // 2))
    width = span / nb
    bins = {}
    for tj, yj in zip(ct, cy):
        k = min(nb - 1, int((tj - ct[0]) / width))
        bins.setdefault(k, []).append((tj, yj))
    ks = sorted(bins)
    bt = [med([p[0] for p in bins[k]]) for k in ks]
    bm = [med([p[1] for p in bins[k]]) for k in ks]

    # 4a. best upward level shift on raw bin medians.
    split = None  # (score, k, d_med)
    for k in range(3, len(ks) - 2):
        d = med(bm[k:]) - med(bm[:k])
        if d <= 0:
            continue
        w = (k * (len(ks) - k) / len(ks)) ** 0.5
        score = d * w
        if split is None or score > split[0]:
            split = (score, k, d)
    onset = None
    kind = None
    if split is not None and split[2] >= 0.07:
        k = split[1]
        cut = 0.5 * (bt[k - 1] + bt[k])
        pre_d = [v for v, x in zip(cy, ct) if x < cut]
        post_d = [v for v, x in zip(cy, ct) if x >= cut]
        pre_med = med(pre_d)
        up = sum(1 for v in post_d if v > pre_med) / max(1, len(post_d))
        # whole-distribution guard on RAW levels: a genuine shift lifts
        # the post readings above the pre 75th percentile; a mixture
        # artifact (two operating levels swapping share) does not.
        pre_raw = [v for v, x in zip(cy, ct) if x < cut]
        post_raw = [v for v, x in zip(cy, ct) if x >= cut]
        pre_q = sorted(pre_raw)[4 * len(pre_raw) // 5]
        up_q = sum(1 for v in post_raw if v > pre_q) / max(1, len(post_raw))
        if up >= 0.7 and up_q >= 0.7:
            # two onset estimators, take the LATER: the bin walk wanders
            # EARLY through noise in the flat pre-change region (it put
            # steps 15-35 days early, which then looked like rises), and
            # the sustained scan fires LATE (it needs a big departure);
            # the later of the two is the trustworthy one for steps and
            # still early enough for rises to read as rises.
            w_on = _walk_onset(bt, bm, cut)
            s_on = _onset(ct, cy, cut, pre_med)
            cands = [x for x in (w_on, s_on) if x is not None]
            onset = max(cands) if cands else None
            kind = "shift"
    if onset is None:
        # 4b. bump-and-recovery window (spike): elevated for days, then back.
        onset = _bump_onset(ct, cy, bt, bm)
        if onset is not None:
            kind = "bump"
    if onset is None:
        return _tail_or_flat(at, ct, cy)

    # 5. shape of the post-onset segment (original log scale).
    pre_r = [v for x, v in zip(ct, cy) if x < onset]
    post = [(x, v) for x, v in zip(ct, cy) if x >= onset]
    if len(pre_r) < 5 or len(post) < 6:
        return "insufficient_data", None
    pre_level = med(pre_r)
    pre_times = [x for x, _ in zip(ct, cy) if x < onset]
    pre_span = pre_times[-1] - pre_times[0]
    post_span = post[-1][0] - post[0][0]
    if pre_span < 8 or post_span < 12:
        return "insufficient_data", None
    g = max(1, len(post) // 3)
    # early / late by TIME fractions of the post group, skipping the
    # transition zone right after onset: the onset estimate can sit a
    # few days before the actual jump (a gap, a ramp), and the pre-jump
    # readings caught in the first third would make a flat step look
    # like a rise (early low, late high). Each window must hold >=3
    # readings: a lone cycle-peak reading at the series end must not
    # set "late" on its own.
    pspan = post[-1][0] - post[0][0]
    e_lo = onset + max(2.0, 0.08 * pspan)
    e_hi = onset + 0.4 * pspan
    l_lo = onset + 0.65 * pspan
    early_vals = [v for x, v in post if e_lo <= x <= e_hi]
    while len(early_vals) < 3 and e_hi < post[-1][0]:
        e_hi = min(post[-1][0], e_hi + 0.1 * pspan)
        early_vals = [v for x, v in post if e_lo <= x <= e_hi]
    late_vals = [v for x, v in post if x >= l_lo]
    while len(late_vals) < 3 and l_lo > e_lo:
        l_lo = max(e_lo, l_lo - 0.1 * pspan)
        late_vals = [v for x, v in post if x >= l_lo]
    early = med(early_vals) if early_vals else med([v for _, v in post[:g]])
    late = med(late_vals) if late_vals else med([v for _, v in post[-g:]])
    # whole-post trend by halves (nonparametric): split the post group
    # after the transition zone into two halves by time; a rise climbs
    # from the first half to the second, a step is flat. The difference
    # is judged against the scatter estimated from consecutive
    # differences (insensitive to the trend itself, unlike a MAD of the
    # levels). The old tail-only slope was fooled by the weekly cycle,
    # which fits an apparent 0.1+ dex slope over the last third alone,
    # and an OLS t-test is too weak for curved (sqrt / accelerating)
    # rises, whose residuals inflate the standard error.
    fx = [x for x, v in post if x >= e_lo]
    fv = [v for x, v in post if x >= e_lo]
    rising = False
    if len(fx) >= 6 and fx[-1] > fx[0]:
        mid_t = med(fx)
        first = [v for x, v in zip(fx, fv) if x <= mid_t]
        second = [v for x, v in zip(fx, fv) if x > mid_t]
        if len(first) >= 3 and len(second) >= 3:
            d_halves = med(second) - med(first)
            diffs = [abs(fv[i + 1] - fv[i]) for i in range(len(fv) - 1)]
            sigma = 1.4826 * med(diffs) / 1.4142 if diffs else 0.0
            se_diff = 1.25 * sigma * (1 / len(first) + 1 / len(second)) ** 0.5
            rising = d_halves >= 0.08 and d_halves >= 1.5 * se_diff
    peak = -1e9
    peak_t = post[0][0]
    for i in range(len(post) - 2):
        wmed = med([post[i][1], post[i + 1][1], post[i + 2][1]])
        if wmed > peak:
            peak, peak_t = wmed, post[i][0]
    late_t0 = post[-g][0]
    peak_elev = peak - pre_level
    late_elev = late - pre_level
    pre_q75 = sorted(pre_r)[3 * len(pre_r) // 4]
    spike = (peak_elev >= 0.18 and late_elev <= max(0.12, 0.35 * peak_elev)
             and peak_t < late_t0)
    spike_q = (peak - pre_q75 >= 0.18
               and late - pre_q75 <= max(0.12, 0.35 * (peak - pre_q75))
               and peak_t < late_t0)
    if spike or spike_q:
        label = "spike_recovery"
        # onset = first reading clearly above the UPPER pre level: the
        # mixed median sits between two operating levels, so it would
        # fire on ordinary upper-level readings.
        thr_s = pre_q75 + max(0.06, 0.2 * (peak - pre_q75))
        for s in range(len(post) - 1):
            if post[s][1] > thr_s and post[s + 1][1] > thr_s:
                onset = post[s][0]
                break
    elif late_elev >= 0.12 and rising:
        label = "sustained_rise"
    elif late_elev >= 0.06:
        label = "step_stable"
    else:
        return "no_change", None
    onset = min(max(onset, t[0]), t[-1])
    return label, onset


def _walk_onset(bt, bm, cut):
    """Onset by walking back from the split while the smoothed level
    stays above the pre level + margin.

    The split bin itself may sit before the change (the best split is a
    statistical boundary, not the change point), so first scan forward
    to the first elevated bin, then walk back from there. Margin is a
    small fraction of the change with a 0.04 floor above the noise.
    """
    k0 = min(range(len(bt)), key=lambda i: abs(bt[i] - cut))
    pre = bm[:k0] if k0 > 0 else bm[:1]
    pre_level = med(pre)
    late = bm[-5:] if len(bm) >= 5 else bm[k0:]
    delta = med(late) - pre_level
    if delta <= 0:
        delta = med(bm[k0:]) - pre_level
    if delta <= 0:
        return None
    # margin scales with the size of the change: a slow rise is caught
    # early while cycle wobble does not trigger. The smoothing is over
    # 5 bins (not 3) so the walk-back is not stopped by a single noisy
    # bin, and one dipping bin is tolerated.
    thr = pre_level + max(0.03, 0.05 * delta)
    sm = [med(bm[max(0, i - 2):i + 3]) for i in range(len(bm))]
    j = None
    for i in range(k0, len(bt)):
        if sm[i] > thr:
            j = i
            break
    if j is None:
        return None
    # walk back, tolerating a single bin dipping under the threshold
    # (bin noise): stop only after two consecutive bins are at/below it.
    i = j
    dips = 0
    first_above = j
    while i > 0:
        i -= 1
        if sm[i] > thr:
            dips = 0
            first_above = i
        else:
            dips += 1
            if dips >= 2:
                break
    return bt[first_above]


def _onset(ct, cy, cut, pre_med):
    """Fallback onset: first sustained departure near the split."""
    import bisect
    # margin scales with the size of the shift, so a slow rise is caught
    # early while cycle wobble does not trigger.
    post_vals = [v for x, v in zip(ct, cy) if x >= cut]
    pre_vals = [v for x, v in zip(ct, cy) if x < cut]
    if not post_vals or not pre_vals:
        return None
    margin = max(0.05, 0.12 * (med(post_vals) - med(pre_vals)))
    thr = med(pre_vals) + margin
    # sustained: the 7 days from the candidate and the 7 after stay up.
    # Only candidates near the split: scanning from the series start
    # fires on ordinary level wobble in two-level series.
    cands = [s for s in range(len(ct)) if cut - 30 <= ct[s] <= cut + 5]
    if len(cands) > 300:  # dense series: subsample, readings are minutes apart
        step = len(cands) / 300
        cands = [cands[int(i * step)] for i in range(300)]
    for s in cands:
        lo1 = bisect.bisect_left(ct, ct[s])
        hi1 = bisect.bisect_left(ct, ct[s] + 7)
        w1 = cy[lo1:hi1]
        lo2 = hi1
        hi2 = bisect.bisect_left(ct, ct[s] + 14)
        w2 = cy[lo2:hi2]
        if len(w1) < 2:
            continue
        if med(w1) >= thr and (not w2 or med(w2) >= thr):
            # first reading in the window that is itself elevated
            for x, v in zip(ct[lo1:hi1], w1):
                if v > med(pre_vals) + 0.5 * margin:
                    return x
            return ct[s]
    # fallback: first reading after (cut - 10d) above the level, confirmed
    # by the next two readings also being above it.
    for s in range(len(ct)):
        if ct[s] < cut - 10:
            continue
        if cy[s] > thr and s + 2 < len(ct) and cy[s + 1] > thr \
                and cy[s + 2] > thr:
            return ct[s]
    return None


def _bump_onset(ct, cy, bt, bm):
    """Onset of a multi-day bump that recovers (spike), else None.

    Two scans: first on bin medians (fast, robust for dense series),
    then -- only for sparse series, where a bin mixes spike and
    baseline readings and the bin median dilutes the spike -- on
    windows of consecutive readings directly.
    """
    import bisect
    nb = len(bt)
    best = None  # (bump, i, j)
    for i in range(nb):
        for j in range(i + 1, nb + 1):
            # window duration is measured on the READINGS, not the bin
            # centres: a 2-day spike in two adjacent narrow bins has bin
            # centres ~1 day apart but still spans 2 days of readings.
            # The window is the readings between the first and last
            # bin's median times (the original semantics) -- via bisect,
            # not a full rescan per (i, j) pair.
            lo = bisect.bisect_left(ct, bt[i])
            hi = bisect.bisect_right(ct, bt[j - 1])
            win_t = ct[lo:hi]
            if len(win_t) < 3:
                continue
            if max(win_t) - min(win_t) < 1.0 or max(win_t) - min(win_t) > 21.0:
                continue
            win = bm[i:j]
            before = bm[:i]
            after = bm[j:]
            if len(before) < 3 or len(after) < 3:
                continue
            bump = med(win) - med(before)
            if bump < 0.15:
                continue
            if abs(med(after) - med(before)) > 0.15:
                continue
            # the bump must stand out: few outside bins reach its level
            above = sum(1 for v in before + after if v >= med(win) - 0.05)
            if above / (len(before) + len(after)) > 0.2:
                continue
            # a bump right after a long gap is usually a restart
            # transient -- UNLESS it sustains: a transient decays
            # within its first readings, a spike stays up. Only reject
            # the decaying ones, so a real spike after a gap survives.
            if i > 0 and bt[i] - bt[i - 1] > 5.0:
                wv = [v for x, v in zip(ct, cy)
                      if bt[i] <= x <= bt[j - 1]]
                h = len(wv) // 2
                if h >= 1 and med(wv[h:]) < med(wv[:h]) - 0.1:
                    continue
            if best is None or bump > best[0]:
                best = (bump, i, j)
    if best is not None:
        _, i, j = best
        pre_level = med(bm[:i])
        thr = pre_level + max(0.06, 0.18 * best[0])
        for x, v in zip(ct, cy):
            if bt[i] - 1.0 <= x <= bt[j - 1] and v > thr:
                return x
        return bt[i]
    # reading-level fallback for sparse series.
    if len(ct) > 500:
        return None
    import bisect
    n = len(ct)
    sorted_cy = sorted(cy)
    best_r = None  # (bump, a, b)
    for a in range(n):
        for b in range(a + 3, min(n, a + 13)):
            if ct[b - 1] - ct[a] < 1.0 or ct[b - 1] - ct[a] > 21.0:
                continue
            bi = [k for k in range(nb) if bt[k] < ct[a]][-5:]
            ai = [k for k in range(nb) if bt[k] > ct[b - 1]][:5]
            if len(bi) < 3 or len(ai) < 3:
                continue
            before_m = med([bm[k] for k in bi])
            after_m = med([bm[k] for k in ai])
            win = cy[a:b]
            bump = med(win) - before_m
            if bump < 0.18:
                continue
            if abs(after_m - before_m) > 0.15:
                continue
            # uniqueness is GLOBAL here, not just local: a weekly cycle
            # peak looks like a bump against its neighbouring bins, but
            # the same height recurs all over the series -- a real spike
            # stands out against the whole series.
            level = med(win) - 0.05
            n_ge = len(sorted_cy) - bisect.bisect_left(sorted_cy, level)
            n_ge_win = sum(1 for v in win if v >= level)
            outside = n - (b - a)
            above = (n_ge - n_ge_win) / outside if outside > 0 else 1.0
            if above > 0.2:
                continue
            if a > 0 and ct[a] - ct[a - 1] >= 7.0:
                h = len(win) // 2
                if h >= 1 and med(win[h:]) < med(win[:h]) - 0.1:
                    continue
            if best_r is None or bump > best_r[0]:
                best_r = (bump, a, b)
    if best_r is None:
        return None
    bump, a, b = best_r
    bi = [k for k in range(nb) if bt[k] < ct[a]][-5:]
    pre_level = med([bm[k] for k in bi])
    thr = pre_level + max(0.06, 0.18 * bump)
    for x, v in zip(ct[a:b], cy[a:b]):
        if v > thr:
            return x
    return ct[a]


def _tail_or_flat(at, ct, cy):
    """Rule C tail check, else no_change."""
    level = med(cy)
    j = len(ct) - 1
    run = []
    while j >= 0 and cy[j] > level + 0.12:
        run.append(j)
        j -= 1
    run.reverse()
    if 2 <= len(run) <= 5:
        t_first = ct[run[0]]
        prev = [x for x in at if x < t_first]
        t_pre = prev[-1] if prev else at[0]
        if at[-1] - 0.5 * (t_pre + t_first) < 7:
            tail_med = med([cy[k] for k in run])
            transient = len(run) >= 2 and cy[run[-1]] < cy[run[0]] - 0.1
            earlier = [cy[k] for k in range(len(ct)) if ct[k] < t_first]
            ret = False
            if earlier:
                s = sorted(earlier)
                ret = s[int(0.9 * (len(s) - 1))] >= tail_med - 0.05
            if not transient and not ret:
                return "insufficient_data", None
    return "no_change", None


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(inp, name), encoding="utf-8") as f:
            case = json.load(f)
        label, onset = classify(case["timestamps"], case["values"])
        stem = name[:-3]
        with open(os.path.join(outp, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
