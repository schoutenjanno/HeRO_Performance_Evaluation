"""
Synthetic illustration of the HRC index (HeRO) evaluation pipeline.

Supplementary code to: <authors, title, journal, year>

This script shows, on simulated data, how the alarm thresholds, detection
windows and day-level true negative / false positive counts used in the paper
are derived. All HRC index values are synthetic; no patient data are included.

Requirements : Python 3.9 or later, numpy, pandas, matplotlib
Usage        : python hero_simulation.py
Output       : figure (PDF and 600 dpi PNG) in ./output, performance measures
               printed to the console

The script covers:
  1. Two synthetic patients, monitored for 20 days starting a few hours after
     birth (figure panels A and B).
  2. The fixed threshold (HRC index > 2) and the patient specific threshold
     (rolling 24 h median + 2, applied with a 12 h lag, capped at 7).
  3. Detection of sepsis episodes, true negative and false positive days, and
     the resulting performance measures.
  4. AUC and average precision (AP) of the raw HRC index.
  5. The patient-level stratified bootstrap used for the 95% confidence
     intervals, demonstrated on a small simulated population.

Differences from the analysis in the paper:
  - Antibiotic treatment duration is fixed at 5 days. In the paper it is taken
    per episode from the clinical record.
  - Panels A and B are two different synthetic patients, chosen to show how
    each threshold behaves. In the paper both thresholds are applied to every
    patient.
  - Birth is set at midnight, so days of life coincide with the calendar days
    used to count true negative and false positive days. In real data the two
    are offset by the time of birth.
  - Only blood cultures belonging to a sepsis episode are shown. Cultures
    without sepsis define neither an episode nor an exclusion window.
  - With one synthetic stay (two episodes) and a population of twelve
    simulated patients, the AUC, AP and confidence intervals printed here only
    illustrate the calculations. They say nothing about the performance of
    the HRC index.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from pathlib import Path

# ==============================
# PARAMETERS
# Threshold, window and burn-in settings are those used in the paper.
# ==============================
FIXED_THRESHOLD        = 2      # alarm when HRC index > 2
REFERENCE_HOURS        = 24     # window of the rolling median (patient specific threshold)
LAG_HOURS              = 12     # gap between the median window and the moment it is applied
TRIGGER_DELTA          = 2      # patient specific threshold = rolling median + 2
DETECTION_WINDOW_HOURS = 24     # an episode counts as detected if an alarm occurs in the 24 h before the culture
ABX_DAYS               = 5      # antibiotic treatment duration (fixed in this example)
BURNIN_HERO_HOURS      = 12     # first 12 h of HRC data are not evaluated
BURNIN_POSTNATAL_HOURS = 72     # data before a postnatal age of 72 h are not evaluated
POSTNATAL_AGE_AT_START_HOURS = 6   # postnatal age at which monitoring starts in this example
START_DATE             = pd.Timestamp('2024-01-01 00:00')  # time of birth (start of day of life 1)
N_HOURS                = 480    # plotted period from birth (20 days)
MAX_THRESHOLD          = 7      # upper limit of the patient specific threshold

SEED = 42
rng = np.random.default_rng(SEED)

OUTPUT_DIR = Path('./output')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_STEM = 'hero_simulation_figure'
PLOT_DPI = 600

# Keep text editable in the PDF
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# ==============================
# TIMELINE
# Hourly time points from birth. The signals below are generated for the
# whole period; the hours before monitoring starts are removed afterwards.
# ==============================
timestamps = pd.date_range(start=START_DATE, periods=N_HOURS, freq='1h')
t = np.arange(N_HOURS)

# Data are evaluated from the later of (first HRC value + 12 h) and
# (birth + 72 h). Here the postnatal criterion applies, so the first three
# days of life are excluded.
BIRTH_DATETIME = START_DATE
MONITORING_START = BIRTH_DATETIME + pd.Timedelta(hours=POSTNATAL_AGE_AT_START_HOURS)
BURNIN_CUTOFF = max(
    MONITORING_START + pd.Timedelta(hours=BURNIN_HERO_HOURS),
    BIRTH_DATETIME + pd.Timedelta(hours=BURNIN_POSTNATAL_HOURS),
)

# Two sepsis episodes (blood culture times): the first is detected by an alarm
# (true positive), the second is missed (false negative). The second culture
# is placed after the antibiotic course of the first, so the two do not overlap.
CULTURES = [
    {'label': 'TP', 'time': START_DATE + pd.Timedelta(hours=168), 'abx_days': ABX_DAYS},
    {'label': 'FN', 'time': START_DATE + pd.Timedelta(hours=336), 'abx_days': ABX_DAYS},
]
for c in CULTURES:
    # Detection window: 24 h before the culture, not extending into the burn-in period
    c['window_start'] = max(c['time'] - pd.Timedelta(hours=DETECTION_WINDOW_HOURS), BURNIN_CUTOFF)
    c['abx_end'] = c['time'] + pd.Timedelta(days=c['abx_days'])

# Episodes with a culture within the burn-in period are not evaluated for
# detection (both episodes here fall after it). Their antibiotic period is
# still excluded from the true negative / false positive days.
EVALUATED_CULTURES = [c for c in CULTURES if c['time'] > BURNIN_CUTOFF]

# ==============================
# SYNTHETIC HRC INDEX, PATIENT 1 (panel A, fixed threshold)
# Low baseline with a transient rise on day 4 (false positive day), a clear
# rise before the first culture and a small, sub-threshold rise before the
# second culture. Random noise is added to resemble real HRC data.
# ==============================
fixed_scores = (
    1.0
    + 0.4 * np.sin(2 * np.pi * t / 12)
    + 1.4 * np.exp(-0.5 * ((t -  84) /  6) ** 2)    # transient rise on day 4, no culture
    + 1.8 * np.exp(-0.5 * ((t - 156) /  8) ** 2)    # rise before the first culture (detected)
    + 0.5 * np.exp(-0.5 * ((t - 336) /  3) ** 2)    # small rise before the second culture (missed)
    + 0.15 * np.sin(t * 7.3)
    + rng.normal(0, 0.12, size=t.shape)
)
fixed_scores = np.clip(fixed_scores, 0.1, 6.5)

effective_fixed_threshold = min(FIXED_THRESHOLD, MAX_THRESHOLD)

# ==============================
# SYNTHETIC HRC INDEX, PATIENT 2 (panel B, patient specific threshold)
# Elevated baseline (around 3), so a fixed threshold of 2 would give an alarm
# on almost every day. Same pattern of events as patient 1; the rise before
# the first culture returns to baseline during treatment.
# ==============================
dynamic_scores = (
    3.0
    + 0.3 * np.sin(2 * np.pi * t / 16)
    + 2.6 * np.exp(-0.5 * ((t -  84) /  5) ** 2)    # transient rise on day 4, no culture
    + 3.2 * np.exp(-0.5 * ((t - 156) / 14) ** 2)    # rise before the first culture (detected)
    + 0.4 * np.exp(-0.5 * ((t - 336) / 3) ** 2)     # small rise before the second culture (missed)
    + 0.12 * np.sin(t * 5.1)
    + rng.normal(0, 0.12, size=t.shape)
)
dynamic_scores = np.clip(dynamic_scores, 0.1, 6.5)

# ==============================
# START OF MONITORING
# Remove the hours before monitoring starts. All further steps, including the
# patient specific threshold and the 12 h burn-in, start at the first HRC value.
# ==============================
monitored = timestamps >= MONITORING_START
timestamps = timestamps[monitored]
t = t[monitored]
fixed_scores = fixed_scores[monitored]
dynamic_scores = dynamic_scores[monitored]

# ==============================
# PATIENT SPECIFIC THRESHOLD
# Rolling median over the previous 24 h, plus 2, capped at 7, and applied
# 12 h later. Each HRC value is compared with the threshold at the nearest
# time point (within 1 h). Where no lagged value is available yet (the first
# 12 h of monitoring), the median of the whole threshold series is used.
# ==============================
dyn_series      = pd.Series(dynamic_scores, index=timestamps)
trailing_median = dyn_series.rolling(f'{REFERENCE_HOURS}h', min_periods=1).median()

dyn_thresh_raw = trailing_median + TRIGGER_DELTA
dyn_thresh_raw = dyn_thresh_raw.clip(upper=MAX_THRESHOLD)
dyn_thresh_raw.index = trailing_median.index + pd.Timedelta(hours=LAG_HOURS)
dyn_thresh_raw = dyn_thresh_raw[~dyn_thresh_raw.index.duplicated(keep='last')]

dyn_thresh = dyn_thresh_raw.reindex(timestamps, method='nearest', tolerance=pd.Timedelta('1h'))
dyn_thresh = dyn_thresh.fillna(dyn_thresh_raw.median())

# ==============================
# ANTIBIOTIC PERIODS AND EVALUATED DAYS
# inside_abx   : during antibiotic treatment (shown in grey in the figure)
# outside_excl : used for true negative / false positive days, i.e. after the
#                burn-in period and outside every interval from 24 h before a
#                culture to the end of its antibiotic course
# ==============================
inside_abx = np.zeros(len(timestamps), dtype=bool)
outside_excl = timestamps >= BURNIN_CUTOFF
for c in CULTURES:
    inside_abx |= (timestamps >= c['time']) & (timestamps <= c['abx_end'])
    outside_excl &= ~((timestamps >= c['window_start']) & (timestamps <= c['abx_end']))

# ==============================
# DOT COLOURS
# blue = below threshold, red = above threshold, grey = antibiotic treatment
# ==============================
def dot_colors(scores, thresh_vals, inside_abx_mask):
    above = scores > thresh_vals
    return np.where(inside_abx_mask, 'grey', np.where(above, 'red', 'blue'))

fixed_colors   = dot_colors(fixed_scores,   effective_fixed_threshold, inside_abx)
dynamic_colors = dot_colors(dynamic_scores, dyn_thresh.values,         inside_abx)

# ==============================
# EPISODE DETECTION
# An episode is detected (true positive) if at least one HRC value in its
# detection window exceeds the threshold; otherwise it is a false negative.
# ==============================
for c in EVALUATED_CULTURES:
    in_win = (timestamps >= c['window_start']) & (timestamps <= c['time'])
    c['fixed_detected'] = bool((fixed_scores[in_win] > effective_fixed_threshold).any())
    c['dyn_detected']   = bool((dynamic_scores[in_win] > dyn_thresh.values[in_win]).any())

# ==============================
# TRUE NEGATIVE AND FALSE POSITIVE DAYS
# Per calendar day, using only the evaluated hours of that day: a day with at
# least one HRC value above the threshold is a false positive day, otherwise
# a true negative day.
# ==============================
dates = pd.Series(pd.to_datetime(timestamps).date, index=timestamps)

def tn_fp_days(scores, thresh_vals, outside_mask):
    df = pd.DataFrame({'score': scores, 'thresh': thresh_vals,
                       'date': dates, 'outside': outside_mask},
                      index=timestamps)
    df = df[df['outside']]
    df['above'] = df['score'] > df['thresh']
    day_above = df.groupby('date')['above'].any()
    return day_above.index[~day_above], day_above.index[day_above]

fixed_TN,   fixed_FP   = tn_fp_days(fixed_scores,   np.full(len(timestamps), effective_fixed_threshold), outside_excl)
dynamic_TN, dynamic_FP = tn_fp_days(dynamic_scores, dyn_thresh.values,                       outside_excl)

# ==============================
# NUMBER OF HRC VALUES
# total            : all HRC values (including burn-in; used for the patient specific threshold)
# after_burnin     : HRC values after the burn-in period
# outside_days     : HRC values on true negative / false positive days
# detection_window : HRC values within the detection windows
# evaluated        : HRC values used for any performance measure (counted once)
# Both synthetic patients share the same timeline, so the counts apply to both.
# ==============================
detection_window_mask = np.zeros(len(timestamps), dtype=bool)
for c in EVALUATED_CULTURES:
    detection_window_mask |= (timestamps >= c['window_start']) & (timestamps <= c['time'])

hrc_counts = {
    'total': len(timestamps),
    'after_burnin': int((timestamps > BURNIN_CUTOFF).sum()),
    'outside_days': int(outside_excl.sum()),
    'detection_window': int(detection_window_mask.sum()),
    'evaluated': int((outside_excl | detection_window_mask).sum()),
}
print(f"\n{'='*46}")
print("  NUMBER OF HRC VALUES (single synthetic stay)")
print(f"{'='*46}")
for name, value in hrc_counts.items():
    print(f"  {name:<18} {value:>6}")

# ==============================
# PERFORMANCE MEASURES
# Episodes give the true positives and false negatives, days give the true
# negatives and false positives.
# ==============================
def compute_metrics(detections, TN_days, FP_days):
    TP = sum(detections)
    FN = len(detections) - TP
    FP = len(FP_days)
    TN = len(TN_days)
    precision   = TP / (TP + FP)  if (TP + FP) > 0 else float('nan')
    recall      = TP / (TP + FN)  if (TP + FN) > 0 else float('nan')
    specificity = TN / (TN + FP)  if (TN + FP) > 0 else float('nan')
    npv         = TN / (TN + FN)  if (TN + FN) > 0 else float('nan')
    return dict(TP=TP, FN=FN, FP=FP, TN=TN,
                precision=precision, recall=recall,
                specificity=specificity, npv=npv)

fixed_metrics   = compute_metrics([c['fixed_detected'] for c in EVALUATED_CULTURES], fixed_TN,   fixed_FP)
dynamic_metrics = compute_metrics([c['dyn_detected']   for c in EVALUATED_CULTURES], dynamic_TN, dynamic_FP)

def print_metrics(label, m):
    print(f"\n{'='*46}")
    print(f"  {label}")
    print(f"{'='*46}")
    print(f"  Confusion matrix:  TP={m['TP']}  FN={m['FN']}  FP={m['FP']}  TN={m['TN']}")
    print(f"  {'Metric':<30} {'Value':>8}")
    print(f"  {'-'*38}")
    for name, key in [
        ('Precision (PPV)',            'precision'),
        ('Recall (Sensitivity)',       'recall'),
        ('Specificity',                'specificity'),
        ('Negative Predictive Value',  'npv'),
    ]:
        val = m[key]
        if val != val:
            print(f"  {name:<30} {'N/A':>8}")
        else:
            print(f"  {name:<30} {val:>8.3f}")
    print()

print_metrics(f"Fixed threshold  (score > {effective_fixed_threshold})", fixed_metrics)
print_metrics(f"Dynamic threshold  ({REFERENCE_HOURS}h lagged median + {TRIGGER_DELTA}, capped at {MAX_THRESHOLD})", dynamic_metrics)

# ==============================================================
# AUC AND AVERAGE PRECISION OF THE RAW HRC INDEX (patient 1)
# These measures do not depend on a threshold. Positive class: the highest HRC
# value in each detection window. Negative class: the highest HRC value on
# each evaluated day (the same days as used for true negatives / false
# positives). With two episodes this only demonstrates the calculation.
# ==============================================================
def window_max_score(scores, times, window_start, t_culture):
    """Highest score within [window_start, t_culture]; NaN if the window holds no data."""
    mask = (times >= window_start) & (times <= t_culture)
    if not mask.any():
        return np.nan
    return scores[mask].max()


def compute_auc(scores, labels):
    """
    AUC as the probability that a random positive scores higher than a random
    negative (Mann-Whitney U, ties given average ranks). Gives the same result
    as sklearn.metrics.roc_auc_score.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(scores).rank(method='average').values
    sum_ranks_pos = ranks[labels == 1].sum()
    return (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def compute_roc_pr_curves(scores, labels):
    """
    ROC and precision-recall curves, one point per distinct score value
    (score >= value classified as positive; tied scores form one step).

    Returns a dict with fpr, tpr, precision, recall, thresholds, the average
    precision ('ap', computed as in sklearn.metrics.average_precision_score),
    the area under the ROC curve ('auc_trapezoid') and the prevalence, which
    is the chance level of the precision-recall curve. Returns None if one of
    the classes is empty.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(-scores, kind='mergesort')
    s_sorted = scores[order]
    y_sorted = labels[order]

    # Last index of each group of identical scores
    distinct_idx = np.where(np.diff(s_sorted))[0]
    end_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[end_idx]
    fps = (end_idx + 1) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    precision = tps / (tps + fps)
    recall = tps / n_pos
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    auc_trapezoid = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))

    return {
        'fpr': fpr,
        'tpr': tpr,
        'precision': precision,
        'recall': recall,
        'thresholds': s_sorted[end_idx],
        'ap': ap,
        'auc_trapezoid': auc_trapezoid,
        'prevalence': n_pos / (n_pos + n_neg),
        'n_pos': n_pos,
        'n_neg': n_neg,
    }


def bootstrap_auc_ci(pos_scores, neg_scores, n_bootstrap, seed, alpha=0.05):
    """
    95% percentile confidence intervals for the AUC and AP of a single stay,
    resampling the individual scores with replacement. In the paper the
    resampling unit is the patient (see the bootstrap section at the end).

    Returns ((auc_lower, auc_upper, auc_n_valid),
             (ap_lower, ap_upper, ap_n_valid)).
    """
    boot_rng = np.random.default_rng(seed)
    pos_scores = np.asarray(pos_scores, dtype=float)
    neg_scores = np.asarray(neg_scores, dtype=float)
    n_pos, n_neg = len(pos_scores), len(neg_scores)

    aucs, aps = [], []
    for _ in range(n_bootstrap):
        pos_sample = boot_rng.choice(pos_scores, size=n_pos, replace=True) if n_pos > 0 else np.array([])
        neg_sample = boot_rng.choice(neg_scores, size=n_neg, replace=True) if n_neg > 0 else np.array([])
        scores = np.concatenate([pos_sample, neg_sample])
        labels = np.concatenate([np.ones(len(pos_sample)), np.zeros(len(neg_sample))])
        aucs.append(compute_auc(scores, labels))
        curves_b = compute_roc_pr_curves(scores, labels)
        aps.append(curves_b['ap'] if curves_b is not None else np.nan)

    def _ci(values):
        values = np.asarray(values, dtype=float)
        valid = values[~np.isnan(values)]
        if valid.size == 0:
            return np.nan, np.nan, 0
        return (np.percentile(valid, 100 * (alpha / 2)),
                np.percentile(valid, 100 * (1 - alpha / 2)),
                valid.size)

    return _ci(aucs), _ci(aps)


single_stay_pos_scores = [
    window_max_score(fixed_scores, timestamps, c['window_start'], c['time'])
    for c in EVALUATED_CULTURES
]
single_stay_pos_scores = [s for s in single_stay_pos_scores if not np.isnan(s)]

single_stay_day_df = pd.DataFrame({'score': fixed_scores, 'date': dates}, index=timestamps)
single_stay_neg_scores = (
    single_stay_day_df[outside_excl].groupby('date')['score'].max().dropna().tolist()
)

single_stay_auc_scores = single_stay_pos_scores + single_stay_neg_scores
single_stay_auc_labels = [1] * len(single_stay_pos_scores) + [0] * len(single_stay_neg_scores)
single_stay_auc = compute_auc(single_stay_auc_scores, single_stay_auc_labels)
(
    (single_stay_auc_lower, single_stay_auc_upper, single_stay_auc_n_valid),
    (single_stay_ap_lower, single_stay_ap_upper, single_stay_ap_n_valid),
) = bootstrap_auc_ci(single_stay_pos_scores, single_stay_neg_scores, n_bootstrap=500, seed=SEED)

single_stay_curves = compute_roc_pr_curves(single_stay_auc_scores, single_stay_auc_labels)
single_stay_ap = single_stay_curves['ap'] if single_stay_curves is not None else np.nan
single_stay_prev = single_stay_curves['prevalence'] if single_stay_curves is not None else np.nan


def fmt_point_ci(point, lower, upper):
    point_str = f"{point:.3f}" if not np.isnan(point) else "N/A"
    ci_str = f"[{lower:.3f}, {upper:.3f}]" if not np.isnan(lower) else "[N/A]"
    return f"{point_str}   95% CI {ci_str}"


print(f"\n{'='*46}")
print("  AUC and AP (single synthetic stay, raw HRC index)")
print(f"{'='*46}")
print(f"  AUC: {fmt_point_ci(single_stay_auc, single_stay_auc_lower, single_stay_auc_upper)}   "
      f"(n positive={len(single_stay_pos_scores)}, "
      f"n negative={len(single_stay_neg_scores)}, n_valid={single_stay_auc_n_valid}/500)")
print(f"  AP:  {fmt_point_ci(single_stay_ap, single_stay_ap_lower, single_stay_ap_upper)}   "
      f"(chance level = prevalence {single_stay_prev:.3f}, n_valid={single_stay_ap_n_valid}/500)")
print("  Two episodes only: these values demonstrate the calculation and do not")
print("  estimate performance.")
print()

# ==============================
# FIGURE
# ==============================
fig, (ax_fixed, ax_dyn) = plt.subplots(
    2, 1, figsize=(16, 10), sharex=True,
)
fig.subplots_adjust(top=0.92, bottom=0.27, hspace=0.45, left=0.06, right=0.98)

# Fixed threshold: dashed line (both panels). Patient specific threshold:
# solid line (panel B only).
FIXED_LINE_STYLE = dict(color='black', linestyle='--', linewidth=1.4)
DYN_LINE_STYLE   = dict(color='black', linestyle='-', linewidth=1.6)

X_START = START_DATE
X_END   = START_DATE + pd.Timedelta(hours=N_HOURS)
X_START_NUM = mdates.date2num(X_START)


def day_number(x, pos=None):
    """Day of life (day 1 = first 24 h after birth), used for the x-axis labels."""
    return f'{int(np.floor(x - X_START_NUM)) + 1}'

for ax, scores, colors, thresh, TN_days, FP_days, detect_key, panel_label in [
    (ax_fixed,
     fixed_scores, fixed_colors, None,
     fixed_TN, fixed_FP, 'fixed_detected',
     'A   Synthetic patient 1: alarm on the fixed threshold (HRC index > 2)'),
    (ax_dyn,
     dynamic_scores, dynamic_colors, dyn_thresh,
     dynamic_TN, dynamic_FP, 'dyn_detected',
     'B   Synthetic patient 2 (elevated baseline HRC index): alarm on the patient specific threshold'),
]:
    # Burn-in period
    ax.axvspan(MONITORING_START, BURNIN_CUTOFF,
               color='lightgrey', alpha=0.5, zorder=0)

    # Detection windows (green = detected, red = missed) and culture times
    for c in CULTURES:
        if c in EVALUATED_CULTURES:
            shade = 'green' if c[detect_key] else 'red'
            ax.axvspan(c['window_start'], c['time'], color=shade, alpha=0.15, zorder=0)
        ax.axvline(x=c['time'], color='darkblue', linestyle=':', linewidth=2, zorder=5)

    # HRC values
    non_abx_mask = ~inside_abx
    ax.scatter(timestamps[non_abx_mask], scores[non_abx_mask],
               s=10, c=np.array(colors)[non_abx_mask], zorder=3)
    ax.scatter(timestamps[inside_abx], scores[inside_abx],
               s=10, color='grey', zorder=3)

    # Thresholds. In panel B the fixed threshold is shown for reference only;
    # dot colours, detection and day classification there follow the patient
    # specific threshold.
    ax.axhline(y=effective_fixed_threshold, zorder=4, **FIXED_LINE_STYLE)
    if thresh is not None:
        ax.plot(thresh.index, thresh.values, zorder=4, **DYN_LINE_STYLE)

    # True negative days
    if len(TN_days):
        tn_x = pd.to_datetime(TN_days) + pd.Timedelta(hours=12)
        ax.scatter(tn_x, np.zeros(len(tn_x)),
                   color='green', marker='|', s=300, linewidths=3, zorder=6)

    # False positive days
    if len(FP_days):
        fp_x = pd.to_datetime(FP_days) + pd.Timedelta(hours=12)
        ax.scatter(fp_x, np.zeros(len(fp_x)),
                   color='red', marker='|', s=300, linewidths=3, zorder=6)

    # Axes: gridlines at midnight, day of life labels at midday
    ax.set_title(panel_label, fontsize=11, fontweight='bold', loc='left', pad=6)
    ax.set_ylabel('HRC index', fontsize=10)
    ax.set_ylim(0, 7.1)
    ax.set_xlim(X_START, X_END)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=12))
    ax.xaxis.set_minor_formatter(plt.FuncFormatter(day_number))
    ax.tick_params(axis='x', which='minor', length=0, labelsize=9)
    ax.tick_params(axis='x', which='both', labelbottom=True)
    ax.set_xlabel('Day of life', fontsize=10)
    ax.grid(True, axis='x', which='major', linestyle='--', alpha=0.4)
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)

# Legend shared by both panels
legend_elements = [
    mlines.Line2D([], [], color='blue',  marker='o', linestyle='None',
                  markersize=5, label='HRC index: below alarm threshold (A: fixed, B: patient specific)'),
    mlines.Line2D([], [], color='red',   marker='o', linestyle='None',
                  markersize=5, label='HRC index: above alarm threshold (A: fixed, B: patient specific)'),
    mlines.Line2D([], [], color='grey',  marker='o', linestyle='None',
                  markersize=5, label='HRC index: antibiotic treatment period'),
    mlines.Line2D([], [], **FIXED_LINE_STYLE,
                  label=f'Fixed threshold (HRC index {effective_fixed_threshold}); in B shown for reference'),
    mlines.Line2D([], [], **DYN_LINE_STYLE,
                  label=f'Patient specific threshold ({REFERENCE_HOURS} h median + {TRIGGER_DELTA}, '
                        f'{LAG_HOURS} h lag; B only)'),
    mlines.Line2D([], [], color='darkblue', linestyle=':', linewidth=2,
                  label='Blood culture draw (sepsis episode)'),
    mpatches.Patch(color='lightgrey', alpha=0.6,
                   label=f'Excluded: first {BURNIN_HERO_HOURS} h of monitoring and postnatal age '
                         f'< {BURNIN_POSTNATAL_HOURS} h'),
    mpatches.Patch(color='green',     alpha=0.3,
                   label='Detection window: alarm raised (true positive)'),
    mpatches.Patch(color='red',       alpha=0.3,
                   label='Detection window: no alarm raised (false negative)'),
    mlines.Line2D([], [], color='green', marker='|', linestyle='None',
                  markersize=10, markeredgewidth=2.5, label='True negative'),
    mlines.Line2D([], [], color='red',   marker='|', linestyle='None',
                  markersize=10, markeredgewidth=2.5, label='False positive'),
]

fig.legend(
    handles=legend_elements,
    loc='lower center',
    ncol=2,
    fontsize=9,
    frameon=True,
    bbox_to_anchor=(0.5, 0.01),
)

plt.savefig(OUTPUT_DIR / f'{PLOT_STEM}.pdf', bbox_inches='tight')
plt.savefig(OUTPUT_DIR / f'{PLOT_STEM}.png', dpi=PLOT_DPI, bbox_inches='tight')
print(f"Figure saved to {OUTPUT_DIR} as {PLOT_STEM}.pdf and {PLOT_STEM}.png ({PLOT_DPI} dpi)")
plt.show()

# ==============================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# In the paper, 95% confidence intervals are obtained with a patient-level
# bootstrap, stratified by whether a patient had a sepsis episode: within
# each group, patients are resampled with replacement and the performance
# measures are recalculated, using the same resample for both thresholds.
# This section runs that procedure on a small simulated population of 6
# patients with and 6 without sepsis. Detection outcomes and scores are drawn
# at random, so the resulting values only illustrate the procedure.
# ==============================================================
N_SIM_CASES    = 6
N_SIM_CONTROLS = 6
N_BOOTSTRAP    = 500   # the paper uses 2000
CI_ALPHA       = 0.05


def calc_metrics(TP, FN, FP, TN):
    precision   = TP / (TP + FP) if (TP + FP) > 0 else np.nan
    recall      = TP / (TP + FN) if (TP + FN) > 0 else np.nan
    specificity = TN / (TN + FP) if (TN + FP) > 0 else np.nan
    npv         = TN / (TN + FN) if (TN + FN) > 0 else np.nan
    return precision, recall, specificity, npv


def build_sim_population(rng):
    """
    Simulated patients, one record each:
      sepsis_positive  : whether the patient had at least one sepsis episode
      episode_outcomes : (detected with fixed threshold, detected with patient
                         specific threshold) for each episode
      fixed_TN/FP, dyn_TN/FP : number of true negative / false positive days
      auc_pos_scores   : highest HRC value in each detection window
      auc_neg_scores   : highest HRC value on each evaluated day
    """
    records = []
    for _ in range(N_SIM_CASES):
        n_episodes = rng.choice([1, 1, 1, 2])  # mostly one episode, sometimes two
        episode_outcomes = [
            (bool(rng.random() < 0.55), bool(rng.random() < 0.75))
            for _ in range(n_episodes)
        ]
        auc_pos_scores = list(rng.normal(4.5, 1.0, size=n_episodes))
        auc_neg_scores = list(rng.normal(2.5, 1.0, size=int(rng.integers(3, 10))))
        records.append({
            'sepsis_positive': True,
            'episode_outcomes': episode_outcomes,
            'fixed_TN': int(rng.integers(3, 10)),
            'fixed_FP': int(rng.integers(0, 2)),
            'dyn_TN':   int(rng.integers(3, 10)),
            'dyn_FP':   int(rng.integers(0, 2)),
            'auc_pos_scores': auc_pos_scores,
            'auc_neg_scores': auc_neg_scores,
        })
    for _ in range(N_SIM_CONTROLS):
        auc_neg_scores = list(rng.normal(2.0, 1.0, size=int(rng.integers(8, 16))))
        records.append({
            'sepsis_positive': False,
            'episode_outcomes': [],
            'fixed_TN': int(rng.integers(8, 16)),
            'fixed_FP': int(rng.integers(0, 3)),
            'dyn_TN':   int(rng.integers(8, 16)),
            'dyn_FP':   int(rng.integers(0, 3)),
            'auc_pos_scores': [],
            'auc_neg_scores': auc_neg_scores,
        })
    return records


def run_stratified_bootstrap(patient_records, n_bootstrap, seed):
    """
    Resample patients with replacement within the sepsis and non-sepsis
    groups, and recalculate precision, recall, specificity and NPV for both
    thresholds on each resample.
    """
    boot_rng = np.random.default_rng(seed)
    positive = [r for r in patient_records if r['sepsis_positive']]
    negative = [r for r in patient_records if not r['sepsis_positive']]
    n_pos, n_neg = len(positive), len(negative)

    results = {
        'fixed':   {'precision': [], 'recall': [], 'specificity': [], 'npv': []},
        'dynamic': {'precision': [], 'recall': [], 'specificity': [], 'npv': []},
    }
    for _ in range(n_bootstrap):
        pos_idx = boot_rng.integers(0, n_pos, n_pos) if n_pos > 0 else np.array([], dtype=int)
        neg_idx = boot_rng.integers(0, n_neg, n_neg) if n_neg > 0 else np.array([], dtype=int)
        sample = [positive[i] for i in pos_idx] + [negative[i] for i in neg_idx]

        for key in ('fixed', 'dynamic'):
            TP = FN = FP = TN = 0
            for record in sample:
                for fixed_det, dyn_det in record['episode_outcomes']:
                    detected = fixed_det if key == 'fixed' else dyn_det
                    TP += int(detected)
                    FN += int(not detected)
                TN += record['fixed_TN'] if key == 'fixed' else record['dyn_TN']
                FP += record['fixed_FP'] if key == 'fixed' else record['dyn_FP']
            precision, recall, specificity, npv = calc_metrics(TP, FN, FP, TN)
            results[key]['precision'].append(precision)
            results[key]['recall'].append(recall)
            results[key]['specificity'].append(specificity)
            results[key]['npv'].append(npv)

    for key in ('fixed', 'dynamic'):
        for metric in ('precision', 'recall', 'specificity', 'npv'):
            results[key][metric] = np.array(results[key][metric], dtype=float)
    return results


def run_auc_bootstrap(patient_records, n_bootstrap, seed):
    """
    Same resampling as run_stratified_bootstrap, recalculating the AUC and AP
    of the pooled scores on each resample. Returns {'auc': array, 'ap': array}.
    """
    boot_rng = np.random.default_rng(seed)
    positive = [r for r in patient_records if r['sepsis_positive']]
    negative = [r for r in patient_records if not r['sepsis_positive']]
    n_pos, n_neg = len(positive), len(negative)

    aucs, aps = [], []
    for _ in range(n_bootstrap):
        pos_idx = boot_rng.integers(0, n_pos, n_pos) if n_pos > 0 else np.array([], dtype=int)
        neg_idx = boot_rng.integers(0, n_neg, n_neg) if n_neg > 0 else np.array([], dtype=int)
        sample = [positive[i] for i in pos_idx] + [negative[i] for i in neg_idx]

        scores, labels = [], []
        for record in sample:
            scores.extend(record['auc_pos_scores'])
            labels.extend([1] * len(record['auc_pos_scores']))
            scores.extend(record['auc_neg_scores'])
            labels.extend([0] * len(record['auc_neg_scores']))
        aucs.append(compute_auc(scores, labels))
        curves_b = compute_roc_pr_curves(scores, labels)
        aps.append(curves_b['ap'] if curves_b is not None else np.nan)
    return {'auc': np.array(aucs, dtype=float), 'ap': np.array(aps, dtype=float)}


def percentile_ci(values, alpha):
    """Percentile confidence interval; resamples where the measure is undefined (NaN) are left out."""
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan, np.nan, 0
    lower = np.percentile(vals, 100 * (alpha / 2))
    upper = np.percentile(vals, 100 * (1 - alpha / 2))
    return lower, upper, vals.size


def sim_point_estimate(patient_records, key):
    """Point estimate on the full (not resampled) population."""
    TP = FN = FP = TN = 0
    for record in patient_records:
        for fixed_det, dyn_det in record['episode_outcomes']:
            detected = fixed_det if key == 'fixed' else dyn_det
            TP += int(detected)
            FN += int(not detected)
        TN += record['fixed_TN'] if key == 'fixed' else record['dyn_TN']
        FP += record['fixed_FP'] if key == 'fixed' else record['dyn_FP']
    return calc_metrics(TP, FN, FP, TN)


sim_records = build_sim_population(rng)
sim_bootstrap = run_stratified_bootstrap(sim_records, n_bootstrap=N_BOOTSTRAP, seed=SEED)

print(f"\n{'='*55}")
print("BOOTSTRAP CONFIDENCE INTERVALS (simulated population)")
print(f"  {N_SIM_CASES} patients with sepsis, {N_SIM_CONTROLS} without, "
      f"n_bootstrap={N_BOOTSTRAP}, seed={SEED}")
print(f"{'='*55}")
for key, label in [('fixed', 'Fixed threshold'), ('dynamic', 'Dynamic threshold')]:
    point = sim_point_estimate(sim_records, key)
    print(f"\n  -- {label} --")
    for metric_name, point_val in zip(('precision', 'recall', 'specificity', 'npv'), point):
        lower, upper, n_valid = percentile_ci(sim_bootstrap[key][metric_name], CI_ALPHA)
        point_str = f"{point_val:.3f}" if not np.isnan(point_val) else "N/A"
        ci_str = f"[{lower:.3f}, {upper:.3f}]" if not np.isnan(lower) else "[N/A]"
        print(f"    {metric_name:<12} {point_str:>8}   95% CI {ci_str}   (n_valid={n_valid}/{N_BOOTSTRAP})")

# AUC and AP of the pooled scores, with the same bootstrap procedure
sim_auc_scores, sim_auc_labels = [], []
for r in sim_records:
    sim_auc_scores.extend(r['auc_pos_scores'])
    sim_auc_labels.extend([1] * len(r['auc_pos_scores']))
    sim_auc_scores.extend(r['auc_neg_scores'])
    sim_auc_labels.extend([0] * len(r['auc_neg_scores']))

sim_auc_point = compute_auc(sim_auc_scores, sim_auc_labels)
sim_auc_ap_bootstrap = run_auc_bootstrap(sim_records, n_bootstrap=N_BOOTSTRAP, seed=SEED)
sim_auc_lower, sim_auc_upper, sim_auc_n_valid = percentile_ci(sim_auc_ap_bootstrap['auc'], CI_ALPHA)

sim_curves = compute_roc_pr_curves(sim_auc_scores, sim_auc_labels)
sim_ap_point = sim_curves['ap'] if sim_curves is not None else np.nan
sim_prevalence = sim_curves['prevalence'] if sim_curves is not None else np.nan
sim_ap_lower, sim_ap_upper, sim_ap_n_valid = percentile_ci(sim_auc_ap_bootstrap['ap'], CI_ALPHA)

print(f"\n  -- AUC and AP (raw HRC index) --")
print(f"    AUC: {fmt_point_ci(sim_auc_point, sim_auc_lower, sim_auc_upper)}   "
      f"(n_valid={sim_auc_n_valid}/{N_BOOTSTRAP})")
print(f"    AP:  {fmt_point_ci(sim_ap_point, sim_ap_lower, sim_ap_upper)}   "
      f"(chance level = prevalence {sim_prevalence:.3f}, n_valid={sim_ap_n_valid}/{N_BOOTSTRAP})")
print(f"{'='*55}")
