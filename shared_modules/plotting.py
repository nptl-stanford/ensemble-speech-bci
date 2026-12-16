import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd
from matplotlib.transforms import blended_transform_factory
from .stats import permutation_test, bootstrap_ci
from .edit_distance import edit_distance
from scipy import stats

def plot_line(ax, x, y, err_low, err_high, color, label, la=0.8, alpha=0.4):
    ax.plot(
        x, y, 'o-', lw=2.0, color=color, label=label,
        markerfacecolor='none', markeredgecolor=color,
        markeredgewidth=2.0, markersize=9, alpha=la, zorder=3
    )
    # semi-transparent CIs
    ax.errorbar(
        x, y, yerr=[err_low, err_high], fmt='none', ecolor=color,
        elinewidth=2.0, alpha=alpha, capsize=0
    )

def p2stars(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return ''

def fmt_pct(x):
    return f"{100*x:.1f}%"

def fmt_ci(ci):
    return f"[{100*ci[0]:.1f}%, {100*ci[1]:.1f}%]"

def fmt_p(p):
    if p < 0.0001:
        return "<0.0001"
    elif p < 0.001:
        return f"{p:.1e}"
    else:
        return f"{p:.3f}"

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, mannwhitneyu

def _make_half_violin(
    ax,
    data,
    pos,
    width,
    side,
    color,
    alpha,
    bw_method,
    statistic=np.median
):

    data_min = np.min(data)
    data_max = np.max(data)
    data_range = data_max - data_min

    if data_range == 0:
        pad = max(abs(data_min) * 0.05, 1e-3)
        y_low = max(0.0, data_min - pad)
        y_high = data_max + pad
        if y_high <= y_low:
            y_high = y_low + pad
        ys = np.linspace(y_low, y_high, 400)
        dens = np.exp(-0.5 * ((ys - data_min) / pad) ** 2)

    else:
        pad = data_range * 0.10
        y_low = max(0.0, data_min - pad)
        y_high = data_max + pad
        ys = np.linspace(y_low, y_high, 400)
        kde = gaussian_kde(data, bw_method=bw_method)
        dens = kde(ys)
    dens = dens / np.max(dens)

    if side == "left":
        x_outer = pos - dens * width / 2
        x_inner = np.full_like(ys, pos)

        ax.fill_betweenx(
            ys,
            x_outer,
            x_inner,
            color=color,
            alpha=alpha,
            linewidth=1.2,
        )

    elif side == "right":
        x_inner = np.full_like(ys, pos)
        x_outer = pos + dens * width / 2

        ax.fill_betweenx(
            ys,
            x_inner,
            x_outer,
            color=color,
            alpha=alpha,
            linewidth=1.2,
        )

    else:
        raise ValueError("side must be 'left' or 'right'.")

    y_median = statistic(data)
    y_median_for_plot = max(0.0, y_median)

    idx = np.searchsorted(ys, y_median_for_plot)
    idx = np.clip(idx, 1, len(ys) - 1)
    x_lo = np.interp(y_median_for_plot, ys[idx - 1:idx + 1], x_inner[idx - 1:idx + 1])
    x_hi = np.interp(y_median_for_plot, ys[idx - 1:idx + 1], x_outer[idx - 1:idx + 1])
    if side == "left":
        x_start, x_end = x_hi, x_lo
    else:
        x_start, x_end = x_lo, x_hi

    ax.hlines(
        y_median_for_plot,
        x_start,
        x_end,
        color=color,
        linestyle="-",
        lw=2.0,
        alpha=0.95,
    )

    return y_median

def plot_two_list_violin(
    list_a,
    list_b,
    label_a="List A",
    label_b="List B",
    y_label="Time to completion (s)",
    x_label="",
    title=None,
    color_a="black",
    color_b="black",
    alpha_a=0.55,
    alpha_b=0.55,
    linealpha_a=0.7,
    linealpha_b=0.7,
    width=0.8,
    bw_method=0.25,
    ylim=None,
    yticks=None,
    figsize=(2.2, 3.5),
    dpi=1200,
    show_significance=True,
    p_value=None,
    test="paired_permutation",
    n_permutations=10000,
    random_state=0,
    alternative="two-sided", 
    star_y=None,
    star_fontsize=12,
    bracket_lw=1.5,
    ax=None
):  
    def _compute_pvalue(a, b):
        if p_value is not None:
            return float(p_value)
        if test is None:
            return None
        len_a = np.ones(len(a), dtype=float)
        len_b = np.ones(len(b), dtype=float)

        if test == "paired_permutation":
            if len(a) != len(b):
                raise ValueError("Paired permutation test requires list_a and list_b to have the same length.")

            if alternative == "two-sided":
                _, p = permutation_test(
                    a,
                    len_a,
                    b,
                    len_b,
                    n_permutations=n_permutations,
                    two_sided=True,
                    paired=True,
                    seed=random_state,
                )

            elif alternative == "greater":
                _, p = permutation_test(
                    a,
                    len_a,
                    b,
                    len_b,
                    n_permutations=n_permutations,
                    two_sided=False,
                    paired=True,
                    seed=random_state,
                )

            elif alternative == "less":
                _, p = permutation_test(
                    b,
                    len_b,
                    a,
                    len_a,
                    n_permutations=n_permutations,
                    two_sided=False,
                    paired=True,
                    seed=random_state,
                )

            else:
                raise ValueError("alternative must be 'two-sided', 'greater', or 'less'.")
            return float(p)

        elif test == "permutation":
            if alternative == "two-sided":
                _, p = permutation_test(
                    a,
                    len_a,
                    b,
                    len_b,
                    n_permutations=n_permutations,
                    two_sided=True,
                    paired=False,
                    seed=random_state,
                )

            elif alternative == "greater":
                _, p = permutation_test(
                    a,
                    len_a,
                    b,
                    len_b,
                    n_permutations=n_permutations,
                    two_sided=False,
                    paired=False,
                    seed=random_state,
                )
            elif alternative == "less":
                _, p = permutation_test(
                    b,
                    len_b,
                    a,
                    len_a,
                    n_permutations=n_permutations,
                    two_sided=False,
                    paired=False,
                    seed=random_state,
                )
            else:
                raise ValueError("alternative must be 'two-sided', 'greater', or 'less'.")
            return float(p)
        
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        fig = ax.figure
    pos = 1
    median_b = _make_half_violin(
        ax=ax,
        data=list_b,
        pos=pos,
        width=width,
        side="left",
        color=color_b,
        alpha=alpha_b,
        bw_method=bw_method,
    )
    median_a = _make_half_violin(
        ax=ax,
        data=list_a,
        pos=pos,
        width=width,
        side="right",
        color=color_a,
        alpha=alpha_a,
        bw_method=bw_method,
    )


    ax.set_xticks([pos])
    if x_label is None or x_label == "":
        x_tick_label = f"{label_a} | {label_b}"
        x_axis_label = ""
    else:
        x_tick_label = ""
        x_axis_label = x_label

    ax.set_xticklabels([x_tick_label])
    ax.set_ylabel(y_label, fontsize=14)
    ax.set_xlabel(x_axis_label, fontsize=14)

    if title is not None:
        ax.set_title(title, fontsize=14)
    data_max = max(np.max(list_a), np.max(list_b))
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        if show_significance:
            ax.set_ylim(0, data_max * 1.18 if data_max > 0 else 1.0,)
        else:
            ax.set_ylim(bottom=0)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_xlim(0.4, 1.6)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(1.75)

    ax.tick_params(
        width=1.2,
        length=5,
        labelsize=14,
        direction="in",
    )

    ax.set_facecolor("white")

    mean_a = np.mean(list_a)
    mean_b = np.mean(list_b)

    ax.axhline(
        mean_a,
        color=color_a,
        linestyle="--",
        lw=1.8,
        alpha=linealpha_a,
    )
    ax.axhline(
        mean_b,
        color=color_b,
        linestyle="--",
        lw=1.8,
        alpha=linealpha_b,
    )

    computed_p = None
    stars = None
    if show_significance:
        computed_p = _compute_pvalue(list_a, list_b)
        stars = p2stars(computed_p)

        y_min, y_max = ax.get_ylim()
        y_range = y_max - y_min

        if star_y is None:
            y = y_min + 0.92 * y_range
        else:
            y = star_y

        bracket_height = 0.025 * y_range

        x_left = pos - width / 2
        x_right = pos + width / 2

        ax.plot(
            [x_left, x_right],
            [y + bracket_height, y + bracket_height],
            color="black",
            lw=bracket_lw,
            clip_on=False,
        )

        # Only write text if significant.
        # p2stars() returns "" for p >= 0.05.
        if stars:
            ax.text(
                pos,
                y + bracket_height,
                stars,
                ha="center",
                va="bottom",
                fontsize=star_fontsize,
                color="black",
            )

    if standalone:
        fig.tight_layout()
        plt.show()

    return {
        "median_a": float(median_a),
        "median_b": float(median_b),
        "mean_a": float(mean_a),
        "mean_b": float(mean_b),
        "n_a": int(len(list_a)),
        "n_b": int(len(list_b)),
        "p_value": (None if computed_p is None else float(computed_p)),
        "stars": stars,
    }

def plot_two_list_multi_violin(
    list_a,
    list_b,
    session_labels=None,
    global_a=None,
    global_b=None,
    y_label="Time to final prediction (s)",
    x_label="Post-implant day (Simulated)",
    color_a="#DC352F",
    color_b="black",
    alpha_a=0.5,
    alpha_b=0.6,
    linealpha_a=0.9,
    linealpha_b=0.7,
    width=0.8,
    bw_method=0.25,
    statistic=np.mean,
    ylim=(0, 28),
    yticks=None,
    figsize=(4.0, 4.0),
    dpi=1200,
    paired=False,
    n_permutations=10000,
    random_state=0,
    show_significance=True,
    show_global_significance=True,
    show_global_means=True,
    day_y=23.5,
    global_y=25.6,
    half_span=0.32,
    star_fontsize=12,
    ax=None,
    **kwargs
):
    """A goes on the right, B on the left. Permutation tests compare means."""
    if len(list_a) != len(list_b):
        raise ValueError("list_a and list_b must have the same number of sessions.")

    positions = np.arange(1, len(list_a) + 1)
    session_labels = positions if session_labels is None else session_labels
    global_a = np.concatenate(list_a) if global_a is None else np.asarray(global_a)
    global_b = np.concatenate(list_b) if global_b is None else np.asarray(global_b)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        fig = ax.figure

    for pos, a, b in zip(positions, list_a, list_b):
        _make_half_violin(ax, np.asarray(a), pos, width, "right", color_a, alpha_a, bw_method, statistic=statistic)
        _make_half_violin(ax, np.asarray(b), pos, width, "left", color_b, alpha_b, bw_method, statistic=statistic)

    if show_global_means:
        ax.axhline(np.mean(global_a), color=color_a, linestyle="--", lw=1.8, alpha=linealpha_a)
        ax.axhline(np.mean(global_b), color=color_b, linestyle="--", lw=1.8, alpha=linealpha_b)

    def _test_and_bracket(a, b, x1, x2, y):
        _, p = permutation_test(
            np.asarray(a), np.ones(len(a)), np.asarray(b), np.ones(len(b)),
            n_permutations=n_permutations, two_sided=True,
            paired=paired, seed=random_state,
        )
        ax.plot([x1, x2], [y, y], color="black", lw=1.4, clip_on=False)
        stars = p2stars(p)
        if stars:
            ax.text((x1 + x2) / 2, y + 0.05, stars, ha="center", va="bottom", fontsize=star_fontsize, clip_on=False)
        return float(p)

    day_pvals = []
    global_pval = None

    if show_significance:
        for pos, a, b in zip(positions, list_a, list_b):
            p = _test_and_bracket(a, b, pos - half_span, pos + half_span, day_y)
            day_pvals.append(p)

        if show_global_significance:
            global_pval = _test_and_bracket(global_a, global_b, positions[0] - half_span, positions[-1] + half_span, global_y)

    ax.set_xticks(positions)
    ax.set_xticklabels(session_labels)
    ax.set_ylabel(y_label, fontsize=15)
    ax.set_xlabel(x_label, fontsize=15)
    if yticks is not None:
        ax.set_yticks(yticks)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlim(0.5, len(list_a) + 0.5)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(1.75)
    ax.tick_params(width=1.2, length=5, labelsize=14, direction="in")
    ax.set_facecolor("white")

    if standalone:
        fig.tight_layout()
        plt.show()

    return {
        "fig": fig,
        "ax": ax,
        "day_pvals": day_pvals,
        "global_pval": global_pval,
        "day_means_a": [float(np.mean(a)) for a in list_a],
        "day_means_b": [float(np.mean(b)) for b in list_b],
        "global_mean_a": float(np.mean(global_a)),
        "global_mean_b": float(np.mean(global_b)),
    }

def summarize_wer(final, title, ensemble_key, sessions=[1297, 1302, 1304], online=True):
    baseline_edits_by_session = []; baseline_words_by_session = []
    ensemble_edits_by_session = []; ensemble_words_by_session = []
    results = []

    for session in sessions:
        day = final.loc[final["post_implant_day"].eq(session) & final['mistrial'].eq(0)]

        baseline = day.loc[day["decoder_type"].eq("baseline")] if online else day
        ensemble = day.loc[day["decoder_type"].eq("ensemble")] if online else day

        baseline_edits, baseline_words = edit_distance(
            baseline["cue_sentence"].tolist(),
            baseline["baseline_transcriptions_1"].tolist(), 
            return_sum=False
        )
        baseline_edits_by_session.append(baseline_edits)
        baseline_words_by_session.append(baseline_words)
        baseline_wer, baseline_ci = bootstrap_ci(baseline_edits, total=baseline_words)

        ensemble_edits, ensemble_words = edit_distance(
            ensemble["cue_sentence"].tolist(),
            ensemble[ensemble_key].tolist(), 
            return_sum=False
        )
        ensemble_edits_by_session.append(ensemble_edits)
        ensemble_words_by_session.append(ensemble_words)
        ensemble_wer, ensemble_ci = bootstrap_ci(ensemble_edits, total=ensemble_words)

        _, p = permutation_test(baseline_edits, baseline_words, ensemble_edits, ensemble_words, paired=not online, seed=42)
        results.append((session, baseline_wer, baseline_ci, ensemble_wer, ensemble_ci, p))

    all_baseline_edits = np.concatenate(baseline_edits_by_session)
    all_baseline_words = np.concatenate(baseline_words_by_session)
    all_ensemble_edits = np.concatenate(ensemble_edits_by_session)
    all_ensemble_words = np.concatenate(ensemble_words_by_session)

    baseline_total, baseline_total_ci = bootstrap_ci(all_baseline_edits, total=all_baseline_words)
    ensemble_total, ensemble_total_ci = bootstrap_ci(all_ensemble_edits, total=all_ensemble_words)

    _, total_p = permutation_test(all_baseline_edits, all_baseline_words, all_ensemble_edits, all_ensemble_words, paired=not online, seed=42)

    print(f"\n{title}")
    print("-" * 90)
    for session, baseline_wer, baseline_ci, ensemble_wer, ensemble_ci, p in results:
        print(
            f"Post-implant day {session}: "
            f"Baseline WER = {fmt_pct(baseline_wer)} "
            f"(95% CI {fmt_ci(baseline_ci)}); "
            f"Ensemble WER = {fmt_pct(ensemble_wer)} "
            f"(95% CI {fmt_ci(ensemble_ci)}); "
            f"p = {fmt_p(p)}"
        )
    print("-" * 90)
    print(
        f"Overall: "
        f"Baseline WER = {fmt_pct(baseline_total)} "
        f"(95% CI {fmt_ci(baseline_total_ci)}); "
        f"Ensemble WER = {fmt_pct(ensemble_total)} "
        f"(95% CI {fmt_ci(ensemble_total_ci)}); "
        f"{100 * (baseline_total - ensemble_total):.1f} pp improvement; "
        f"p = {fmt_p(total_p)}"
    )

    return {
        'per_session': results,
        'baseline_total': baseline_total,
        'baseline_total_ci': baseline_total_ci,
        'ensemble_total': ensemble_total,
        'ensemble_total_ci': ensemble_total_ci,
        'improvement_pp': 100 * (baseline_total - ensemble_total),
        'total_p': total_p,
    }

def summarize_wpm(final, title="Attempted speech speed summary statistics", sessions=[1297, 1302, 1304]):
    baseline_words_by_session = []; baseline_minutes_by_session = []
    ensemble_words_by_session = []; ensemble_minutes_by_session = []
    results = []

    for session in sessions:
        day = final.loc[final["post_implant_day"].eq(session) & final['mistrial_wpm'].eq(0)]

        baseline = day.loc[day["decoder_type"].eq("baseline")]
        ensemble = day.loc[day["decoder_type"].eq("ensemble")]

        baseline_words = baseline["cue_sentence"].str.split().str.len()
        baseline_minutes = baseline["speech_duration_s"].div(60)
        baseline_words_by_session.append(baseline_words)
        baseline_minutes_by_session.append(baseline_minutes)

        ensemble_words = ensemble["cue_sentence"].str.split().str.len()
        ensemble_minutes = ensemble["speech_duration_s"].div(60)
        ensemble_words_by_session.append(ensemble_words)
        ensemble_minutes_by_session.append(ensemble_minutes)

        baseline_wpm, baseline_ci = bootstrap_ci(baseline_words, total=baseline_minutes)
        ensemble_wpm, ensemble_ci = bootstrap_ci(ensemble_words, total=ensemble_minutes)

        _, p = permutation_test(baseline_words, baseline_minutes, ensemble_words, ensemble_minutes, paired=False, seed=42)
        results.append((session, baseline_wpm, baseline_ci, ensemble_wpm, ensemble_ci, p))

    all_baseline_words = np.concatenate(baseline_words_by_session)
    all_baseline_minutes = np.concatenate(baseline_minutes_by_session)
    all_ensemble_words = np.concatenate(ensemble_words_by_session)
    all_ensemble_minutes = np.concatenate(ensemble_minutes_by_session)

    baseline_total, baseline_total_ci = bootstrap_ci(all_baseline_words, total=all_baseline_minutes)
    ensemble_total, ensemble_total_ci = bootstrap_ci(all_ensemble_words, total=all_ensemble_minutes)
    _, total_p = permutation_test(all_baseline_words, all_baseline_minutes, all_ensemble_words, all_ensemble_minutes, paired=False, seed=42)

    print(f"\n{title}")
    print("-" * 90)
    for i, (session, baseline_wpm, baseline_ci, ensemble_wpm, ensemble_ci, p) in enumerate(results):
        average_wpm = (baseline_words_by_session[i].sum() + ensemble_words_by_session[i].sum()) / (baseline_minutes_by_session[i].sum() + ensemble_minutes_by_session[i].sum())
        print(
            f"Post-implant day {session}: Average WPM = {average_wpm:.1f} "
            f"(Baseline WPM = {baseline_wpm:.1f}; Ensemble WPM = {ensemble_wpm:.1f}; p = {fmt_p(p)})"
        )
    print("-" * 90)
    average_total_wpm = (all_baseline_words.sum() + all_ensemble_words.sum()) / (all_baseline_minutes.sum() + all_ensemble_minutes.sum())
    print(
        f"Overall: Average WPM = {average_total_wpm:.1f} "
        f"(Baseline WPM = {baseline_total:.1f}; Ensemble WPM = {ensemble_total:.1f}; p = {fmt_p(total_p)})"
    )

    return {
        'per_session': results,
        'baseline_total': baseline_total,
        'baseline_total_ci': baseline_total_ci,
        'ensemble_total': ensemble_total,
        'ensemble_total_ci': ensemble_total_ci,
        'total_p': total_p,
    }

def plot_summary(results, ylabel="Word error rate (%)", scale=100, ylim=(0, 60), figsize=(4.5, 4.0), offsets=(0, 0.02, 0.02), total_offset=0, stars_y=4, dpi=1200, yticks=None):
    session_days = [str(row[0]) for row in results['per_session']]
    baseline_acc = np.asarray([row[1] for row in results['per_session']])
    baseline_cis = np.asarray([row[2] for row in results['per_session']])
    ensemble_acc = np.asarray([row[3] for row in results['per_session']])
    ensemble_cis = np.asarray([row[4] for row in results['per_session']])
    p_values = [row[5] for row in results['per_session']]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    x = np.arange(len(session_days))
    offsets = np.asarray(offsets)
    x_point = x[-1] + 0.7

    plot_line(
        ax, x - offsets,
        scale * baseline_acc,
        scale * (baseline_acc - baseline_cis[:, 0]),
        scale * (baseline_cis[:, 1] - baseline_acc),
        'black', 'baseline RNN'
    )
    plot_line(
        ax, x + offsets,
        scale * ensemble_acc,
        scale * (ensemble_acc - ensemble_cis[:, 0]),
        scale * (ensemble_cis[:, 1] - ensemble_acc),
        '#DC352F', 'ensemble', alpha=0.6, la=1.0
    )

    for decoder, color, alpha in [('baseline', 'black', 0.4), ('ensemble', '#DC352F', 0.6)]:
        total = results[f'{decoder}_total']
        ci = results[f'{decoder}_total_ci']
        total_x = x_point - total_offset if decoder == 'baseline' else x_point + total_offset

        ax.plot(total_x, scale * total, 'o', color=color, markerfacecolor='none', markeredgecolor=color, markeredgewidth=2.0, markersize=8)
        ax.errorbar(
            total_x, scale * total,
            yerr=[[scale * (total - ci[0])], [scale * (ci[1] - total)]],
            fmt='none', ecolor=color, elinewidth=2.0, alpha=alpha, capsize=0
        )

    for i, p in enumerate(p_values):
        ax.text(x[i], stars_y, p2stars(p), fontsize=15, ha='center', va='center')
    ax.text(x_point, stars_y, p2stars(results['total_p']), fontsize=15, ha='center', va='center')

    ax.set_ylabel(ylabel, fontsize=15)
    ax.set_xlabel("Post-implant day", fontsize=15)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.25, x_point + 0.2)
    ax.set_xticks(list(x) + [x_point])
    ax.set_xticklabels(session_days + ['Total'])

    ax.grid(False)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_linewidth(1.75)

    ax.tick_params(width=1.2, length=5, labelsize=14, direction='in')
    ax.set_facecolor('white')

    trans = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([x[-1] + 0.33, x[-1] + 0.48], [0, 0], transform=trans, color='white', lw=5.0, solid_capstyle='butt', clip_on=False, zorder=20)

    fig.tight_layout()
    plt.show()
    return fig, ax

def plot_per_comparison(baseline_per, ensemble_per, participant="t16", alpha=0.05, figsize=None, ylim=None, yticks=[0, 5, 10, 15, 20, 25, 30], seed=0):
    d = {"baseline": baseline_per, "ensemble": ensemble_per}
    order = ["baseline", "ensemble"]

    colors = {"baseline": "black", "ensemble": "#CB4439"}
    dotcolors = {"baseline": "black", "ensemble": "#DB3731"}
    alphas = {"baseline": 0.5, "ensemble": 0.65}
    dotalphas = {"baseline": 0.68, "ensemble": 1.0}

    titles = {"t16": "T16\n", "t12_all": "T12\nleft + right", "t12": "T12 left\n(Brain-to-Text '24)", "t15": "T15\n(Brain-to-Text '25)"}
    default_figsizes = {"t16": (2, 3), "t12_all": (2.3, 3), "t12": (2, 3)}

    title = titles.get(participant, participant)
    if figsize is None:
        figsize = default_figsizes.get(participant, (2, 3))

    spacing = 0.78
    bar_w = 0.55
    jitter = 0.18
    dot_size = 20

    def mean_ci(vals):
        vals = np.asarray(vals, dtype=float)
        n = len(vals)
        m = float(vals.mean())
        if n < 2:
            return m, np.nan
        se = float(vals.std(ddof=1) / np.sqrt(n))
        tcrit = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
        return m, tcrit * se

    keys = [k for k in order if len(d.get(k, [])) > 0]
    if not keys:
        raise ValueError("No non-empty PER groups provided.")

    means = np.array([mean_ci(d[k])[0] for k in keys], dtype=float)
    cis = np.array([mean_ci(d[k])[1] for k in keys], dtype=float)
    x = np.arange(len(keys)) * spacing

    fig, ax = plt.subplots(figsize=figsize, dpi=1200)

    bars = ax.bar(x, means, width=bar_w, color=[colors[k] for k in keys], edgecolor=[colors[k] for k in keys], linewidth=2, zorder=1)
    for bar, k in zip(bars, keys):
        bar.set_alpha(alphas[k])

    ax.errorbar(x, means, yerr=cis, fmt="none", ecolor="black", elinewidth=1.75, capsize=3.5, capthick=1.75, zorder=10)

    rng = np.random.default_rng(seed)
    for xi, k in zip(x, keys):
        vals = np.asarray(d[k], dtype=float)
        if vals.size == 0:
            continue
        xj = xi + rng.uniform(-jitter, jitter, size=vals.size)
        ax.scatter(xj, vals, s=dot_size, c=dotcolors[k], alpha=dotalphas[k], edgecolors="none", zorder=4)

    ymax = float(np.nanmax(means + np.nan_to_num(cis, nan=0.0)))
    pad = 0.04 * ymax if ymax > 0 else 0.1

    for xi, m, ci in zip(x, means, cis):
        top = m + (ci if np.isfinite(ci) else 0.0)
        label = f"{m:.2f}" if abs(m) < 10 else f"{m:.1f}"
        ax.text(xi, top + pad, label, ha="center", va="bottom", fontsize=14)

    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Phoneme error rate (%)", fontsize=14)
    ax.set_yticks(yticks)

    ax.tick_params(axis="x", which="both", length=0)
    ax.set_xticks([])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.75)
    ax.spines["bottom"].set_linewidth(1.75)

    ax.tick_params(axis="y", width=1.2, length=5, labelsize=14, direction="in")

    if ylim is None:
        ax.set_ylim(0, ymax * 1.15)
    else:
        ax.set_ylim(*ylim)

    ax.set_xlim(x[0] - bar_w, x[-1] + bar_w)

    plt.tight_layout()
    plt.show()

    return fig, ax

def summarize_stepwise(final, title="Stepwise latency decomposition", sessions=[1297, 1302, 1304], num_samples=100000, seed=0):
    ens = final.loc[
        final["post_implant_day"].isin(sessions) &
        final["mistrial"].eq(0) &
        final["decoder_type"].eq("ensemble")
    ]

    stages = {
        "read": "Neural data readout",
        "rnn": "Phoneme decoding",
        "lm": "Language model decoding",
        "merger": "Merger LLM",
    }

    results = {}

    print(f"\n{title}")
    print("-" * 90)

    for key, label in stages.items():
        realtime_col = "realtime_merger" if key == "merger" else f"realtime_cloud_{key}"
        cols = [realtime_col, f"optimized_{key}", "realtime_end_to_end"]
        realtime, optimized, total = ens[cols].dropna().to_numpy(dtype=float).T

        if not len(realtime):
            raise ValueError(f"No matched trials for {key}.")

        realtime_mean, realtime_ci = bootstrap_ci(realtime, num_samples=num_samples, seed=seed)
        optimized_mean, optimized_ci = bootstrap_ci(optimized, num_samples=num_samples, seed=seed)

        _, p = permutation_test(
            realtime, np.ones(len(realtime)),
            optimized, np.ones(len(optimized)),
            paired=True, two_sided=True, n_permutations=10000, seed=seed
        )

        contribution = 100 * realtime_mean / total.mean()
        improvement = realtime_mean - optimized_mean
        improvement_pct = 100 * improvement / realtime_mean if realtime_mean else np.nan

        print(f"{label} ")
        print(f"  Real-time = {realtime_mean:.3f} s (95% CI [{realtime_ci[0]:.3f}, {realtime_ci[1]:.3f}])")
        print(f"  Optimized = {optimized_mean:.3f} s (95% CI [{optimized_ci[0]:.3f}, {optimized_ci[1]:.3f}])")
        print(f"  Contribution to real-time latency = {contribution:.1f}%")
        print(f"  Improvement = {improvement:.3f} s ({improvement_pct:.1f}%), p = {fmt_p(p)}")
        print("-" * 90)

        results[key] = {
            "realtime_mean": realtime_mean,
            "realtime_ci": realtime_ci,
            "optimized_mean": optimized_mean,
            "optimized_ci": optimized_ci,
            "contribution_pct": contribution,
            "improvement_s": improvement,
            "improvement_pct": improvement_pct,
            "p": p,
            "plot": {
                "list_a": optimized,
                "list_b": realtime,
                "p_value": p,
                "x_label": label,
            },
        }
    cols = [
        "realtime_local_read", "realtime_local_rnn", "realtime_local_lm",
        "realtime_cloud_read", "realtime_cloud_rnn", "realtime_cloud_lm",
        "realtime_merger", "realtime_end_to_end",
    ]

    trials = ens[cols].dropna()

    # Restrict visualization to the fastest 90% of trials
    threshold = trials["realtime_end_to_end"].quantile(0.90)
    trials = trials.loc[trials["realtime_end_to_end"].le(threshold)]

    local = trials[["realtime_local_read", "realtime_local_rnn", "realtime_local_lm"]].to_numpy(dtype=float).cumsum(axis=1)
    cloud = trials[["realtime_cloud_read", "realtime_cloud_rnn", "realtime_cloud_lm"]].to_numpy(dtype=float).cumsum(axis=1)

    merger = np.maximum(local[:, 2], cloud[:, 2]) + trials["realtime_merger"].to_numpy(dtype=float)

    results["cumulative"] = {
        "merger": merger,
        "cloud_lm": cloud[:, 2],
        "cloud_rnn": cloud[:, 1],
        "cloud_read": cloud[:, 0],
        "local_lm": local[:, 2],
        "local_rnn": local[:, 1],
        "local_read": local[:, 0],
    }
    return results

def summarize_end_to_end(final, title="End-to-end latency summary statistics", sessions=[1297, 1302, 1304], num_samples=100000, seed=0):
    valid = final.loc[final["post_implant_day"].isin(sessions) & final["mistrial"].eq(0)]
    results = {}

    def compare(ensemble, baseline, label):
        if not len(ensemble) or not len(baseline):
            raise ValueError(f"Missing ensemble or baseline trials for {label}.")

        baseline_mean, baseline_ci = bootstrap_ci(baseline, num_samples=num_samples, seed=seed)
        ensemble_mean, ensemble_ci = bootstrap_ci(ensemble, num_samples=num_samples, seed=seed)

        _, p = permutation_test(
            baseline, np.ones(len(baseline)),
            ensemble, np.ones(len(ensemble)),
            paired=False, two_sided=True, n_permutations=10000, seed=seed
        )

        difference = ensemble_mean - baseline_mean

        print(
            f"{label}: "
            f"Baseline = {baseline_mean:.2f} s "
            f"(95% CI [{baseline_ci[0]:.2f}, {baseline_ci[1]:.2f}]; "
            f"Ensemble = {ensemble_mean:.2f} s "
            f"(95% CI [{ensemble_ci[0]:.2f}, {ensemble_ci[1]:.2f}]; "
            f"Diff. = {difference:.2f} s; "
            f"p = {fmt_p(p)}"
        )

        return {
            "baseline_mean": baseline_mean,
            "baseline_ci": baseline_ci,
            "ensemble_mean": ensemble_mean,
            "ensemble_ci": ensemble_ci,
            "difference_s": difference,
            "p": p,
        }

    print(f"\n{title}")

    for condition in ["realtime", "optimized"]:
        ensemble_by_session = []
        baseline_by_session = []
        per_session = {}

        print(f"\n{condition.capitalize()}")
        print("-" * 90)

        for session in sessions:
            day = valid.loc[valid["post_implant_day"].eq(session)]

            ensemble = day.loc[day["decoder_type"].eq("ensemble"), f"{condition}_end_to_end"].dropna().to_numpy(dtype=float)
            baseline = day.loc[day["decoder_type"].eq("baseline"), f"{condition}_end_to_end"].dropna().to_numpy(dtype=float)

            ensemble_by_session.append(ensemble)
            baseline_by_session.append(baseline)

            per_session[session] = compare(ensemble, baseline, f"Post-implant day {session}")

        all_ensemble = np.concatenate(ensemble_by_session)
        all_baseline = np.concatenate(baseline_by_session)

        print("-" * 90)
        overall = compare(all_ensemble, all_baseline, "Overall")

        results[condition] = {
            "per_session": per_session,
            "overall": overall,
            "plot": {
                "list_a": ensemble_by_session,
                "list_b": baseline_by_session,
                "session_labels": [str(s) for s in sessions],
                "global_a": all_ensemble,
                "global_b": all_baseline,
                "x_label": "Post-implant day" if condition == "realtime" else "Post-implant day (Simulated)",
                "paired": False,
                "p_values": [per_session[s]["p"] for s in sessions] + [overall["p"]],
            },
        }

    print("\nImprovement after optimization")
    print("-" * 90)

    results["improvement"] = {}

    for session in [*sessions, "overall"]:
        if session == "overall":
            old = results["realtime"]["overall"]
            new = results["optimized"]["overall"]
            label = "Overall"
        else:
            old = results["realtime"]["per_session"][session]
            new = results["optimized"]["per_session"][session]
            label = f"Post-implant day {session}"

        saved_s = old["ensemble_mean"] - new["ensemble_mean"]
        saved_pct = 100 * saved_s / old["ensemble_mean"] if old["ensemble_mean"] else np.nan

        extra_s = new["ensemble_mean"] - new["baseline_mean"]
        extra_pct = 100 * extra_s / new["baseline_mean"] if new["baseline_mean"] else np.nan

        print(
            f"{label}: Optimized ensemble = {new['ensemble_mean']:.2f} s; "
            f"vs. real-time ensemble = {-saved_s:+.2f} s; "
            f"vs. optimized baseline = {extra_s:+.2f} s"
        )

        results["improvement"][session] = {
            "vs_realtime_ensemble_s": saved_s,
            "vs_realtime_ensemble_pct": saved_pct,
            "vs_optimized_baseline_s": extra_s,
            "vs_optimized_baseline_pct": extra_pct,
        }

    return results

def plot_cumulative_latency(
    results,
    x_label="Cumulative latency (s)",
    xlim=(-0.5, 13),
    xticks=None,
    width=0.65,
    pad_factor=0.1,
    bw_method=0.25,
    figsize=(10, 4),
    dpi=1200,
    ax=None,
):
    cuml = results["cumulative"]

    specs = {
        "merger":     ("Merge predictions", "#8E81BA", 0.60),
        "cloud_lm":   ("n-gram + rescore",  "#B8CC76", 0.65),
        "cloud_rnn":  ("Phoneme decoding",  "#E9C55E", 0.50),
        "cloud_read": ("Read neural data",  "#AEAEAE", 0.60),
        "local_lm":   ("n-gram + rescore",  "#B8CC76", 0.65),
        "local_rnn":  ("Phoneme decoding",  "#E9C55E", 0.50),
        "local_read": ("Read neural data",  "#AEAEAE", 0.60),
    }

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        fig = ax.figure

    for i, (stage, (label, color, alpha)) in enumerate(specs.items(), start=1):
        data = np.asarray(cuml[stage], dtype=float)
        if len(data) == 0:
            continue

        y_bottom = i - width / 2
        mean_x = np.mean(data)

        if np.ptp(data) == 0:
            ax.vlines(mean_x, y_bottom, y_bottom + width, color=color, lw=2, alpha=0.9)
            continue

        pad = np.ptp(data) * pad_factor
        xs = np.linspace(max(0, data.min() - pad), data.max() + pad, 400)

        kde = gaussian_kde(data, bw_method=bw_method)
        dens = kde(xs)
        dens /= dens.max()

        ax.fill_between(
            xs, y_bottom, y_bottom + dens * width,
            color=color, alpha=alpha, linewidth=2.0,
        )

        mean_density = np.interp(mean_x, xs, dens)
        ax.vlines(mean_x, y_bottom, y_bottom + mean_density * width, color=color, lw=2, zorder=3, alpha=0.9)

    ax.set_yticks(range(1, len(specs) + 1))
    ax.set_yticklabels([label for label, _, _ in specs.values()])
    ax.set_xlabel(x_label, fontsize=15)

    if xticks is not None:
        ax.set_xticks(xticks)

    ax.set_xlim(*xlim)
    ax.set_ylim(0, len(specs) + 0.75)
    ax.grid(False, axis="x")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(1.75)

    ax.text(
        0.97, 0.93, "Local compute",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=15, color="black", alpha=0.8,
    )
    ax.text(
        0.97, 0.53, "Cloud-based ensemble",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=15, color="black", alpha=0.8,
    )

    ax.axhspan(1.5, 4.5, facecolor="#DFE9F6", alpha=0.7, zorder=0)

    ax.tick_params(width=1.2, length=5, labelsize=14, direction="in")
    ax.set_facecolor("white")

    if standalone:
        fig.tight_layout()
        plt.show()

    return fig, ax


def plot_wer_bars(
    baseline,
    tta,
    ensemble,
    ylim,
    ylabels,
    title,
    alpha=0.05,
    ylabel="Word error rate (%)"
):
    d = {
        "baseline": baseline,
        "tta": tta,
        "ensemble": ensemble,
    }

    order = ["baseline", "tta", "ensemble"]

    colors = {
        "baseline": "black",
        "ensemble": "#CB4439",
        "tta": "#C8A7C3",
    }

    dotcolors = {
        "baseline": "black",
        "ensemble": "#DB3731",
        "tta": "#C996BE",
    }

    alphas = {
        "baseline": 0.5,
        "ensemble": 0.65,
        "tta": 0.65,
    }

    dotalphas = {
        "baseline": 0.68,
        "ensemble": 1.0,
        "tta": 1.0,
    }

    spacing = 0.78
    bar_w = 0.55
    jitter = 0.18
    dot_size = 20

    def mean_ci(vals):
        vals = np.asarray(vals, dtype=float)
        n = len(vals)
        m = float(vals.mean())

        if n < 2:
            return m, np.nan

        se = float(vals.std(ddof=1) / np.sqrt(n))
        tcrit = float(stats.t.ppf(1 - alpha / 2, df=n - 1))

        return m, tcrit * se

    # Skip empty conditions
    keys = [k for k in order if len(d[k]) > 0]

    means = np.array([mean_ci(d[k])[0] for k in keys], float)
    cis = np.array([mean_ci(d[k])[1] for k in keys], float)

    x = np.arange(len(keys)) * spacing

    fig, ax = plt.subplots(figsize=(2.3, 3), dpi=1200)

    # Bars
    bars = ax.bar(
        x,
        means,
        width=bar_w,
        color=[colors[k] for k in keys],
        edgecolor=[colors[k] for k in keys],
        linewidth=2,
        zorder=1,
    )

    for bar, k in zip(bars, keys):
        bar.set_alpha(alphas[k])

    # 95% confidence intervals
    ax.errorbar(
        x,
        means,
        yerr=cis,
        fmt="none",
        ecolor="black",
        elinewidth=1.75,
        capsize=3.5,
        capthick=1.75,
        zorder=10,
    )

    # Individual datapoints
    rng = np.random.default_rng(0)

    for xi, k in zip(x, keys):
        vals = np.asarray(d[k], float)

        if vals.size == 0:
            continue

        xj = xi + rng.uniform(-jitter, jitter, size=vals.size)

        ax.scatter(
            xj,
            vals,
            s=dot_size,
            c=dotcolors[k],
            alpha=dotalphas[k],
            edgecolors="none",
            zorder=4,
        )

    # Mean annotations
    yrange = ylim[1] - ylim[0]
    pad = 0.04 * yrange

    for xi, m, ci in zip(x, means, cis):
        top = m + (ci if np.isfinite(ci) else 0.0)
        ax.text(
            xi,
            top + pad,
            f"{m:.1f}" if abs(m) >= 10 else f"{m:.2f}",
            ha="center",
            va="bottom",
            fontsize=13,
        )

    # Styling
    ax.set_title(title, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)

    ax.set_yticks(ylabels)

    ax.set_ylim(*ylim)

    ax.tick_params(axis="x", which="both", length=0)
    ax.set_xticks([])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.75)
    ax.spines["bottom"].set_linewidth(1.75)

    ax.tick_params(
        axis="y",
        width=1.2,
        length=5,
        labelsize=14,
        direction="in",
    )

    ax.set_xlim(x[0] - bar_w, x[-1] + bar_w)

    plt.tight_layout()
    plt.show()

    return fig, ax