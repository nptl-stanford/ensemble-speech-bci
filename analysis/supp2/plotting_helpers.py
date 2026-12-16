import sys
sys.path.append("../..")
from shared_modules.edit_distance import edit_distance, wer, per
from shared_modules.io import txt2list
from collections import defaultdict
import re
from datetime import date

import matplotlib.pyplot as plt
import numpy as np

PYTHON_BLUE = "#1F77B4"
GRAY = "#7F7F7F"
EVENT_RED = "#DC352F"

def date_to_post_implant_day(
    session_date,
    anchor_date=date(2025, 10, 16),
    anchor_day=1297,
):
    """Convert 't12.YYYY.mm.dd' to post-implant day."""
    match = re.fullmatch(
        r"t12\.(\d{4})\.(\d{2})\.(\d{2})",
        session_date,
    )

    if match is None:
        raise ValueError(f"{session_date!r} must have format 't12.YYYY.mm.dd'.")

    year, month, day = map(int, match.groups())
    session_date = date(year, month, day)

    return anchor_day + (session_date - anchor_date).days


def unpack_estimates(estimates, scale):
    """
    Convert:
        [(mean, (ci_lower, ci_upper)), ...]

    into means and asymmetric error sizes.
    """
    means = scale * np.asarray(
        [mean for mean, _ in estimates],
        dtype=float,
    )
    ci_lower = scale * np.asarray(
        [ci[0] for _, ci in estimates],
        dtype=float,
    )
    ci_upper = scale * np.asarray(
        [ci[1] for _, ci in estimates],
        dtype=float,
    )

    if np.any(ci_lower > means) or np.any(means > ci_upper):
        raise ValueError(
            "Every estimate must satisfy CI lower <= mean <= CI upper."
        )

    error_lower = means - ci_lower
    error_upper = ci_upper - means

    return means, error_lower, error_upper


def resolve_break_index(session_dates, break_after):
    """
    break_after can be either:
        - A zero-based index
        - A session string such as 't12.2022.08.25'
    """
    if isinstance(break_after, str):
        try:
            break_index = session_dates.index(break_after)
        except ValueError as error:
            raise ValueError(
                f"{break_after!r} is not in sessions."
            ) from error
    else:
        break_index = int(break_after)

    if not 0 <= break_index < len(session_dates) - 1:
        raise ValueError(
            "The break must occur after any point except the last."
        )

    return break_index


def make_x_positions(
    number_of_points,
    break_index,
    break_gap,
):
    """
    Ordinary neighboring points are 1 unit apart.

    break_gap controls the distance between the two points
    surrounding the break.
    """
    if break_gap <= 0:
        raise ValueError("break_gap must be positive.")

    x = np.arange(number_of_points, dtype=float)
    x[break_index + 1:] += break_gap - 1.0

    return x


def draw_x_axis_break(
    ax,
    break_center,
    slash_separation=0.030,
    break_mark_size=14,
):
    """
    Draw a connected —| |— break on the x-axis.

    slash_separation is the center-to-center distance between the
    two vertical bars as a fraction of the total axis width.
    """
    x_min, x_max = ax.get_xlim()

    break_center_axes = (
        break_center - x_min
    ) / (
        x_max - x_min
    )

    left_break_x = (
        break_center_axes - slash_separation / 2
    )
    right_break_x = (
        break_center_axes + slash_separation / 2
    )

    line_style = {
        "transform": ax.transAxes,
        "color": "black",
        "linewidth": 1.75,
        "solid_capstyle": "butt",
        "clip_on": False,
        "zorder": 20,
    }

    # Left and right parts of the custom bottom spine.
    ax.plot(
        [0, left_break_x],
        [0, 0],
        **line_style,
    )

    ax.plot(
        [right_break_x, 1],
        [0, 0],
        **line_style,
    )

    # Exactly vertical break marks.
    ax.plot(
        [left_break_x, right_break_x],
        [0, 0],
        linestyle="none",
        marker="|",
        markersize=break_mark_size,
        markeredgewidth=1.75,
        color="black",
        transform=ax.transAxes,
        clip_on=False,
        zorder=21,
    )


def plot_series(
    ax,
    x,
    estimates,
    break_index,
    gap_left_x,
    gap_right_x,
    color,
    label,
    scale,
    break_mark_size,
):
    """
    Extend the line toward the break, leaving a gap bounded by
    two vertical break marks.
    """
    means, error_lower, error_upper = unpack_estimates(
        estimates,
        scale,
    )

    x_before = x[break_index]
    x_after = x[break_index + 1]
    y_before = means[break_index]
    y_after = means[break_index + 1]

    def interpolate_y(query_x):
        fraction = (
            (query_x - x_before)
            / (x_after - x_before)
        )

        return y_before + fraction * (
            y_after - y_before
        )

    gap_left_y = interpolate_y(gap_left_x)
    gap_right_y = interpolate_y(gap_right_x)

    # Extend the left line to the first vertical break mark.
    left_x = np.concatenate([
        x[:break_index + 1],
        [gap_left_x],
    ])
    left_y = np.concatenate([
        means[:break_index + 1],
        [gap_left_y],
    ])

    # Continue from the second vertical break mark.
    right_x = np.concatenate([
        [gap_right_x],
        x[break_index + 1:],
    ])
    right_y = np.concatenate([
        [gap_right_y],
        means[break_index + 1:],
    ])

    ax.plot(
        left_x,
        left_y,
        color=color,
        linewidth=2.0,
        label=label,
        zorder=3,
    )

    ax.plot(
        right_x,
        right_y,
        color=color,
        linewidth=2.0,
        zorder=3,
    )

    # Vertical break marks on the series.
    ax.plot(
        [gap_left_x, gap_right_x],
        [gap_left_y, gap_right_y],
        linestyle="none",
        marker="|",
        markersize=break_mark_size,
        markeredgewidth=1.75,
        color=color,
        zorder=5,
    )

    # Hollow markers at the actual session positions.
    ax.plot(
        x,
        means,
        linestyle="none",
        marker="o",
        markersize=7,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=1.8,
        zorder=4,
    )

    # Confidence intervals without caps.
    ax.errorbar(
        x,
        means,
        yerr=np.vstack([
            error_lower,
            error_upper,
        ]),
        fmt="none",
        ecolor=color,
        elinewidth=1.7,
        capsize=0,
        alpha=0.5,
        zorder=2,
    )

from matplotlib.lines import Line2D


def plot_three_series_with_break(
    sessions,
    right_values,
    left_values,
    combined_values,
    *,
    break_after,
    break_gap=3.5,
    slash_separation=0.030,
    show_legend=True,
    break_mark_size=14,
    series_jitter=0.05,
    ylabel="Offline word error rate (%)",
    scale=100.0,
    ylim=None,
    figsize=(11, 4.8),
    dpi=1200,
    event_x=3.5,
    xlabel_padding=22,
    left_tick_offset=-9,
    right_tick_offset=-32,
    event_label=(
        "Changed sentence corpus\n"
        "from Open WebText\n"
        "to Switchboard"
    ),
    event_alpha=0.8,
    corpus_event_color="#C65D00",
    reimplant_event_color="#238B45",
    reimplant_label_side="center",
    reimplant_label_y=0.90,
    reimplant_label_offset=7,
    show_right_day_at_break=False,
):
    """
    Plot right-only, left-only, and combined mean/CI series.

    Inputs use:
        [(mean, (ci_lower, ci_upper)), ...]

    Use scale=100 for proportions or scale=1 for percentages.

    series_jitter horizontally separates the three series:
        Right only  -> -series_jitter
        Left only   -> no offset
        Left+right  -> +series_jitter
    """
    colors = {
        "right": "#B8433D",
        "left": "#3F83C5",
        "combined": "#6852A0",
    }

    sessions = list(sessions)
    number_of_points = len(sessions)

    if number_of_points < 2:
        raise ValueError("At least two sessions are required.")

    if series_jitter < 0:
        raise ValueError("series_jitter must be non-negative.")

    series = [
        (
            right_values,
            colors["right"],
            "Right only",
            -series_jitter,
        ),
        (
            left_values,
            colors["left"],
            "Left only",
            0.0,
        ),
        (
            combined_values,
            colors["combined"],
            "Left + right",
            series_jitter,
        ),
    ]

    for estimates, _, label, _ in series:
        if len(estimates) != number_of_points:
            raise ValueError(
                f"{label} must have one entry per session."
            )

    implant_days = np.asarray([
        date_to_post_implant_day(session)
        for session in sessions
    ])

    right_reimplant_days = implant_days - (1297 - 142)

    if np.any(np.diff(implant_days) <= 0):
        raise ValueError(
            "Sessions must be in chronological order."
        )

    break_index = resolve_break_index(
        sessions,
        break_after,
    )

    x = make_x_positions(
        number_of_points,
        break_index,
        break_gap,
    )

    fig, ax = plt.subplots(
        figsize=figsize,
        dpi=dpi,
    )

    x_span = max(np.ptp(x), 1.0)

    ax.set_xlim(
        x[0] - 0.04 * x_span - series_jitter,
        x[-1] + 0.04 * x_span + series_jitter,
    )

    break_center = (
        x[break_index] + x[break_index + 1]
    ) / 2

    x_min, x_max = ax.get_xlim()

    gap_width_data = (
        slash_separation * (x_max - x_min)
    )

    gap_left_x = (
        break_center - gap_width_data / 2
    )

    gap_right_x = (
        break_center + gap_width_data / 2
    )

    if not (
        x[break_index]
        < gap_left_x
        < gap_right_x
        < x[break_index + 1]
    ):
        raise ValueError(
            "slash_separation is too large for break_gap."
        )

    # Plot each series using a small horizontal offset.
    for estimates, color, label, x_offset in series:
        jittered_x = x + x_offset

        if label == "Right only" or label == "Left + right":
            start = break_index + 1

            means, error_lower, error_upper = unpack_estimates(
                estimates[start:],
                scale,
            )

            ax.plot(
                jittered_x[start:],
                means,
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=7,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=1.8,
                label=label,
                zorder=4,
            )

            ax.errorbar(
                jittered_x[start:],
                means,
                yerr=np.vstack([
                    error_lower,
                    error_upper,
                ]),
                fmt="none",
                ecolor=color,
                elinewidth=1.7,
                capsize=0,
                alpha=0.5,
                zorder=2,
            )
        else:
            plot_series(
                ax,
                jittered_x,
                estimates,
                break_index,
                gap_left_x,
                gap_right_x,
                color=color,
                label=label,
                scale=scale,
                break_mark_size=break_mark_size,
            )

    ax.set_ylabel(
        ylabel,
        fontsize=15,
    )

    # Keep ticks centered on the original, non-jittered positions.
    ax.set_xticks(x)
    ax.set_xticklabels([])

    tick_labels = []

    for index, (
        position,
        left_day,
        right_day,
    ) in enumerate(
        zip(
            x,
            implant_days,
            right_reimplant_days,
        )
    ):
        rows = [
            (str(left_day), left_tick_offset),
        ]

        is_tick_before_break = (
            index == break_index
        )

        should_show_right_day = (
            right_day >= 0
            and (
                show_right_day_at_break
                or not is_tick_before_break
            )
        )

        if should_show_right_day:
            rows.append(
                (f"({right_day})", right_tick_offset)
            )

        for text, offset in rows:
            tick_labels.append(
                ax.annotate(
                    text,
                    xy=(position, 0),
                    xycoords=ax.get_xaxis_transform(),
                    xytext=(0, offset),
                    textcoords="offset points",
                    rotation=45,
                    ha="right",
                    va="top",
                    fontsize=13,
                    annotation_clip=False,
                    clip_on=False,
                    zorder=10,
                )
            )

    ax.set_xlabel(
        "Days since left hemisphere implant\n"
        "(Days since right hemisphere re-implant)",
        fontsize=15,
    )

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(False)
    ax.set_facecolor("white")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_linewidth(1.75)

    ax.tick_params(
        width=1.2,
        length=5,
        labelsize=13,
        direction="in",
    )

    def add_event_marker(
        position,
        label,
        color,
        *,
        label_side="center",
        label_y=0.98,
        label_offset=7,
    ):
        valid_sides = {
            "left",
            "center",
            "right",
        }

        if label_side not in valid_sides:
            raise ValueError(
                "label_side must be 'left', "
                "'center', or 'right'."
            )

        if label_side == "left":
            horizontal_alignment = "right"
            x_offset = -abs(label_offset)
        elif label_side == "right":
            horizontal_alignment = "left"
            x_offset = abs(label_offset)
        else:
            horizontal_alignment = "center"
            x_offset = 0

        ax.axvline(
            position,
            color=color,
            linestyle=":",
            linewidth=2.0,
            alpha=event_alpha,
            zorder=1,
        )

        ax.annotate(
            label,
            xy=(position, label_y),
            xycoords=ax.get_xaxis_transform(),
            xytext=(x_offset, 0),
            textcoords="offset points",
            color=color,
            fontsize=11,
            ha=horizontal_alignment,
            va="top",
            zorder=6,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                boxstyle="square,pad=0.25",
                alpha=0.92,
            ),
            clip_on=True,
        )

    # Dark-orange corpus-change event.
    if event_x is not None and event_label is not None:
        add_event_marker(
            event_x,
            event_label,
            corpus_event_color,
            label_side="center",
            label_y=0.98,
        )

    # Green, horizontally centered re-implantation annotation.
    add_event_marker(
        gap_right_x,
        "Re-implantation in\n"
        "the right hemisphere",
        reimplant_event_color,
        label_side=reimplant_label_side,
        label_y=reimplant_label_y,
        label_offset=reimplant_label_offset,
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=colors["right"],
            linewidth=2.0,
            marker="o",
            markersize=7,
            markerfacecolor="none",
            markeredgecolor=colors["right"],
            markeredgewidth=1.8,
            label="Right only",
        ),
        Line2D(
            [0],
            [0],
            color=colors["left"],
            linewidth=2.0,
            marker="o",
            markersize=7,
            markerfacecolor="none",
            markeredgecolor=colors["left"],
            markeredgewidth=1.8,
            label="Left only",
        ),
        Line2D(
            [0],
            [0],
            color=colors["combined"],
            linewidth=2.0,
            marker="o",
            markersize=7,
            markerfacecolor="none",
            markeredgecolor=colors["combined"],
            markeredgewidth=1.8,
            label="Left + right",
        ),
    ]

    if show_legend:
        ax.legend(
            handles=legend_handles,
            frameon=False,
            fontsize=11,
        ) 

    # Position the axis title below the complete second tick row.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    lowest_tick_y = min(
        label.get_window_extent(renderer).y0
        for label in tick_labels
    )

    label_y = (
        lowest_tick_y
        - xlabel_padding * fig.dpi / 72
    )

    label_y_axes = ax.transAxes.inverted().transform((ax.bbox.x0, label_y))[1]

    ax.xaxis.set_label_coords(0.5, label_y_axes)

    ax.xaxis.label.set_verticalalignment("top")

    fig.tight_layout()
    fig.canvas.draw()

    draw_x_axis_break(
        ax,
        break_center,
        slash_separation=slash_separation,
        break_mark_size=break_mark_size,
    )

    return fig, ax