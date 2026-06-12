from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHINESE_SANS_CANDIDATES = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
MONO_SANS_CANDIDATES = ["Cascadia Mono", "Consolas", "DejaVu Sans Mono", "Courier New"]
OKABE_ITO = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#56B4E9",
    "#CC79A7",
    "#F0E442",
    "#000000",
]
HIGHLIGHT_RED = "#D55E00"
HIGHLIGHT_GOLD = "#E69F00"
TEXT_DARK = "#23303B"
GRID_LIGHT = "#D8E0E8"
CARD_BORDER = "#D5DDE5"
CARD_BG = "#F4F7FA"

def _pick_font_stack(candidates: list[str], fallback: str) -> list[str]:
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    matched_fonts = [font_name for font_name in candidates if font_name in installed_fonts]
    return matched_fonts or [fallback]


CHINESE_SANS = _pick_font_stack(CHINESE_SANS_CANDIDATES, "DejaVu Sans")
MONO_SANS = _pick_font_stack(MONO_SANS_CANDIDATES, "DejaVu Sans Mono")

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": CHINESE_SANS,
        "font.monospace": MONO_SANS,
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.edgecolor": "#7A8A99",
        "axes.linewidth": 0.8,
        "grid.color": GRID_LIGHT,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    }
)


def ensure_output_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _finalize_figure(fig: plt.Figure, output_path: Path, *, dpi: int = 300, bbox_inches: str | None = "tight") -> None:
    ensure_output_dir(output_path.parent)
    fig.savefig(output_path, dpi=dpi, bbox_inches=bbox_inches)
    plt.close(fig)


def _style_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=TEXT_DARK)
    ax.title.set_color(TEXT_DARK)
    ax.xaxis.label.set_color(TEXT_DARK)
    ax.yaxis.label.set_color(TEXT_DARK)
    if grid_axis == "y":
        ax.grid(axis="y", alpha=0.9)
        ax.grid(axis="x", visible=False)
    elif grid_axis == "x":
        ax.grid(axis="x", alpha=0.9)
        ax.grid(axis="y", visible=False)
    else:
        ax.grid(visible=False)


def _annotation_color(background_value: float) -> str:
    return "white" if background_value >= 0.55 else TEXT_DARK


def save_bar_chart(
    series: pd.Series,
    output_path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    orientation: str = "vertical",
    highlight_labels: dict[str, str] | None = None,
    annotate: bool = False,
    value_format: str = ".0f",
    figsize: tuple[float, float] = (9.5, 5.6),
) -> None:
    series = series.copy()
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")

    if orientation == "horizontal":
        series = series.iloc[::-1]

    highlight_labels = highlight_labels or {}
    colors = [highlight_labels.get(str(label), OKABE_ITO[0]) for label in series.index]

    fig, ax = plt.subplots(figsize=figsize)
    if orientation == "vertical":
        bars = ax.bar(series.index.astype(str), series.values, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=28)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")
        if annotate:
            y_span = max(float(series.max()), 1.0)
            for bar, value in zip(bars, series.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + y_span * 0.015,
                    format(float(value), value_format),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=TEXT_DARK,
                )
    else:
        bars = ax.barh(series.index.astype(str), series.values, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if annotate:
            x_span = max(float(series.max()), 1.0)
            for bar, value in zip(bars, series.values):
                ax.text(
                    bar.get_width() + x_span * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    format(float(value), value_format),
                    ha="left",
                    va="center",
                    fontsize=9,
                    color=TEXT_DARK,
                )

    ax.set_title(title, pad=12, fontweight="semibold")
    _style_axis(ax, grid_axis="y" if orientation == "vertical" else "x")
    fig.tight_layout()
    _finalize_figure(fig, output_path)


def _prepare_heatmap_values(
    frame: pd.DataFrame,
    *,
    normalize: str | None,
    show_counts: bool,
    show_percent: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    base = frame.astype(float)
    if normalize is None:
        color_values = base
    elif normalize == "row":
        color_values = base.div(base.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    elif normalize == "column":
        color_values = base.div(base.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0)
    else:
        raise ValueError("normalize must be None, 'row', or 'column'")

    annotations = np.empty(frame.shape, dtype=object)
    for i, row_name in enumerate(frame.index):
        for j, col_name in enumerate(frame.columns):
            parts: list[str] = []
            count = int(frame.loc[row_name, col_name])
            if show_counts:
                parts.append(str(count))
            if show_percent:
                ratio = float(color_values.loc[row_name, col_name]) * 100
                parts.append(f"{ratio:.1f}%")
            annotations[i, j] = "\n".join(parts) if parts else ""
    return color_values, annotations


def save_heatmap(
    frame: pd.DataFrame,
    output_path: Path,
    *,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    normalize: str | None = None,
    show_counts: bool = True,
    show_percent: bool = False,
    cmap: str = "Blues",
    figsize: tuple[float, float] = (8.2, 6.4),
) -> None:
    color_values, annotations = _prepare_heatmap_values(
        frame,
        normalize=normalize,
        show_counts=show_counts,
        show_percent=show_percent,
    )
    vmax = 1.0 if normalize is not None else None

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        color_values,
        annot=annotations,
        fmt="",
        cmap=cmap,
        linewidths=0.6,
        linecolor="white",
        cbar=True,
        square=False,
        ax=ax,
        vmin=0.0,
        vmax=vmax,
    )
    ax.set_title(title, pad=12, fontweight="semibold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", rotation=0)
    for text, value in zip(ax.texts, color_values.to_numpy().ravel()):
        text.set_color(_annotation_color(float(value)))
        text.set_fontsize(8.5)
    _style_axis(ax, grid_axis="none")
    fig.tight_layout()
    _finalize_figure(fig, output_path)


def save_confusion_matrix_comparison(
    frames: list[pd.DataFrame],
    output_path: Path,
    *,
    titles: list[str],
    figure_title: str,
    normalize: str = "row",
    cmap: str = "Blues",
    figsize: tuple[float, float] = (13.6, 5.6),
    layout: str = "horizontal",
) -> None:
    if len(frames) != len(titles):
        raise ValueError("frames and titles must have the same length")
    if layout not in {"horizontal", "vertical"}:
        raise ValueError("layout must be 'horizontal' or 'vertical'")

    prepared = [
        _prepare_heatmap_values(frame, normalize=normalize, show_counts=True, show_percent=True)
        for frame in frames
    ]

    if layout == "horizontal":
        fig, axes = plt.subplots(1, len(frames), figsize=figsize, squeeze=False)
    else:
        fig, axes = plt.subplots(len(frames), 1, figsize=figsize, squeeze=False)
    axes = axes.ravel()

    for index, (ax, frame, title, (color_values, annotations)) in enumerate(zip(axes, frames, titles, prepared)):
        sns.heatmap(
            color_values,
            annot=annotations,
            fmt="",
            cmap=cmap,
            linewidths=0.6,
            linecolor="white",
            cbar=index == len(frames) - 1,
            square=False,
            ax=ax,
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(title, pad=10, fontweight="semibold")
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别" if layout == "vertical" or index == 0 else "")
        ax.tick_params(axis="x", rotation=35)
        ax.tick_params(axis="y", rotation=0)
        for text, value in zip(ax.texts, color_values.to_numpy().ravel()):
            text.set_color(_annotation_color(float(value)))
            text.set_fontsize(8.2)
        _style_axis(ax, grid_axis="none")

    title_y = 0.99 if layout == "vertical" else 1.02
    top_margin = 0.95 if layout == "vertical" else 0.96
    fig.suptitle(figure_title, y=title_y, fontsize=15, fontweight="semibold", color=TEXT_DARK)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_margin))
    _finalize_figure(fig, output_path)


def save_line_chart(
    frame: pd.DataFrame,
    output_path: Path,
    *,
    title: str,
    x: str,
    y: str,
    hue: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    marker: str = "o",
    figsize: tuple[float, float] = (8.6, 4.8),
) -> None:
    palette = None
    if hue is not None:
        hue_count = int(frame[hue].nunique())
        palette = OKABE_ITO[:hue_count]

    fig, ax = plt.subplots(figsize=figsize)
    sns.lineplot(
        data=frame,
        x=x,
        y=y,
        hue=hue,
        marker=marker,
        dashes=False,
        palette=palette,
        linewidth=2.0,
        ax=ax,
    )
    ax.set_title(title, pad=12, fontweight="semibold")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if hue is not None and ax.legend_ is not None:
        ax.legend(frameon=False, title="")
    _style_axis(ax, grid_axis="y")
    fig.tight_layout()
    _finalize_figure(fig, output_path)


def save_text_image(
    lines: list[str],
    output_path: Path,
    *,
    title: str,
    figsize: tuple[float, float] = (10, 6),
    style: str = "plain",
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    if style == "code_card":
        fig.patch.set_facecolor(CARD_BG)
        ax.add_patch(
            FancyBboxPatch(
                (0.02, 0.04),
                0.96,
                0.88,
                boxstyle="round,pad=0.012,rounding_size=0.02",
                linewidth=1.0,
                edgecolor=CARD_BORDER,
                facecolor="white",
                transform=ax.transAxes,
            )
        )
        ax.text(
            0.04,
            0.93,
            title,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=13,
            fontweight="semibold",
            color=TEXT_DARK,
        )
        ax.text(
            0.05,
            0.86,
            "\n".join(lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10.2,
            color=TEXT_DARK,
            family=MONO_SANS + CHINESE_SANS,
            linespacing=1.35,
        )
    else:
        ax.set_title(title, loc="left", pad=16, fontweight="semibold")
        ax.text(
            0.01,
            0.98,
            "\n".join(lines),
            va="top",
            ha="left",
            fontsize=11,
            color=TEXT_DARK,
            wrap=True,
            transform=ax.transAxes,
        )

    fig.tight_layout()
    _finalize_figure(fig, output_path, bbox_inches="tight")
