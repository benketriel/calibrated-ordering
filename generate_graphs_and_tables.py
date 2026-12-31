#!/usr/bin/env python3
"""Generate quick comparison dashboards from the local experiment logs.

Run this file without arguments from the repository root::

    python generate_graphs_and_tables.py

The dashboards, paper-focused comparison plots, and a compact CSV summary are
written to ``graphs``.  The subset listed in ``PAPER_FIGURES`` is then copied
into ``paper/overleaf/img`` so that only figures the paper actually uses are
tracked in git.
An existing output file is overwritten, while experiment directories and logs
are only read.  A ``run_summary.json`` file marks a finished seed.  For each
method/environment, partial seeds are ignored once at least one finished seed
exists; until then, all readable partial seeds are shown.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
import shutil
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.transforms as transforms
import numpy as np

from run_experiment import NUM_ENVS, NUM_STEPS, ROBOTICS_ENVS, ROBOTICS_METHODS, RUN_SPECS, SEEDS


REPOSITORY_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = REPOSITORY_ROOT / "results"
GRAPHS_DIR = REPOSITORY_ROOT / "graphs"
PAPER_IMG_DIR = REPOSITORY_ROOT / "paper" / "overleaf" / "img"

# Only these are copied into the paper. Everything else stays in graphs/.
PAPER_FIGURES = (
    "crafter_results_score.png",
    "crafter_results.png",
    "crafter_ep_len.png",
    "crafter_ablation_calor_components.png",
    "crafter_ablation_calor_components_score.png",
    "crafter_ablation_reconstruction.png",
    "crafter_ablation_reconstruction_score.png",
    "crafter_ablation_addons.png",
    "crafter_ablation_addons_score.png",
    "crafter_calor_hyperparam_sweep.png",
    "crafter_calor_hyperparam_sweep_score.png",
    "crafter_reward_drift.png",
    "robotics_visited.png",
)

# Craftax logs its own "score", which is a per-episode geometric mean averaged
# over episodes. That is not the published Crafter benchmark score, so we
# recompute the latter from the per-achievement success rates instead.
CRAFTER_SCORE_KEY = "__crafter_score__"
CRAFTER_SCORE_METRIC = ((CRAFTER_SCORE_KEY,), "Crafter score")
ACHIEVEMENT_PREFIX = "Achievements/"
CRAFTER_SCORE_WINDOW = 100
HUMAN_CRAFTER_SCORE = (50.5, 6.8)
HUMAN_CRAFTER_RETURN = (14.3, 2.3)

CRAFTAX_METRICS = (
    (("episode_return",), "Episode return"),
    (("episode_length",), "Episode length"),
    (("achievements",), "Achievements"),
    ((CRAFTER_SCORE_KEY,), "Crafter score"),
    (("intrinsic_reward", "reward_i"), "Intrinsic reward"),
    (("extrinsic_reward", "reward_e"), "Extrinsic reward"),
)

ROBOTICS_METRICS = (
    (("training/num_visited_unique_state",), "Unique states visited"),
    (("eval/episode_reward",), "Evaluation episode reward"),
    (("eval/episode_success_any", "eval/episode_success"), "Evaluation success"),
    (("training/visited_state_entorpy", "training/visited_state_entropy"), "Visited-state entropy"),
    (("training/knn_coverage", "training/mean_coverage"), "Coverage"),
    (("training/actor_loss",), "Actor loss"),
)

RETURN_METRIC = (("episode_return",), "Episode return")
EPISODE_LENGTH_METRIC = (("episode_length",), "Episode length")
RECONSTRUCTION_LOSS_METRIC = (("calor_reconstruction_loss",), "Unweighted MSE loss")

# Keep every paper panel at the same physical size.  The multi-panel robotics
# figure shares the height but receives one panel width per environment.  The
# compact canvas makes text larger after the figures are scaled to paper width.
PAPER_PANEL_SIZE = (3.0, 2.6)
SHORT_PAPER_PANEL_SIZE = (PAPER_PANEL_SIZE[0], PAPER_PANEL_SIZE[1] * 5 / 6)
RECONSTRUCTION_PANEL_SIZE = (PAPER_PANEL_SIZE[0] + 0.1, SHORT_PAPER_PANEL_SIZE[1])
DASHBOARD_SIZE = (12.0, 9.6)
# Outside legends are laid out below the axes by constrained_layout. Give each
# extra row a little more canvas instead of letting it shrink the plot area.
PAPER_LEGEND_ROW_HEIGHT = 0.28

# Keep CALOR and its ablations visually consistent when they appear in
# different figures.  In particular, splitting the component ablations should
# not cause unrelated methods at the same legend position to share a color.
CRAFTAX_METHOD_COLOR_INDICES = {
    "calor": 0,
    "calor_no_ordering_loss": 1,
    "calor_no_calibration_loss": 2,
    "calor_reconstruction_only": 3,
    "calor_density_only_no_ep_len_loss": 4,
    "calor_density_only": 5,
    "calor_no_ep_len_loss": 6,
    "calor_standard_mse": 7,
    "calor_correlated_batch": 8,
    "calor_no_neighbors_ordering_loss": 9,
    "calor_shape_1": 1,
    "calor_shape_3": 2,
}

# Pin the Craftax-Classic baselines so that adding a method to the core
# comparison does not recolor the existing ones.  Robotics figures keep their
# own automatic palette.
CRAFTAX_FIGURE_COLOR_INDICES = {
    **CRAFTAX_METHOD_COLOR_INDICES,
    "ctec": 2,
    "e3b": 4,
    "icm": 6,
    "rnd": 8,
    "calor_alive_only": 9,
    "etd": 1,
}
CORE_COMPARISON_METHODS = (
    ("calor", "CALOR"), ("ctec", "C-TeC"), ("e3b", "E3B"),
    ("icm", "ICM"), ("rnd", "RND"), ("etd", "ETD"), ("calor_alive_only", "Alive"),
)
CORE_COMPARISON_LEGEND_COLUMNS = 4

CRAFTAX_FIGURES = (
    ("crafter_supervised.png", "Craftax-Classic supervised methods", (
        ("calor_supervised", "CALOR"), ("ctec_supervised", "C-TeC"),
        ("e3b_supervised", "E3B"), ("icm_supervised", "ICM"),
        ("rnd_supervised", "RND"), ("ppo_supervised", "PPO"),
    ), (RETURN_METRIC,)),
    ("crafter_results_score.png", "Craftax-Classic core methods",
     CORE_COMPARISON_METHODS, (CRAFTER_SCORE_METRIC,)),
    ("crafter_results.png", "Craftax-Classic core methods",
     CORE_COMPARISON_METHODS, (RETURN_METRIC,)),
    ("crafter_ep_len.png", "Craftax-Classic core methods",
     CORE_COMPARISON_METHODS, (EPISODE_LENGTH_METRIC,)),
    ("crafter_ablation_calor_components.png", "Craftax-Classic CALOR components", (
        ("calor", "CALOR"),
        ("calor_no_ordering_loss", "No ordering"),
        ("calor_no_calibration_loss", "No calibration"),
    ), (RETURN_METRIC,)),
    ("crafter_ablation_calor_components_score.png", "Craftax-Classic CALOR components", (
        ("calor", "CALOR"),
        ("calor_no_ordering_loss", "No ordering"),
        ("calor_no_calibration_loss", "No calibration"),
    ), (CRAFTER_SCORE_METRIC,)),
    ("crafter_ablation_reconstruction.png", "Craftax-Classic CALOR reconstruction", (
        ("calor", "CALOR"),
        ("calor_reconstruction_only", "Reconstruction only"),
        ("calor_density_only_no_ep_len_loss", "Rarity only, - ep. age"),
        ("calor_density_only", "Rarity only, + ep. age"),
        ("calor_no_ep_len_loss", "No ep. age order"),
        ("calor_no_neighbors_ordering_loss", "No neighbor order"),
    ), (RETURN_METRIC,)),
    ("crafter_ablation_reconstruction_score.png", "Craftax-Classic CALOR reconstruction", (
        ("calor", "CALOR"),
        ("calor_reconstruction_only", "Reconstruction only"),
        ("calor_density_only_no_ep_len_loss", "Rarity only, - ep. age"),
        ("calor_density_only", "Rarity only, + ep. age"),
        ("calor_no_ep_len_loss", "No ep. age order"),
        ("calor_no_neighbors_ordering_loss", "No neighbor order"),
    ), (CRAFTER_SCORE_METRIC,)),
    ("crafter_ablation_addons.png", "Craftax-Classic CALOR design choices", (
        ("calor", "CALOR"),
        ("calor_standard_mse", "Unweighted MSE"),
        ("calor_correlated_batch", "Correlated batches"),
        ("calor_no_ep_len_loss", "No ep. age order"),
    ), (RETURN_METRIC,)),
    ("crafter_ablation_addons_score.png", "Craftax-Classic CALOR design choices", (
        ("calor", "CALOR"),
        ("calor_standard_mse", "Unweighted MSE"),
        ("calor_correlated_batch", "Correlated batches"),
        ("calor_no_ep_len_loss", "No ep. age order"),
    ), (CRAFTER_SCORE_METRIC,)),
    ("crafter_calor_hyperparam_sweep.png", "Craftax-Classic CALOR Pareto-shape sweep", (
        ("calor_shape_1", "CALOR shape 1"), ("calor", "CALOR shape 2"),
        ("calor_shape_3", "CALOR shape 3"),
    ), (RETURN_METRIC,)),
    ("crafter_calor_hyperparam_sweep_score.png", "Craftax-Classic CALOR Pareto-shape sweep", (
        ("calor_shape_1", "CALOR shape 1"), ("calor", "CALOR shape 2"),
        ("calor_shape_3", "CALOR shape 3"),
    ), (CRAFTER_SCORE_METRIC,)),
)

HUMAN_REFERENCES = {
    "crafter_results.png": HUMAN_CRAFTER_RETURN,
    "crafter_results_score.png": HUMAN_CRAFTER_SCORE,
}


@dataclass
class Run:
    method: str
    environment: str
    seed: int
    directory: Path
    complete: bool
    rows: list[dict[str, object]]
    source: str


def _number(value: object) -> float | None:
    """Return a finite scalar, treating blanks, arrays, and infinities as missing."""
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float, str)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _format_title(title: str) -> str:
    """Turn snake_case titles into words without changing existing acronyms."""
    if "_" not in title:
        return title
    return " ".join(word[:1].upper() + word[1:] for word in title.split("_"))


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # A running process may be in the middle of its last write.
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except (OSError, UnicodeDecodeError):
        pass
    return rows


def _read_csv(path: Path) -> list[dict[str, object]]:
    rows = []
    try:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row and any(value not in (None, "") for value in row.values()):
                    rows.append(dict(row))
    except (OSError, csv.Error, UnicodeDecodeError):
        pass
    return rows


def read_rows(run_dir: Path) -> tuple[list[dict[str, object]], str]:
    """Prefer JSONL, falling back to the live robotics CSV."""
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.is_file():
        rows = _read_jsonl(metrics_path)
        if rows:
            return rows, metrics_path.name
    csv_path = run_dir / "logs.csv"
    if csv_path.is_file():
        rows = _read_csv(csv_path)
        if rows:
            return rows, csv_path.name
    return [], ""


def craftax_methods() -> list[str]:
    return [
        name
        for name, spec in RUN_SPECS.items()
        if spec["script"] != "robotics/run_robotics.py"
    ]


def expected_run_dirs(results_root: Path, method: str, environment: str, seed: int) -> Iterable[Path]:
    if environment == "craftax":
        # run_experiment.py currently uses <method>_<seed>.  Accept the fully
        # qualified form too so old/new logs can coexist without configuration.
        yield results_root / f"{method}_{seed}"
        yield results_root / f"{method}_craftax_{seed}"
    else:
        yield results_root / f"{method}_{environment}_{seed}"


def discover_runs(results_root: Path, methods: Iterable[str], environment: str) -> dict[str, list[Run]]:
    discovered: dict[str, list[Run]] = {}
    for method in methods:
        candidates = []
        for seed in SEEDS:
            for run_dir in expected_run_dirs(results_root, method, environment, seed):
                if not run_dir.is_dir():
                    continue
                rows, source = read_rows(run_dir)
                if rows:
                    candidates.append(
                        Run(method, environment, seed, run_dir, (run_dir / "run_summary.json").is_file(), rows, source)
                    )
                    break

        # Seed completion is considered per method/environment, not globally.
        finished = [run for run in candidates if run.complete]
        selected = finished if finished else candidates
        if selected:
            discovered[method] = selected
    return discovered


def _x_value(row: dict[str, object], row_index: int, robotics: bool) -> float:
    direct = _number(row.get("training_steps"))
    if direct is not None:
        return direct
    update = _number(row.get("update_step"))
    if update is None:
        update = float(row_index)
    # Craftax update_step is zero-based and each update consumes this many
    # environment interactions. Robotics logs always provide training_steps.
    return update if robotics else (update + 1) * NUM_ENVS * NUM_STEPS


def _crafter_score_series(rows: list[dict[str, object]]) -> np.ndarray | None:
    """Official Crafter score, exp(mean(ln(1 + s_i))) - 1 with s_i in percent.

    The rates are aggregated over a trailing window before the geometric mean is
    taken, because the benchmark aggregates over episodes first. Averaging
    per-update scores instead biases the curve low by about one point.
    """
    keys = sorted({key for row in rows for key in row if key.startswith(ACHIEVEMENT_PREFIX)})
    if not keys:
        return None
    rates = np.array(
        [[_number(row.get(key)) or 0.0 for key in keys] for row in rows], dtype=float
    )
    cumulative = np.cumsum(rates, axis=0)
    trailing = cumulative.copy()
    trailing[CRAFTER_SCORE_WINDOW:] -= cumulative[:-CRAFTER_SCORE_WINDOW]
    window = np.minimum(np.arange(1, len(rows) + 1), CRAFTER_SCORE_WINDOW)
    averaged = trailing / window[:, None]
    return np.expm1(np.log1p(np.maximum(averaged, 0.0)).mean(axis=1))


def series(run: Run, candidates: tuple[str, ...], robotics: bool) -> tuple[np.ndarray, np.ndarray]:
    if candidates == CRAFTER_SCORE_METRIC[0]:
        scores = _crafter_score_series(run.rows)
        if scores is None:
            return np.array([]), np.array([])
        value_of = lambda index, row: float(scores[index])  # noqa: E731
    else:
        key = next((candidate for candidate in candidates if any(candidate in row for row in run.rows)), None)
        if key is None:
            return np.array([]), np.array([])
        value_of = lambda index, row: _number(row.get(key))  # noqa: E731
    points = []
    for index, row in enumerate(run.rows):
        value = value_of(index, row)
        x_value = _x_value(row, index, robotics)
        if value is not None and math.isfinite(x_value):
            points.append((x_value, value))
    if not points:
        return np.array([]), np.array([])
    points.sort(key=lambda point: point[0])
    # Last value wins if a resumed run logged the same step twice.
    deduplicated = {x: y for x, y in points}
    return np.fromiter(deduplicated.keys(), dtype=float), np.fromiter(deduplicated.values(), dtype=float)


def _plot_method(
    ax, method: str, runs: list[Run], candidates: tuple[str, ...], robotics: bool, color,
    *, display_name: str | None = None, show_individual_runs: bool = True,
    show_sample_count: bool = True, show_min_max: bool = False,
) -> bool:
    available = []
    for run in runs:
        x_values, y_values = series(run, candidates, robotics)
        if x_values.size:
            available.append((run, x_values, y_values))
    if not available:
        return False

    label = display_name or method
    if len(available) == 1:
        run, x_values, y_values = available[0]
        status = "" if run.complete else " (partial)"
        ax.plot(x_values, y_values, color=color, linewidth=1.8, label=f"{label}{status}")
        return True

    if show_individual_runs:
        for _run, x_values, y_values in available:
            ax.plot(x_values, y_values, color=color, linewidth=0.7, alpha=0.22)

    # Interpolate only over the range covered by every seed, preventing a
    # shorter seed from being silently carried forward as a flat line.
    start = max(x_values[0] for _, x_values, _ in available)
    end = min(x_values[-1] for _, x_values, _ in available)
    if end >= start:
        grid_size = min(500, max(2, min(len(x_values) for _, x_values, _ in available)))
        grid = np.linspace(start, end, grid_size)
        values = np.vstack([np.interp(grid, x_values, y_values) for _, x_values, y_values in available])
        mean = values.mean(axis=0)
        if show_min_max:
            lower, upper = values.min(axis=0), values.max(axis=0)
        else:
            std = values.std(axis=0)
            lower, upper = mean - std, mean + std
        ax.fill_between(grid, lower, upper, color=color, alpha=0.16)
        legend_label = f"{label} (n={len(available)})" if show_sample_count else label
        ax.plot(grid, mean, color=color, linewidth=1.8, label=legend_label)
    return True


def generate_dashboard(
    output_path: Path,
    title: str,
    runs_by_method: dict[str, list[Run]],
    metrics: tuple[tuple[tuple[str, ...], str], ...],
    robotics: bool,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=DASHBOARD_SIZE, constrained_layout=True)
    axes = axes.ravel()
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, max(1, len(runs_by_method))))
    any_data = False
    for ax, (candidates, label) in zip(axes, metrics):
        plotted = False
        for color, (method, runs) in zip(colors, runs_by_method.items()):
            plotted |= _plot_method(ax, method, runs, candidates, robotics, color)
        any_data |= plotted
        ax.set_title(_format_title(label), fontweight="bold")
        ax.set_xlabel("Training steps")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        if not plotted:
            ax.text(0.5, 0.5, "No logged data", ha="center", va="center", transform=ax.transAxes, color="0.45")

    if runs_by_method:
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside lower center", ncols=min(6, len(labels)), fontsize=8)
    suffix = "" if any_data else " — no matching runs yet"
    fig.suptitle(_format_title(title) + suffix, fontsize=15, fontweight="bold")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_metric_panels(
    output_path: Path,
    title: str,
    panels: list[tuple[str, dict[str, list[Run]]]],
    methods: tuple[tuple[str, str], ...],
    metric: tuple[tuple[str, ...], str],
    *,
    robotics: bool,
    panel_metrics: tuple[tuple[tuple[str, ...], str], ...] | None = None,
    show_panel_titles: bool = True,
    legend_columns: int | None = None,
    show_min_max: bool = False,
    human_reference: tuple[float, float | None] | None = None,
    figsize: tuple[float, float] | None = None,
    shared_ylabel: bool = False,
    color_indices: dict[str, int] = CRAFTAX_METHOD_COLOR_INDICES,
) -> None:
    """Plot one metric in one or more panels using mean and std only."""
    fig, axes = plt.subplots(
        1, len(panels),
        figsize=figsize or (PAPER_PANEL_SIZE[0] * len(panels), PAPER_PANEL_SIZE[1]),
        squeeze=False, constrained_layout=True,
    )
    axes = axes.ravel()
    color_map = plt.get_cmap("tab10")
    fallback_colors = color_map(np.linspace(0, 1, max(1, len(methods))))
    colors = [
        color_map(color_indices[method])
        if method in color_indices else fallback_color
        for (method, _display_name), fallback_color in zip(methods, fallback_colors)
    ]
    metrics = panel_metrics or (metric,) * len(panels)
    if len(metrics) != len(panels):
        raise ValueError("panel_metrics must contain one metric per panel")
    legend_handles = []
    legend_labels = []

    for panel_index, (ax, (panel_title, runs_by_method), (candidates, metric_label)) in enumerate(
        zip(axes, panels, metrics)
    ):
        plotted = False
        for color, (method, display_name) in zip(colors, methods):
            plotted |= _plot_method(
                ax, method, runs_by_method.get(method, []), candidates, robotics, color,
                display_name=display_name, show_individual_runs=False, show_sample_count=False,
                show_min_max=show_min_max,
            )
        if human_reference is not None:
            human_mean, human_std = human_reference
            if human_std is not None:
                ax.axhspan(
                    human_mean - human_std, human_mean + human_std,
                    color="0.35", alpha=0.12, label="_nolegend_", zorder=0,
                )
            ax.axhline(
                human_mean, color="0.25", linestyle="--", linewidth=1.5,
                label="_nolegend_",
            )
            ax.annotate(
                "Human", xy=(0.02, human_mean), xycoords=transforms.blended_transform_factory(ax.transAxes, ax.transData),
                xytext=(0, 4), textcoords="offset points", ha="left", va="bottom",
                color="0.25", fontsize=9,
            )
            ticks = list(ax.get_yticks())
            spacing = min((abs(b - a) for a, b in zip(ticks, ticks[1:])), default=0.0)
            if not any(abs(tick - human_mean) < 0.25 * spacing for tick in ticks):
                ax.set_yticks(sorted([*ticks, human_mean]))
        if show_panel_titles and (robotics or len(panels) > 1):
            ax.set_title(_format_title(panel_title), fontweight="bold")
        ax.set_xlabel("Training steps")
        if not shared_ylabel or panel_index == 0:
            ax.set_ylabel(metric_label)
        if candidates == RECONSTRUCTION_LOSS_METRIC[0]:
            ax.set_yscale("log")
        if candidates == CRAFTER_SCORE_METRIC[0]:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        if not plotted:
            ax.text(0.5, 0.5, "No logged data", ha="center", va="center", transform=ax.transAxes, color="0.45")
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in legend_labels:
                legend_handles.append(handle)
                legend_labels.append(label)

    if legend_handles:
        columns = legend_columns or (2 if len(legend_labels) >= 7 else 3)
        columns = min(columns, len(legend_labels))
        legend_rows = math.ceil(len(legend_labels) / columns)
        if figsize is None and legend_rows > 1:
            width, height = fig.get_size_inches()
            fig.set_size_inches(width, height + PAPER_LEGEND_ROW_HEIGHT * (legend_rows - 1))
        fig.legend(
            legend_handles, legend_labels, loc="outside lower center",
            ncols=columns, fontsize=8, columnspacing=1.0, handlelength=1.5,
            handletextpad=0.6,
        )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _smooth(values: np.ndarray, window: int = CRAFTER_SCORE_WINDOW) -> np.ndarray:
    """Centered rolling mean, so that plotting 200 points out of 15k averages
    rather than samples."""
    if values.size <= window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="same")[window // 2 : window // 2 + values.size]


def generate_reward_drift(output_path: Path) -> None:
    """Plot absolute intrinsic rewards with a data-driven break below E3B."""
    fig, (upper_ax, lower_ax) = plt.subplots(
        2, 1, figsize=PAPER_PANEL_SIZE, sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": (1, 2), "hspace": 0.05},
    )
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, 10))
    tracks = (
        ("calor", ("reward_i_calor",), "CALOR rarity term", colors[0], "-"),
        ("calor", ("reward_i_reconstruction",), "CALOR reconstruction term", colors[0], "--"),
        ("ctec", ("intrinsic_reward",), "C-TeC", colors[2], "-"),
        ("e3b", ("intrinsic_reward",), "E3B", colors[4], "-"),
        ("icm", ("intrinsic_reward",), "ICM", colors[3], "-"),
        ("rnd", ("intrinsic_reward",), "RND", colors[9], "-"),
        ("etd", ("intrinsic_reward",), "ETD", colors[1], ":"),
    )
    plotted_curves = []
    for method, candidates, label, color, style in tracks:
        runs = discover_runs(RESULTS_ROOT, (method,), "craftax").get(method, [])
        curves = []
        for run in runs:
            x_values, y_values = series(run, candidates, robotics=False)
            if x_values.size < 2:
                continue
            curves.append((x_values, _smooth(y_values)))
        if not curves:
            continue
        start = max(x_values[0] for x_values, _ in curves)
        end = min(x_values[-1] for x_values, _ in curves)
        grid = np.linspace(start, end, 200)
        values = np.vstack([np.interp(grid, x_values, y_values) for x_values, y_values in curves])
        plotted_curves.append((method, grid, values.mean(axis=0), color, style, label))

    for ax in (upper_ax, lower_ax):
        for method, grid, mean, color, style, label in plotted_curves:
            ax.plot(grid, mean, color=color, linestyle=style, linewidth=1.9, label=label)
        ax.grid(alpha=0.25)

    def padded_limits(curves: list[np.ndarray]) -> tuple[float, float]:
        minimum = min(float(np.min(curve)) for curve in curves)
        maximum = max(float(np.max(curve)) for curve in curves)
        padding = 0.05 * (maximum - minimum)
        if padding == 0:
            padding = max(abs(maximum) * 0.05, 0.5)
        return minimum - padding, maximum + padding

    e3b_curves = [mean for method, _, mean, _, _, _ in plotted_curves if method == "e3b"]
    other_curves = [mean for method, _, mean, _, _, _ in plotted_curves if method != "e3b"]
    if e3b_curves:
        upper_ax.set_ylim(*padded_limits(e3b_curves))
    if other_curves:
        lower_ax.set_ylim(*padded_limits(other_curves))
    # The legend grows with the number of methods and squeezes the lower axis,
    # where the automatic locator would otherwise drop to two ticks.
    lower_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins="auto", min_n_ticks=3))

    upper_ax.spines["bottom"].set_visible(False)
    lower_ax.spines["top"].set_visible(False)
    upper_ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    lower_ax.tick_params(axis="x", which="both", top=False)
    break_mark = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=8, linestyle="none", color="black", clip_on=False)
    upper_ax.plot([0, 1], [0, 0], transform=upper_ax.transAxes, **break_mark)
    lower_ax.plot([0, 1], [1, 1], transform=lower_ax.transAxes, **break_mark)

    lower_ax.set_xlabel("Training steps")
    ylabel = fig.supylabel("Intrinsic reward", fontsize=9)
    lower_ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    handles, labels = lower_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", fontsize=8, ncols=2)
    # The outside legend makes the axes region sit above the center of the
    # figure.  Center the shared label on the axes, rather than on the canvas.
    fig.canvas.draw()
    axes_center_y = (lower_ax.get_position().y0 + upper_ax.get_position().y1) / 2
    ylabel.set_y(axes_center_y)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def summary_record(run: Run) -> dict[str, object]:
    last_step = max(_x_value(row, index, run.environment != "craftax") for index, row in enumerate(run.rows))
    return {
        "environment": run.environment,
        "method": run.method,
        "seed": run.seed,
        "status": "complete" if run.complete else "partial",
        "source": run.source,
        "points": len(run.rows),
        "last_training_step": int(last_step),
        "run_directory": run.directory.relative_to(REPOSITORY_ROOT).as_posix(),
    }


def write_summary(path: Path, records: Iterable[dict[str, object]]) -> None:
    fields = ["environment", "method", "seed", "status", "source", "points", "last_training_step", "run_directory"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    environments = [("craftax", "Craftax", craftax_methods(), CRAFTAX_METRICS, False)]
    environments.extend(
        (label, config["name"], ROBOTICS_METHODS, ROBOTICS_METRICS, True)
        for label, config in ROBOTICS_ENVS.items()
    )

    summary_records = []
    for label, title, methods, metrics, robotics in environments:
        runs_by_method = discover_runs(RESULTS_ROOT, methods, label)
        # Keep only the summary, not every logged row, so peak memory stays
        # bounded by one environment's runs rather than all of them.
        summary_records.extend(summary_record(run) for runs in runs_by_method.values() for run in runs)
        output = GRAPHS_DIR / f"{label}.png"
        generate_dashboard(output, title, runs_by_method, metrics, robotics)
        run_count = sum(len(runs) for runs in runs_by_method.values())
        print(f"Wrote {output} ({len(runs_by_method)} methods, {run_count} selected seeds)")

    robotics_panels = [
        (config["name"], discover_runs(RESULTS_ROOT, ROBOTICS_METHODS, label))
        for label, config in ROBOTICS_ENVS.items()
    ]
    robotics_methods = tuple(
        (method, method.upper() if method != "ctec" else "C-TeC") for method in ROBOTICS_METHODS
    )
    robotics_output = GRAPHS_DIR / "robotics_visited.png"
    generate_metric_panels(
        robotics_output, "Robotics unique states visited", robotics_panels,
        robotics_methods, ROBOTICS_METRICS[0], robotics=True,
        legend_columns=len(robotics_methods), shared_ylabel=True,
    )
    print(f"Wrote {robotics_output}")

    robotics_extremes_output = GRAPHS_DIR / "robotics_visited_extremes.png"
    generate_metric_panels(
        robotics_extremes_output, "Robotics unique states visited", robotics_panels,
        robotics_methods, ROBOTICS_METRICS[0], robotics=True, show_min_max=True,
    )
    print(f"Wrote {robotics_extremes_output}")

    for filename, title, methods, metrics in CRAFTAX_FIGURES:
        method_names = tuple(method for method, _display_name in methods)
        runs_by_method = discover_runs(RESULTS_ROOT, method_names, "craftax")
        output = GRAPHS_DIR / filename
        panels = [(metric[1], runs_by_method) for metric in metrics]
        generate_metric_panels(
            output, title, panels, methods, metrics[0], robotics=False,
            panel_metrics=metrics,
            legend_columns=(
                2
                if filename.startswith(("crafter_ablation_", "crafter_calor_hyperparam_sweep"))
                else CORE_COMPARISON_LEGEND_COLUMNS
                if methods is CORE_COMPARISON_METHODS
                else None
            ),
            color_indices=CRAFTAX_FIGURE_COLOR_INDICES,
            human_reference=HUMAN_REFERENCES.get(filename),
            figsize=(
                RECONSTRUCTION_PANEL_SIZE
                if filename.startswith("crafter_ablation_reconstruction")
                else SHORT_PAPER_PANEL_SIZE
                if filename.startswith((
                    "crafter_ablation_calor_components",
                    "crafter_calor_hyperparam_sweep",
                ))
                else None
            ),
        )
        print(f"Wrote {output}")

    write_summary(GRAPHS_DIR / "summary.csv", summary_records)
    print(f"Wrote {GRAPHS_DIR / 'summary.csv'}")

    drift_output = GRAPHS_DIR / "crafter_reward_drift.png"
    generate_reward_drift(drift_output)
    print(f"Wrote {drift_output}")

    copy_paper_figures()


def copy_paper_figures() -> None:
    PAPER_IMG_DIR.mkdir(parents=True, exist_ok=True)
    for filename in PAPER_FIGURES:
        source = GRAPHS_DIR / filename
        if not source.exists():
            print(f"Skipped {filename}, not generated")
            continue
        shutil.copy2(source, PAPER_IMG_DIR / filename)
        print(f"Copied {filename} to {PAPER_IMG_DIR.relative_to(REPOSITORY_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
