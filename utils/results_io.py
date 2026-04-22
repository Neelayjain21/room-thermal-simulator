"""
Utilities for saving simulation and optimization results in readable formats.

All outputs are written to the results/ directory:
  - Simulation metrics → results/simulation_metrics.csv
  - Final temperature field → results/temperature_final.csv
  - Grid search results → results/grid_search_results.csv
  - Bayesian optimization results → results/bayesian_results.csv
  - Figures → results/*.png
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

RESULTS_DIR = "results"


def ensure_results_dir():
    """Create the results/ directory if it does not exist."""
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Simulation output
# ---------------------------------------------------------------------------

def save_simulation_metrics(max_temps: list, avg_temps: list, variances: list):
    """
    Save per-step thermal metrics to a CSV file.

    Columns: step, max_temperature, avg_temperature, variance

    Args:
        max_temps:  List of max temperature values per step.
        avg_temps:  List of average temperature values per step.
        variances:  List of variance values per step.
    """
    ensure_results_dir()
    path = os.path.join(RESULTS_DIR, "simulation_metrics.csv")

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "max_temperature", "avg_temperature", "variance"])
        for i, (mx, av, vr) in enumerate(zip(max_temps, avg_temps, variances)):
            writer.writerow([i, f"{mx:.4f}", f"{av:.4f}", f"{vr:.4f}"])

    print(f"Saved simulation metrics → {path}")


def save_temperature_field(T):
    """
    Save the final 2D temperature field as a CSV grid.

    Rows correspond to x-indices, columns to y-indices.

    Args:
        T: 2D temperature array (NumPy or CuPy).
    """
    ensure_results_dir()
    path = os.path.join(RESULTS_DIR, "temperature_final.csv")

    if hasattr(T, "get"):        # CuPy → NumPy
        T = T.get()

    np.savetxt(path, T, delimiter=",", fmt="%.4f")
    print(f"Saved temperature field  → {path}")


def plot_simulation_results(max_temps: list, avg_temps: list, variances: list, T):
    """
    Generate and save a two-panel figure:
      - Left:  Thermal metrics over time
      - Right: Final temperature heatmap

    Args:
        max_temps: List of max temperature values per step.
        avg_temps: List of average temperature values per step.
        variances: List of variance values per step.
        T:         Final 2D temperature array.
    """
    ensure_results_dir()

    if hasattr(T, "get"):
        T_np = T.get()
    else:
        T_np = np.array(T)

    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 2, figure=fig)

    # --- Left panel: metrics over time ---
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(max_temps, label="Max Temperature", color="crimson")
    ax1.plot(avg_temps, label="Avg Temperature", color="steelblue")
    ax1.plot(variances, label="Variance",        color="seagreen")
    ax1.set_xlabel("Simulation Step")
    ax1.set_ylabel("Temperature (°C) / Variance")
    ax1.set_title("Thermal Metrics Over Time")
    ax1.legend()
    ax1.grid(True, alpha=0.4)

    # --- Right panel: final heatmap ---
    ax2  = fig.add_subplot(gs[1])
    im   = ax2.imshow(T_np, cmap="hot", vmin=0, vmax=100, origin="lower")
    plt.colorbar(im, ax=ax2, label="Temperature (°C)")
    ax2.set_title("Final Temperature Field")
    ax2.set_xlabel("Y (grid cells)")
    ax2.set_ylabel("X (grid cells)")

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "simulation_summary.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved simulation figure  → {path}")


# ---------------------------------------------------------------------------
# Grid search output
# ---------------------------------------------------------------------------

def save_grid_search_results(all_configs: list, all_scores: list, best_config: dict, best_score: float):
    """
    Save every evaluated grid search candidate to a CSV, and plot scores.

    Columns: rank, x, y, direction_x, direction_y, score

    Args:
        all_configs: List of all evaluated AC config dicts.
        all_scores:  Corresponding list of scores.
        best_config: Configuration with the lowest score.
        best_score:  The lowest score achieved.
    """
    ensure_results_dir()

    # Sort by score ascending
    paired  = sorted(zip(all_scores, all_configs), key=lambda t: t[0])
    csv_path = os.path.join(RESULTS_DIR, "grid_search_results.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "x", "y", "direction_x", "direction_y", "score"])
        for rank, (score, cfg) in enumerate(paired, start=1):
            writer.writerow([
                rank,
                cfg["x"], cfg["y"],
                cfg["direction"][0], cfg["direction"][1],
                f"{score:.4f}",
            ])

    print(f"Saved grid search CSV    → {csv_path}")

    # --- Figure: score by candidate index + heatmap of wall scores ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: score per candidate (sorted)
    scores_sorted = [s for s, _ in paired]
    axes[0].plot(scores_sorted, color="steelblue", linewidth=1.5)
    axes[0].axhline(best_score, color="crimson", linestyle="--", label=f"Best: {best_score:.2f}")
    axes[0].set_xlabel("Candidate Rank")
    axes[0].set_ylabel("Score (lower is better)")
    axes[0].set_title("Grid Search: Scores (sorted)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    # Right: scatter plot of all positions coloured by score
    xs      = [cfg["x"]           for cfg in all_configs]
    ys      = [cfg["y"]           for cfg in all_configs]
    scores  = all_scores
    sc = axes[1].scatter(xs, ys, c=scores, cmap="RdYlGn_r", s=60, edgecolors="k", linewidths=0.4)
    plt.colorbar(sc, ax=axes[1], label="Score")
    axes[1].scatter(best_config["x"], best_config["y"],
                    c="blue", s=150, marker="*", zorder=5, label="Best")
    axes[1].set_xlabel("AC Vent X Position")
    axes[1].set_ylabel("AC Vent Y Position")
    axes[1].set_title("Grid Search: Position vs Score")
    axes[1].legend()

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "grid_search_results.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Saved grid search figure → {fig_path}")


# ---------------------------------------------------------------------------
# Bayesian optimization output
# ---------------------------------------------------------------------------

def save_bayesian_results(result, best_config: dict, best_score: float):
    """
    Save Bayesian optimization evaluation history to CSV and plot convergence.

    Columns: call, t_parameter, score, best_so_far

    Args:
        result:      scikit-optimize OptimizeResult object.
        best_config: Best AC configuration dict found.
        best_score:  Lowest score achieved.
    """
    ensure_results_dir()

    t_vals = [xi[0] for xi in result.x_iters]
    scores = result.func_vals

    csv_path = os.path.join(RESULTS_DIR, "bayesian_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["call", "t_parameter", "score", "best_so_far",
                         "ac_x", "ac_y", "direction_x", "direction_y"])
        best_so_far = float("inf")
        for i, (t, s) in enumerate(zip(t_vals, scores), start=1):
            best_so_far = min(best_so_far, s)
            # Recompute position for logging (import inline to avoid circular)
            from optimization.bayesian_optimizer import map_parameter_to_wall
            cfg = map_parameter_to_wall(t)
            writer.writerow([
                i, f"{t:.4f}", f"{s:.4f}", f"{best_so_far:.4f}",
                cfg["x"], cfg["y"],
                cfg["direction"][0], cfg["direction"][1],
            ])

    print(f"Saved Bayesian CSV       → {csv_path}")

    # --- Figure: convergence + score per call ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: score per call with convergence line
    best_curve = np.minimum.accumulate(scores)
    axes[0].scatter(range(1, len(scores) + 1), scores,
                    color="steelblue", zorder=3, label="Observed score")
    axes[0].plot(range(1, len(scores) + 1), best_curve,
                 color="crimson", linewidth=2, label="Best so far")
    axes[0].set_xlabel("Evaluation Call")
    axes[0].set_ylabel("Score (lower is better)")
    axes[0].set_title("Bayesian Optimization: Convergence")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    # Right: score vs wall parameter t
    axes[1].scatter(t_vals, scores, c=scores, cmap="RdYlGn_r",
                    s=80, edgecolors="k", linewidths=0.4, zorder=3)
    axes[1].axvline(result.x[0], color="blue", linestyle="--",
                    label=f"Best t={result.x[0]:.3f}")
    axes[1].set_xlabel("Wall Parameter t  (0=top-left → 1=right)")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Bayesian Optimization: Score vs Wall Position")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "bayesian_results.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Saved Bayesian figure    → {fig_path}")
