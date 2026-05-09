import os

import matplotlib.pyplot as plt
import numpy as np

from nim_bayes.features import FEATURE_DISPLAY_NAMES, feature_vector
from nim_bayes.game import is_optimal_move_nim, legal_actions


def save_line_plot(df, x_col, y_col, group_col, output_path, xlabel, ylabel, title, highlight=None):
    plt.figure(figsize=(9, 5))

    for group_name in df[group_col].unique():
        df_group = df[df[group_col] == group_name].sort_values(x_col)
        linewidth = 3 if group_name == highlight else 1.8
        zorder = 10 if group_name == highlight else 1

        plt.plot(
            df_group[x_col],
            df_group[y_col],
            marker="o",
            linewidth=linewidth,
            zorder=zorder,
            label=group_name,
        )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def make_policy_grid(theta, feature_names, max_pile=15):
    grid = np.zeros((max_pile, max_pile))

    for a in range(1, max_pile + 1):
        for b in range(1, max_pile + 1):
            state = tuple(sorted((a, b)))
            actions = legal_actions(state)
            scores = [float(np.dot(theta, feature_vector(state, action, feature_names))) for action in actions]
            best_action = actions[int(np.argmax(scores))]
            grid[a - 1, b - 1] = 1.0 if is_optimal_move_nim(state, best_action) else 0.0

    return grid


def save_policy_panel(theta, feature_names, model_df, output_path, max_pile=15):
    labels = [FEATURE_DISPLAY_NAMES.get(name, name) for name in feature_names]
    grid = make_policy_grid(theta, feature_names, max_pile=max_pile)
    accuracy = grid.mean()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].bar(range(len(theta)), theta)
    axes[0].set_xticks(range(len(theta)))
    axes[0].set_xticklabels(labels, rotation=45, ha="right")
    axes[0].set_ylabel("Posterior mean coefficient")
    axes[0].set_title("(a) Posterior mean feature weights")
    axes[0].grid(axis="y", alpha=0.3)

    im = axes[1].imshow(grid, origin="lower", aspect="auto")
    axes[1].set_xlabel("Pile 2 size")
    axes[1].set_ylabel("Pile 1 size")
    axes[1].set_title(f"(b) Optimal-action selection\naccuracy = {accuracy:.3f}")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="1 = optimal")

    axes[2].plot(model_df["n"], model_df["eval_win_rate"], marker="o", linewidth=3)
    axes[2].set_xlabel("Number of piles")
    axes[2].set_ylabel("Win rate")
    axes[2].set_title("(c) Evaluation performance")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
