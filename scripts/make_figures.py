import argparse
import json
import os

import numpy as np
import pandas as pd

from nim_bayes.plotting import save_line_plot, save_policy_panel


def load_experiment(run_dir, feature_set, prior, n):
    exp_dir = os.path.join(run_dir, f"features_{feature_set}", f"prior_{prior}", f"n_{n}")

    with open(os.path.join(exp_dir, "results.json"), "r") as f:
        results = json.load(f)

    theta = np.load(os.path.join(exp_dir, "theta_mean.npy"))
    return theta, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--baseline-csv", default=None)
    args = parser.parse_args()

    figure_dir = os.path.join(args.run_dir, "paper_figures")
    os.makedirs(figure_dir, exist_ok=True)

    summary_path = os.path.join(args.run_dir, "prior_feature_ablation_summary.csv")
    summary_df = pd.read_csv(summary_path).sort_values(["feature_set", "prior", "n"])

    feature_df = summary_df[summary_df["prior"] == "normal_zero"].copy()
    save_line_plot(
        df=feature_df,
        x_col="n",
        y_col="eval_win_rate",
        group_col="feature_set",
        output_path=os.path.join(figure_dir, "fig_feature_ablation_win_rate.png"),
        xlabel="Number of piles",
        ylabel="Win rate vs random opponent",
        title="Feature ablation: win rate",
        highlight="full",
    )

    prior_df = summary_df[summary_df["feature_set"] == "full"].copy()
    save_line_plot(
        df=prior_df,
        x_col="n",
        y_col="eval_win_rate",
        group_col="prior",
        output_path=os.path.join(figure_dir, "fig_prior_analysis_win_rate.png"),
        xlabel="Number of piles",
        ylabel="Win rate vs random opponent",
        title="Prior distribution analysis: win rate",
    )

    best_row = (
        summary_df.groupby(["feature_set", "prior"])["eval_win_rate"]
        .mean()
        .reset_index()
        .sort_values("eval_win_rate", ascending=False)
        .iloc[0]
    )

    best_feature_set = best_row["feature_set"]
    best_prior = best_row["prior"]

    theta, results = load_experiment(args.run_dir, best_feature_set, best_prior, n=2)
    model_df = summary_df[
        (summary_df["feature_set"] == best_feature_set) &
        (summary_df["prior"] == best_prior)
    ].sort_values("n")

    save_policy_panel(
        theta=theta,
        feature_names=results["feature_names"],
        model_df=model_df,
        output_path=os.path.join(figure_dir, "fig_grouped_learned_policy_analysis.png"),
    )

    if args.baseline_csv is not None:
        baseline_df = pd.read_csv(args.baseline_csv)
        if "MCTS" in set(baseline_df["method"]):
            baseline_df = baseline_df[baseline_df["method"] != "MCTS"].copy()

        save_line_plot(
            df=baseline_df,
            x_col="n",
            y_col="win_rate",
            group_col="method",
            output_path=os.path.join(figure_dir, "fig_baseline_win_rate.png"),
            xlabel="Number of piles",
            ylabel="Win rate vs random opponent",
            title="Win-rate comparison across methods",
            highlight="Bayesian MCMC",
        )

        save_line_plot(
            df=baseline_df,
            x_col="n",
            y_col="total_time",
            group_col="method",
            output_path=os.path.join(figure_dir, "fig_baseline_runtime.png"),
            xlabel="Number of piles",
            ylabel="Total time (seconds)",
            title="Runtime comparison across methods",
            highlight="Bayesian MCMC",
        )

    print("Saved figures to:", figure_dir)


if __name__ == "__main__":
    main()
