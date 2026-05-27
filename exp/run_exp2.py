"""
Experiment 2 Runner: Dual-Layer Classification of 84 Papers.

Classifies papers into financial application and technical methodology categories,
validates frequency distributions, computes inter-rater reliability, and
reproduces Figures 1 and 2 from the original review.
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.classifier import (
    build_classification_matrix,
    compute_frequency_counts,
    compute_cohen_kappa,
    chi_squared_uniformity_test,
    validate_classification,
    APP_CATEGORY_NAMES,
    TECH_CATEGORY_NAMES,
    EXPECTED_APP_COUNTS,
    EXPECTED_TECH_COUNTS,
)
from src.utils import ensure_dirs, save_json, setup_logging

logger = logging.getLogger(__name__)


def plot_figure1_reproduction(
    app_freq_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Reproduce Figure 1: Application category frequency bar chart.

    Args:
        app_freq_df: Application category frequency DataFrame.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    categories = [f"Cat {r['Category_No']}\n{r['Category_Name'][:25]}..."
                  if len(r['Category_Name']) > 25 else f"Cat {r['Category_No']}\n{r['Category_Name']}"
                  for _, r in app_freq_df.iterrows()]
    observed = app_freq_df["Observed_Count"].tolist()
    gt = app_freq_df["GT_Count"].tolist()

    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax.bar(x - width / 2, observed, width, label="Observed Count", color="steelblue", alpha=0.85)
    bars2 = ax.bar(x + width / 2, gt, width, label="Ground-Truth Count", color="coral", alpha=0.85)

    ax.set_xlabel("Financial Application Category", fontsize=11)
    ax.set_ylabel("Number of Papers", fontsize=11)
    ax.set_title("Figure 1 Reproduction: Financial Application Categories\n(84 Papers on LLMs for Stock Investing)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=8)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(int(bar.get_height())), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 1 to {output_path}")


def plot_figure2_reproduction(
    tech_freq_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Reproduce Figure 2: Technical methodology category frequency bar chart.

    Args:
        tech_freq_df: Technical category frequency DataFrame.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(16, 7))

    categories = [f"Cat {r['Category_No']}\n{r['Category_Name'][:20]}..."
                  if len(r['Category_Name']) > 20 else f"Cat {r['Category_No']}\n{r['Category_Name']}"
                  for _, r in tech_freq_df.iterrows()]
    observed = tech_freq_df["Observed_Count"].tolist()
    gt = tech_freq_df["GT_Count"].tolist()

    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax.bar(x - width / 2, observed, width, label="Observed Count", color="mediumseagreen", alpha=0.85)
    bars2 = ax.bar(x + width / 2, gt, width, label="Ground-Truth Count", color="mediumpurple", alpha=0.85)

    ax.set_xlabel("Technical Methodology Category", fontsize=11)
    ax.set_ylabel("Number of Papers", fontsize=11)
    ax.set_title("Figure 2 Reproduction: Technical Methodology Categories\n(84 Papers on LLMs for Stock Investing)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=8)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(int(bar.get_height())), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 2 to {output_path}")


def run_exp2() -> dict:
    """Run Experiment 2: Dual-Layer Classification.

    Returns:
        Dictionary of results and validation metrics.
    """
    setup_logging()
    ensure_dirs()

    data_dir = Path(__file__).parent.parent / "data"
    results_dir = Path(__file__).parent.parent / "results"

    logger.info("=" * 60)
    logger.info("EXP 2: Dual-Layer Classification of 84 Papers")
    logger.info("=" * 60)

    # Load corpus from exp_1
    corpus_path = data_dir / "corpus_filtered.csv"
    if corpus_path.exists():
        corpus_df = pd.read_csv(corpus_path)
    else:
        logger.warning("corpus_filtered.csv not found. Running exp_1 first...")
        from exp.run_exp1 import run_exp1
        run_exp1()
        corpus_df = pd.read_csv(corpus_path)

    logger.info(f"Loaded corpus: {len(corpus_df)} papers")

    # Step 1-3: Build classification matrix
    classification_df = build_classification_matrix(corpus_df)
    logger.info(f"Classification matrix: {classification_df.shape}")

    # Step 4-5: Compute frequency counts
    app_freq_df = compute_frequency_counts(classification_df, layer="app")
    tech_freq_df = compute_frequency_counts(classification_df, layer="tech")

    logger.info("\nApplication Category Frequencies:")
    for _, row in app_freq_df.iterrows():
        match_str = "✓" if row["Match"] else f"✗ (diff={row['Difference']:+d})"
        logger.info(f"  Cat {row['Category_No']}: {row['Observed_Count']} papers {match_str}")

    logger.info("\nTechnical Category Frequencies:")
    for _, row in tech_freq_df.iterrows():
        match_str = "✓" if row["Match"] else f"✗ (diff={row['Difference']:+d})"
        logger.info(f"  Cat {row['Category_No']}: {row['Observed_Count']} papers {match_str}")

    # Step 5-8: Validate classification
    validation = validate_classification(classification_df)

    logger.info(f"\nCohen's Kappa (App): {validation['cohen_kappa_app']:.4f}")
    logger.info(f"Cohen's Kappa (Tech): {validation['cohen_kappa_tech']:.4f}")
    logger.info(f"Chi2 App: {validation['chi2_app']['chi2_statistic']:.3f}, p={validation['chi2_app']['p_value']:.6f}")
    logger.info(f"Chi2 Tech: {validation['chi2_tech']['chi2_statistic']:.3f}, p={validation['chi2_tech']['p_value']:.6f}")
    logger.info(f"App match rate: {validation['app_category_match_rate']:.2%}")
    logger.info(f"Tech match rate: {validation['tech_category_match_rate']:.2%}")

    # Step 9: Visualizations
    fig1_path = results_dir / "figure1_reproduction.png"
    fig2_path = results_dir / "figure2_reproduction.png"
    plot_figure1_reproduction(app_freq_df, fig1_path)
    plot_figure2_reproduction(tech_freq_df, fig2_path)

    # Step 10: Save outputs
    classification_df.to_csv(results_dir / "classification_matrix.csv", index=False)
    app_freq_df.to_csv(results_dir / "category_frequency_app.csv", index=False)
    tech_freq_df.to_csv(results_dir / "category_frequency_tech.csv", index=False)

    # Accuracy report
    report_lines = [
        "CLASSIFICATION ACCURACY REPORT",
        "=" * 50,
        f"Total papers classified: {len(classification_df)}",
        f"",
        f"APPLICATION CATEGORIES (Layer 1):",
        f"  Match rate: {validation['app_category_match_rate']:.2%}",
        f"  Cohen's Kappa: {validation['cohen_kappa_app']:.4f}",
        f"  Chi2 statistic: {validation['chi2_app']['chi2_statistic']:.3f}",
        f"  Chi2 p-value: {validation['chi2_app']['p_value']:.6f}",
        f"  Reject uniform H0: {validation['chi2_app']['reject_null']}",
        f"",
        f"TECHNICAL CATEGORIES (Layer 2):",
        f"  Match rate: {validation['tech_category_match_rate']:.2%}",
        f"  Cohen's Kappa: {validation['cohen_kappa_tech']:.4f}",
        f"  Chi2 statistic: {validation['chi2_tech']['chi2_statistic']:.3f}",
        f"  Chi2 p-value: {validation['chi2_tech']['p_value']:.6f}",
        f"  Reject uniform H0: {validation['chi2_tech']['reject_null']}",
        f"",
        f"Papers with secondary app category: {validation['n_papers_with_secondary_app']}",
        f"Papers with secondary tech category: {validation['n_papers_with_secondary_tech']}",
    ]

    report_path = results_dir / "classification_accuracy_report.txt"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))

    logger.info(f"Saved classification_matrix.csv")
    logger.info(f"Saved category_frequency_app.csv")
    logger.info(f"Saved category_frequency_tech.csv")
    logger.info(f"Saved classification_accuracy_report.txt")

    results = {
        "total_papers": len(classification_df),
        "app_match_rate": validation["app_category_match_rate"],
        "tech_match_rate": validation["tech_category_match_rate"],
        "cohen_kappa_app": validation["cohen_kappa_app"],
        "cohen_kappa_tech": validation["cohen_kappa_tech"],
        "chi2_app": validation["chi2_app"],
        "chi2_tech": validation["chi2_tech"],
        "n_secondary_app": validation["n_papers_with_secondary_app"],
        "n_secondary_tech": validation["n_papers_with_secondary_tech"],
        "app_frequency": app_freq_df.to_dict("records"),
        "tech_frequency": tech_freq_df.to_dict("records"),
    }

    save_json(results, results_dir / "exp2_results.json")
    logger.info("Experiment 2 complete.")

    return results


if __name__ == "__main__":
    results = run_exp2()
    print(f"\nApp category match rate: {results['app_match_rate']:.2%}")
    print(f"Tech category match rate: {results['tech_match_rate']:.2%}")
    print(f"Cohen's Kappa (App): {results['cohen_kappa_app']:.4f}")
    print(f"Cohen's Kappa (Tech): {results['cohen_kappa_tech']:.4f}")
    print(f"Chi2 App: {results['chi2_app']['chi2_statistic']:.3f} (p={results['chi2_app']['p_value']:.6f})")
    print(f"Non-uniform distribution confirmed: {results['chi2_app']['reject_null']}")
