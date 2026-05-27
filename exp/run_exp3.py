"""
Experiment 3 Runner: LLM Usage Statistics Extraction and Validation.

Extracts LLM model names from paper texts, classifies as general-purpose vs.
domain-specific, validates counts against Figure 4, and reproduces visualizations.
"""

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

from src.llm_extractor import (
    build_llm_extraction_matrix,
    compute_llm_frequency_counts,
    validate_llm_statistics,
    identify_dataset_types,
    GROUND_TRUTH_FIGURE4,
    GENERAL_PURPOSE_LLMS,
    DOMAIN_SPECIFIC_LLMS,
    DOMAIN_LLM_TABLE,
    SPECIALIZED_DATASETS,
)
from src.utils import ensure_dirs, save_json, setup_logging

logger = logging.getLogger(__name__)


def plot_figure4_reproduction(
    freq_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Reproduce Figure 4: LLM usage frequency bar chart.

    Blue bars for general-purpose, orange bars for domain-specific LLMs.

    Args:
        freq_df: LLM frequency DataFrame.
        output_path: Path to save the figure.
    """
    # Filter to models with count > 0
    plot_df = freq_df[freq_df["Count"] > 0].copy()
    plot_df = plot_df.sort_values("Count", ascending=False).head(20)

    colors = [
        "steelblue" if row["Type"] == "general_purpose" else "darkorange"
        for _, row in plot_df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(16, 7))
    bars = ax.bar(range(len(plot_df)), plot_df["Count"].tolist(), color=colors, alpha=0.85)

    ax.set_xticks(range(len(plot_df)))
    ax.set_xticklabels(plot_df["Model"].tolist(), rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("LLM Model", fontsize=11)
    ax.set_ylabel("Number of Papers", fontsize=11)
    ax.set_title("Figure 4 Reproduction: LLM Usage Frequency Across 84 Reviewed Papers", fontsize=12)

    for bar, count in zip(bars, plot_df["Count"].tolist()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                str(count), ha="center", va="bottom", fontsize=9)

    blue_patch = mpatches.Patch(color="steelblue", label="General-Purpose LLMs")
    orange_patch = mpatches.Patch(color="darkorange", label="Domain-Specific / Fine-tuned LLMs")
    ax.legend(handles=[blue_patch, orange_patch], fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 4 to {output_path}")


def plot_figure4_with_gt_comparison(
    freq_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot Figure 4 with ground-truth comparison for key models.

    Args:
        freq_df: LLM frequency DataFrame.
        output_path: Path to save the figure.
    """
    gt_models = list(GROUND_TRUTH_FIGURE4.keys())
    gt_counts = [GROUND_TRUTH_FIGURE4[m] for m in gt_models]

    extracted_counts = []
    for model in gt_models:
        row = freq_df[freq_df["Model"] == model]
        extracted_counts.append(int(row["Count"].values[0]) if len(row) > 0 else 0)

    x = np.arange(len(gt_models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width / 2, extracted_counts, width, label="Extracted Count", color="steelblue", alpha=0.85)
    bars2 = ax.bar(x + width / 2, gt_counts, width, label="Ground-Truth (Figure 4)", color="coral", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(gt_models, rotation=30, ha="right", fontsize=10)
    ax.set_xlabel("LLM Model", fontsize=11)
    ax.set_ylabel("Number of Papers", fontsize=11)
    ax.set_title("Figure 4 Validation: Extracted vs. Ground-Truth LLM Counts", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                str(int(bar.get_height())), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 4 validation to {output_path}")


def run_exp3() -> dict:
    """Run Experiment 3: LLM Usage Statistics Extraction.

    Returns:
        Dictionary of results and validation metrics.
    """
    setup_logging()
    ensure_dirs()

    data_dir = Path(__file__).parent.parent / "data"
    results_dir = Path(__file__).parent.parent / "results"

    logger.info("=" * 60)
    logger.info("EXP 3: LLM Usage Statistics Extraction and Validation")
    logger.info("=" * 60)

    # Load corpus
    corpus_path = data_dir / "corpus_filtered.csv"
    if corpus_path.exists():
        corpus_df = pd.read_csv(corpus_path)
    else:
        logger.warning("corpus_filtered.csv not found. Running exp_1 first...")
        from exp.run_exp1 import run_exp1
        run_exp1()
        corpus_df = pd.read_csv(corpus_path)

    logger.info(f"Loaded corpus: {len(corpus_df)} papers")

    # Step 1-4: Build LLM extraction matrix
    extraction_matrix = build_llm_extraction_matrix(corpus_df)
    logger.info(f"Extraction matrix: {extraction_matrix.shape}")

    # Step 5: Compute frequency counts
    freq_df = compute_llm_frequency_counts(extraction_matrix)

    logger.info("\nTop LLM Models by Frequency:")
    for _, row in freq_df.head(15).iterrows():
        gt_str = f" (GT: {row['GT_Count']})" if row["GT_Count"] is not None else ""
        match_str = " ✓" if row["Match_GT"] else (" ✗" if row["Match_GT"] is False else "")
        logger.info(f"  {row['Model']}: {row['Count']} papers{gt_str}{match_str}")

    # Step 6-7: Validate statistics
    validation = validate_llm_statistics(extraction_matrix)

    logger.info(f"\nPapers naming specific LLM: {validation['papers_naming_specific_llm']} (target: 50)")
    logger.info(f"Papers with general-purpose LLM: {validation['papers_with_general_purpose']} (target: ~49)")
    logger.info(f"Papers using agentic frameworks: {validation['papers_using_agentic']} (target: 20)")
    logger.info(f"Figure 4 correlation: {validation['figure4_correlation']:.4f} (target: >0.90)")
    logger.info(f"Top model: {validation['top_model']} (expected: ChatGPT)")
    logger.info(f"Second model: {validation['second_model']} (expected: GPT-4)")

    # Step 8: Dataset type identification
    dataset_df = identify_dataset_types(corpus_df)

    # Step 9: Visualizations
    fig4_path = results_dir / "figure4_reproduction.png"
    fig4_val_path = results_dir / "figure4_validation.png"
    plot_figure4_reproduction(freq_df, fig4_path)
    plot_figure4_with_gt_comparison(freq_df, fig4_val_path)

    # Step 10: Save outputs
    extraction_matrix.to_csv(results_dir / "llm_extraction_matrix.csv", index=False)
    freq_df.to_csv(results_dir / "llm_frequency_counts.csv", index=False)
    dataset_df.to_csv(results_dir / "dataset_types.csv", index=False)

    # Agentic papers
    agentic_papers = extraction_matrix[extraction_matrix["is_agentic"] == 1][["Paper_No"]].copy()
    agentic_papers.to_csv(results_dir / "agentic_papers.csv", index=False)

    # Table 1: Domain-specific LLMs
    table1_df = pd.DataFrame(DOMAIN_LLM_TABLE)
    table1_df.to_csv(results_dir / "table1_financial_llms.csv", index=False)

    logger.info(f"Saved llm_extraction_matrix.csv")
    logger.info(f"Saved llm_frequency_counts.csv")
    logger.info(f"Saved dataset_types.csv")
    logger.info(f"Saved agentic_papers.csv ({len(agentic_papers)} papers)")
    logger.info(f"Saved table1_financial_llms.csv")

    results = {
        "papers_naming_specific_llm": validation["papers_naming_specific_llm"],
        "papers_with_general_purpose": validation["papers_with_general_purpose"],
        "papers_with_domain_specific": validation["papers_with_domain_specific"],
        "papers_using_agentic": validation["papers_using_agentic"],
        "figure4_correlation": validation["figure4_correlation"],
        "top_model": validation["top_model"],
        "second_model": validation["second_model"],
        "n_domain_specific_models": validation["n_domain_specific_models_identified"],
        "within_range_naming_llm": validation["within_range_naming_llm"],
        "frequency_table": freq_df.to_dict("records"),
        "specialized_datasets": SPECIALIZED_DATASETS,
    }

    save_json(results, results_dir / "exp3_results.json")
    logger.info("Experiment 3 complete.")

    return results


if __name__ == "__main__":
    results = run_exp3()
    print(f"\nPapers naming specific LLM: {results['papers_naming_specific_llm']} (target: 50)")
    print(f"Papers with general-purpose LLM: {results['papers_with_general_purpose']} (target: ~49)")
    print(f"Papers using agentic frameworks: {results['papers_using_agentic']} (target: 20)")
    print(f"Figure 4 correlation: {results['figure4_correlation']:.4f} (target: >0.90)")
    print(f"Top model: {results['top_model']} (expected: ChatGPT)")
    print(f"Domain-specific models identified: {results['n_domain_specific_models']}")
