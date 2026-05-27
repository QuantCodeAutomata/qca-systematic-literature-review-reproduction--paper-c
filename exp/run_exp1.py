"""
Experiment 1 Runner: Systematic Literature Review Corpus Construction.

Builds the 84-paper corpus using arXiv search (with ground-truth fallback),
applies inclusion/exclusion criteria, assigns Paper Numbers, and saves outputs.
"""

import json
import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.corpus_builder import (
    build_corpus,
    validate_corpus,
    GROUND_TRUTH_CORPUS,
)
from src.utils import ensure_dirs, save_json, setup_logging

logger = logging.getLogger(__name__)


def run_exp1(use_ground_truth: bool = True) -> dict:
    """Run Experiment 1: Corpus Construction.

    Args:
        use_ground_truth: Use hardcoded ground-truth corpus (True) or live search (False).

    Returns:
        Dictionary of results and validation metrics.
    """
    setup_logging()
    ensure_dirs()

    data_dir = Path(__file__).parent.parent / "data"
    results_dir = Path(__file__).parent.parent / "results"

    logger.info("=" * 60)
    logger.info("EXP 1: Systematic Literature Review Corpus Construction")
    logger.info("=" * 60)

    # Step 1-8: Build corpus
    corpus_raw_df, corpus_filtered_df, exclusion_log_df = build_corpus(
        use_ground_truth=use_ground_truth
    )

    logger.info(f"Raw corpus: {len(corpus_raw_df)} papers")
    logger.info(f"Filtered corpus: {len(corpus_filtered_df)} papers")
    logger.info(f"Excluded papers: {len(exclusion_log_df)} papers")

    # Step 9: Validate corpus
    validation = validate_corpus(corpus_filtered_df)
    logger.info(f"Validation: {validation}")

    # Year distribution
    year_dist = corpus_filtered_df["Year"].value_counts().sort_index()
    logger.info(f"Year distribution:\n{year_dist}")

    # Venue type distribution
    venue_dist = corpus_filtered_df["Venue_Type"].value_counts()
    logger.info(f"Venue type distribution:\n{venue_dist}")

    # Save outputs
    corpus_raw_path = data_dir / "corpus_raw.csv"
    corpus_filtered_path = data_dir / "corpus_filtered.csv"
    corpus_json_path = data_dir / "corpus_metadata.json"
    exclusion_log_path = data_dir / "exclusion_log.csv"

    corpus_raw_df.to_csv(corpus_raw_path, index=False)
    corpus_filtered_df.to_csv(corpus_filtered_path, index=False)
    exclusion_log_df.to_csv(exclusion_log_path, index=False)

    # Save JSON metadata
    corpus_json = corpus_filtered_df.to_dict("records")
    save_json(corpus_json, corpus_json_path)

    logger.info(f"Saved corpus_raw.csv ({len(corpus_raw_df)} papers)")
    logger.info(f"Saved corpus_filtered.csv ({len(corpus_filtered_df)} papers)")
    logger.info(f"Saved corpus_metadata.json")
    logger.info(f"Saved exclusion_log.csv ({len(exclusion_log_df)} papers)")

    # Compile results
    results = {
        "total_papers_raw": len(corpus_raw_df),
        "total_papers_filtered": len(corpus_filtered_df),
        "total_excluded": len(exclusion_log_df),
        "validation": validation,
        "year_distribution": year_dist.to_dict(),
        "venue_type_distribution": venue_dist.to_dict(),
        "output_files": [
            str(corpus_raw_path),
            str(corpus_filtered_path),
            str(corpus_json_path),
            str(exclusion_log_path),
        ],
    }

    # Save results summary
    save_json(results, results_dir / "exp1_results.json")
    logger.info("Experiment 1 complete.")

    return results


if __name__ == "__main__":
    results = run_exp1(use_ground_truth=True)
    print(f"\nCorpus size: {results['total_papers_filtered']} papers")
    print(f"Within acceptable range (82-86): {results['validation']['within_acceptable_range']}")
    print(f"Year distribution: {results['year_distribution']}")
    print(f"Venue types: {results['venue_type_distribution']}")
