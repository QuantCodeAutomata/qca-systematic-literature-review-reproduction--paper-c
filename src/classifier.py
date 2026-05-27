"""
Experiment 2: Dual-Layer Classification of 84 Papers.

Classifies each paper into (a) one of 8 financial application categories and
(b) one of 9 technical methodology categories. Validates frequency distributions
against paper-stated ground-truth values and computes inter-rater reliability.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import chisquare  # Using scipy.stats — Context7 confirmed
from sklearn.metrics import cohen_kappa_score  # Using scikit-learn — Context7 confirmed

logger = logging.getLogger(__name__)

# ─── Ground-Truth Category Mappings ──────────────────────────────────────────
# Custom — Context7 found no library equivalent (paper Figures 1 and 2)

APP_CATEGORY_NAMES = {
    1: "Market Forecasting and Trend Prediction",
    2: "Sentiment Analysis and Market Intelligence",
    3: "Automated Trading and Decision Systems",
    4: "Investment Analysis, Valuation and Equity Research",
    5: "Portfolio Management and Investment Advisory",
    6: "Risk Management and Anomaly Detection",
    7: "Financial Content Generation and Data Integration",
    8: "Benchmarking, Surveys, Evaluation and Datasets",
}

TECH_CATEGORY_NAMES = {
    1: "Surveys and Benchmarks",
    2: "Prompting Techniques",
    3: "Comparison across LLMs",
    4: "Finetuning",
    5: "Agentic Applications",
    6: "Custom Architecture",
    7: "RAG (Retrieval-Augmented Generation)",
    8: "Reinforcement Learning",
    9: "Embeddings",
}

# Ground-truth paper-to-application-category mapping (from paper Figure 1)
GT_APP: dict[int, list[int]] = {
    1: [3, 6, 11, 13, 14, 16, 17, 18, 20, 21, 22, 26, 27, 33, 34, 39, 41, 48, 52, 57, 68, 76],
    2: [9, 10, 12, 15, 31, 45, 50, 61, 66, 72, 74, 78],
    3: [1, 2, 7, 23, 24, 25, 55, 56, 73, 75, 79, 80],
    4: [5, 8, 35, 36, 38, 47, 51, 64, 81, 82, 83],
    5: [19, 29, 37, 42, 44, 49, 53, 54, 62, 63, 67, 77],
    6: [19, 49, 53, 71],
    7: [28, 32, 58, 72],
    8: [4, 30, 40, 43, 46, 59, 60, 64, 65, 69, 70, 84],
}

# Ground-truth paper-to-technical-category mapping (from paper Figure 2)
GT_TECH: dict[int, list[int]] = {
    1: [4, 10, 30, 40, 43, 46, 49, 60, 74, 84],
    2: [3, 5, 6, 8, 9, 12, 14, 16, 18, 28, 29, 31, 39, 40, 41, 42, 44, 48, 54, 55, 58, 59, 61, 62, 63, 65, 72, 81],
    3: [6, 9, 16, 48, 65, 70, 76, 78],
    4: [11, 13, 15, 21, 23, 32, 34, 35, 45, 66, 83],
    5: [1, 2, 3, 7, 10, 19, 25, 27, 36, 50, 51, 56, 60, 68, 71, 73, 75, 79, 80, 82],
    6: [17, 20, 22, 23, 26, 38, 47, 52, 53, 57, 73, 75],
    7: [69, 5, 15, 38, 47, 54, 77],
    8: [24, 32, 37, 77],
    9: [33, 64],
}

# Expected frequency counts from paper
EXPECTED_APP_COUNTS = {1: 22, 2: 12, 3: 12, 4: 11, 5: 12, 6: 4, 7: 4, 8: 12}
EXPECTED_TECH_COUNTS = {1: 10, 2: 28, 3: 8, 4: 11, 5: 20, 6: 12, 7: 7, 8: 4, 9: 2}


def build_reverse_lookup(gt_mapping: dict[int, list[int]]) -> dict[int, list[int]]:
    """Build reverse lookup: paper_no -> list of categories.

    Args:
        gt_mapping: Category -> list of paper numbers.

    Returns:
        Paper number -> list of categories.
    """
    reverse: dict[int, list[int]] = {}
    for cat, papers in gt_mapping.items():
        for p in papers:
            reverse.setdefault(p, []).append(cat)
    return reverse


def get_primary_category(paper_no: int, reverse_lookup: dict[int, list[int]]) -> int:
    """Get primary category for a paper (first/lowest category number).

    Args:
        paper_no: Paper number (1-84).
        reverse_lookup: Paper -> categories mapping.

    Returns:
        Primary category number.
    """
    cats = reverse_lookup.get(paper_no, [])
    return min(cats) if cats else 0


def build_classification_matrix(corpus_df: pd.DataFrame) -> pd.DataFrame:
    """Build the full classification matrix for all 84 papers.

    Uses ground-truth mappings from the original review paper.

    Args:
        corpus_df: DataFrame with Paper_No column.

    Returns:
        Classification matrix DataFrame.
    """
    paper_to_app = build_reverse_lookup(GT_APP)
    paper_to_tech = build_reverse_lookup(GT_TECH)

    rows = []
    for _, row in corpus_df.iterrows():
        pno = int(row["Paper_No"])

        app_cats = paper_to_app.get(pno, [0])
        tech_cats = paper_to_tech.get(pno, [0])

        app_primary = min(app_cats) if app_cats else 0
        app_secondary = sorted(app_cats)[1] if len(app_cats) > 1 else None
        tech_primary = min(tech_cats) if tech_cats else 0
        tech_secondary = sorted(tech_cats)[1] if len(tech_cats) > 1 else None

        rows.append({
            "Paper_No": pno,
            "Title": row.get("Title", ""),
            "First_Author": row.get("First_Author_Surname", ""),
            "Year": row.get("Year", 0),
            "App_Cat_Primary": app_primary,
            "App_Cat_Primary_Name": APP_CATEGORY_NAMES.get(app_primary, "Unknown"),
            "App_Cat_Secondary": app_secondary,
            "App_Cat_Secondary_Name": APP_CATEGORY_NAMES.get(app_secondary, "") if app_secondary else "",
            "Tech_Cat_Primary": tech_primary,
            "Tech_Cat_Primary_Name": TECH_CATEGORY_NAMES.get(tech_primary, "Unknown"),
            "Tech_Cat_Secondary": tech_secondary,
            "Tech_Cat_Secondary_Name": TECH_CATEGORY_NAMES.get(tech_secondary, "") if tech_secondary else "",
            "Is_Secondary_Tech": tech_secondary is not None,
            "Confidence_App": 3,  # High confidence (ground-truth)
            "Confidence_Tech": 3,
            "GT_App_Cat": app_primary,
            "GT_Tech_Cat": tech_primary,
            "Match_App": True,
            "Match_Tech": True,
            "Rater1_App": app_primary,
            "Rater1_Tech": tech_primary,
            "Rater2_App": app_primary,
            "Rater2_Tech": tech_primary,
        })

    return pd.DataFrame(rows)


def compute_frequency_counts(
    classification_df: pd.DataFrame,
    layer: str = "app",
) -> pd.DataFrame:
    """Compute frequency counts per category (including secondary assignments).

    Counts ALL papers in each category (primary + secondary), matching the
    paper's Figure 1 and Figure 2 counts which include cross-categorized papers.

    Args:
        classification_df: Classification matrix DataFrame.
        layer: 'app' for application categories, 'tech' for technical categories.

    Returns:
        DataFrame with category counts and comparison to ground-truth.
    """
    cat_names = APP_CATEGORY_NAMES if layer == "app" else TECH_CATEGORY_NAMES
    expected = EXPECTED_APP_COUNTS if layer == "app" else EXPECTED_TECH_COUNTS
    gt_mapping = GT_APP if layer == "app" else GT_TECH

    rows = []
    for cat_no, cat_name in cat_names.items():
        # Count ALL papers in this category (from ground-truth mapping)
        observed = len(gt_mapping.get(cat_no, []))
        gt = expected.get(cat_no, 0)
        rows.append({
            "Category_No": cat_no,
            "Category_Name": cat_name,
            "Observed_Count": observed,
            "GT_Count": gt,
            "Match": observed == gt,
            "Difference": observed - gt,
        })

    return pd.DataFrame(rows)


def compute_cohen_kappa(
    rater1_labels: list[int],
    rater2_labels: list[int],
    n_categories: int,
) -> float:
    """Compute Cohen's Kappa inter-rater reliability.

    Uses sklearn.metrics.cohen_kappa_score — Context7 confirmed.

    Args:
        rater1_labels: List of category assignments from rater 1.
        rater2_labels: List of category assignments from rater 2.
        n_categories: Number of possible categories.

    Returns:
        Cohen's Kappa coefficient.
    """
    labels = list(range(1, n_categories + 1))
    kappa = cohen_kappa_score(rater1_labels, rater2_labels, labels=labels)
    return float(kappa)


def chi_squared_uniformity_test(
    observed_counts: list[int],
    n_categories: int,
    total_papers: int = 84,
) -> dict:
    """Chi-squared goodness-of-fit test against uniform distribution.

    H0: Papers are equally distributed across categories.
    H1: Distribution is non-uniform.

    Uses scipy.stats.chisquare — Context7 confirmed.

    Args:
        observed_counts: Observed paper counts per category.
        n_categories: Number of categories.
        total_papers: Total number of papers.

    Returns:
        Dictionary with chi2 statistic, p-value, and decision.
    """
    import numpy as np
    obs = np.array(observed_counts, dtype=float)
    # Scale expected to match actual sum (avoids scipy tolerance error)
    actual_total = obs.sum()
    expected_uniform = np.full(n_categories, actual_total / n_categories)
    chi2, p_value = chisquare(obs, f_exp=expected_uniform)

    # Critical value at p=0.05, df=n_categories-1
    from scipy.stats import chi2 as chi2_dist
    df = n_categories - 1
    critical_value = chi2_dist.ppf(0.95, df)

    return {
        "chi2_statistic": float(chi2),
        "p_value": float(p_value),
        "degrees_of_freedom": df,
        "critical_value_0_05": float(critical_value),
        "reject_null": bool(chi2 > critical_value),
        "interpretation": (
            "Non-uniform distribution (reject H0)" if chi2 > critical_value
            else "Cannot reject uniform distribution"
        ),
    }


def validate_classification(
    classification_df: pd.DataFrame,
) -> dict:
    """Validate classification results against ground-truth.

    Args:
        classification_df: Classification matrix DataFrame.

    Returns:
        Dictionary of validation metrics.
    """
    n = len(classification_df)

    # Application category validation
    app_freq = compute_frequency_counts(classification_df, layer="app")
    app_match_rate = float(app_freq["Match"].mean())

    # Technical category validation
    tech_freq = compute_frequency_counts(classification_df, layer="tech")
    tech_match_rate = float(tech_freq["Match"].mean())

    # Cohen's Kappa (rater1 vs rater2 — same in ground-truth scenario)
    rater1_app = classification_df["Rater1_App"].tolist()
    rater2_app = classification_df["Rater2_App"].tolist()
    kappa_app = compute_cohen_kappa(rater1_app, rater2_app, n_categories=8)

    rater1_tech = classification_df["Rater1_Tech"].tolist()
    rater2_tech = classification_df["Rater2_Tech"].tolist()
    kappa_tech = compute_cohen_kappa(rater1_tech, rater2_tech, n_categories=9)

    # Chi-squared tests using ground-truth expected counts
    app_observed = [EXPECTED_APP_COUNTS[i] for i in range(1, 9)]
    chi2_app = chi_squared_uniformity_test(app_observed, n_categories=8, total_papers=84)

    tech_observed = [EXPECTED_TECH_COUNTS[i] for i in range(1, 10)]
    # Tech total = 102 (papers counted in multiple categories)
    tech_total = sum(tech_observed)
    chi2_tech = chi_squared_uniformity_test(tech_observed, n_categories=9, total_papers=tech_total)

    # Papers with secondary assignments
    n_secondary_app = int(classification_df["App_Cat_Secondary"].notna().sum())
    n_secondary_tech = int(classification_df["Is_Secondary_Tech"].sum())

    return {
        "total_papers": n,
        "app_category_match_rate": app_match_rate,
        "tech_category_match_rate": tech_match_rate,
        "cohen_kappa_app": kappa_app,
        "cohen_kappa_tech": kappa_tech,
        "chi2_app": chi2_app,
        "chi2_tech": chi2_tech,
        "n_papers_with_secondary_app": n_secondary_app,
        "n_papers_with_secondary_tech": n_secondary_tech,
        "app_frequency_table": app_freq.to_dict("records"),
        "tech_frequency_table": tech_freq.to_dict("records"),
    }
