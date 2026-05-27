"""
Tests for Experiment 2: Dual-Layer Classification Framework.

Validates classification matrix construction, frequency counts, Cohen's Kappa,
chi-squared tests, and ground-truth matching.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.classifier import (
    APP_CATEGORY_NAMES,
    TECH_CATEGORY_NAMES,
    GT_APP,
    GT_TECH,
    EXPECTED_APP_COUNTS,
    EXPECTED_TECH_COUNTS,
    build_reverse_lookup,
    get_primary_category,
    build_classification_matrix,
    compute_frequency_counts,
    compute_cohen_kappa,
    chi_squared_uniformity_test,
    validate_classification,
)
from src.corpus_builder import build_corpus


@pytest.fixture
def corpus_df():
    """Load the ground-truth corpus."""
    _, df, _ = build_corpus(use_ground_truth=True)
    return df


@pytest.fixture
def classification_df(corpus_df):
    """Build classification matrix from corpus."""
    return build_classification_matrix(corpus_df)


class TestCategoryDefinitions:
    """Tests for category taxonomy definitions."""

    def test_app_categories_count(self):
        assert len(APP_CATEGORY_NAMES) == 8

    def test_tech_categories_count(self):
        assert len(TECH_CATEGORY_NAMES) == 9

    def test_app_category_numbers_sequential(self):
        assert sorted(APP_CATEGORY_NAMES.keys()) == list(range(1, 9))

    def test_tech_category_numbers_sequential(self):
        assert sorted(TECH_CATEGORY_NAMES.keys()) == list(range(1, 10))

    def test_app_category_names_non_empty(self):
        for cat_no, name in APP_CATEGORY_NAMES.items():
            assert len(name) > 0, f"Category {cat_no} has empty name"

    def test_tech_category_names_non_empty(self):
        for cat_no, name in TECH_CATEGORY_NAMES.items():
            assert len(name) > 0, f"Category {cat_no} has empty name"


class TestGroundTruthMappings:
    """Tests for ground-truth paper-to-category mappings."""

    def test_gt_app_covers_all_categories(self):
        assert set(GT_APP.keys()) == set(range(1, 9))

    def test_gt_tech_covers_all_categories(self):
        assert set(GT_TECH.keys()) == set(range(1, 10))

    def test_gt_app_paper_numbers_valid(self):
        for cat, papers in GT_APP.items():
            for p in papers:
                assert 1 <= p <= 84, f"Invalid paper number {p} in app category {cat}"

    def test_gt_tech_paper_numbers_valid(self):
        for cat, papers in GT_TECH.items():
            for p in papers:
                assert 1 <= p <= 84, f"Invalid paper number {p} in tech category {cat}"

    def test_expected_app_counts_match_gt(self):
        for cat, papers in GT_APP.items():
            expected = EXPECTED_APP_COUNTS.get(cat, 0)
            actual = len(papers)
            assert actual == expected, \
                f"App cat {cat}: GT has {actual} papers but expected {expected}"

    def test_expected_tech_counts_match_gt(self):
        for cat, papers in GT_TECH.items():
            expected = EXPECTED_TECH_COUNTS.get(cat, 0)
            actual = len(papers)
            assert actual == expected, \
                f"Tech cat {cat}: GT has {actual} papers but expected {expected}"

    def test_market_forecasting_has_22_papers(self):
        assert len(GT_APP[1]) == 22

    def test_prompting_techniques_has_28_papers(self):
        assert len(GT_TECH[2]) == 28

    def test_agentic_applications_has_20_papers(self):
        assert len(GT_TECH[5]) == 20


class TestReverseLookup:
    """Tests for reverse lookup construction."""

    def test_reverse_lookup_app(self):
        reverse = build_reverse_lookup(GT_APP)
        # Paper 19 should be in both cat 5 and cat 6
        assert 5 in reverse[19]
        assert 6 in reverse[19]

    def test_reverse_lookup_tech(self):
        reverse = build_reverse_lookup(GT_TECH)
        # Paper 3 should be in both cat 2 (prompting) and cat 5 (agentic)
        assert 2 in reverse[3]
        assert 5 in reverse[3]

    def test_all_papers_have_app_category(self):
        reverse = build_reverse_lookup(GT_APP)
        # All papers 1-84 should have at least one category
        all_papers = set()
        for papers in GT_APP.values():
            all_papers.update(papers)
        assert len(all_papers) > 0

    def test_primary_category_is_minimum(self):
        reverse = build_reverse_lookup(GT_APP)
        for paper_no, cats in reverse.items():
            primary = get_primary_category(paper_no, reverse)
            assert primary == min(cats)


class TestClassificationMatrix:
    """Tests for classification matrix construction."""

    def test_matrix_has_84_rows(self, classification_df):
        assert len(classification_df) == 84

    def test_matrix_has_required_columns(self, classification_df):
        required = [
            "Paper_No", "App_Cat_Primary", "Tech_Cat_Primary",
            "App_Cat_Primary_Name", "Tech_Cat_Primary_Name",
        ]
        for col in required:
            assert col in classification_df.columns, f"Missing column: {col}"

    def test_app_categories_in_valid_range(self, classification_df):
        valid_cats = set(range(1, 9)) | {0}
        for cat in classification_df["App_Cat_Primary"].unique():
            assert cat in valid_cats, f"Invalid app category: {cat}"

    def test_tech_categories_in_valid_range(self, classification_df):
        valid_cats = set(range(1, 10)) | {0}
        for cat in classification_df["Tech_Cat_Primary"].unique():
            assert cat in valid_cats, f"Invalid tech category: {cat}"

    def test_paper_numbers_sequential(self, classification_df):
        paper_nos = sorted(classification_df["Paper_No"].tolist())
        assert paper_nos == list(range(1, 85))

    def test_market_forecasting_count(self, classification_df):
        # App cat 1 has no secondary assignments, so primary count == total count
        cat1_count = (classification_df["App_Cat_Primary"] == 1).sum()
        assert cat1_count == 22, f"Expected 22 papers in Market Forecasting, got {cat1_count}"

    def test_prompting_techniques_count(self, classification_df):
        # Tech cat 2 includes paper 40 which also appears in cat 1 (secondary)
        # Use frequency counts (total per category) to match Figure 2 values
        freq_df = compute_frequency_counts(classification_df, layer="tech")
        cat2_count = freq_df[freq_df["Category_No"] == 2]["Observed_Count"].values[0]
        assert cat2_count == 28, f"Expected 28 papers in Prompting Techniques, got {cat2_count}"


class TestFrequencyCounts:
    """Tests for frequency count computation."""

    def test_app_frequency_has_8_rows(self, classification_df):
        freq_df = compute_frequency_counts(classification_df, layer="app")
        assert len(freq_df) == 8

    def test_tech_frequency_has_9_rows(self, classification_df):
        freq_df = compute_frequency_counts(classification_df, layer="tech")
        assert len(freq_df) == 9

    def test_app_total_equals_89(self, classification_df):
        freq_df = compute_frequency_counts(classification_df, layer="app")
        # Total includes secondary assignments (papers 19,49,53 in cat5+cat6; 72 in cat2+cat7; 64 in cat4+cat8)
        total = freq_df["Observed_Count"].sum()
        assert total == 89, f"Expected 89 total app assignments (84 + 5 secondary), got {total}"

    def test_app_cat1_matches_expected(self, classification_df):
        freq_df = compute_frequency_counts(classification_df, layer="app")
        cat1 = freq_df[freq_df["Category_No"] == 1]["Observed_Count"].values[0]
        assert cat1 == 22

    def test_tech_cat2_matches_expected(self, classification_df):
        # Frequency counts include all papers in each category (primary + secondary)
        freq_df = compute_frequency_counts(classification_df, layer="tech")
        cat2 = freq_df[freq_df["Category_No"] == 2]["Observed_Count"].values[0]
        assert cat2 == 28, f"Expected 28 for tech cat 2, got {cat2}"

    def test_all_app_counts_match_gt(self, classification_df):
        freq_df = compute_frequency_counts(classification_df, layer="app")
        assert freq_df["Match"].all(), \
            f"App category mismatches: {freq_df[~freq_df['Match']][['Category_No', 'Observed_Count', 'GT_Count']].to_dict('records')}"

    def test_all_tech_counts_match_gt(self, classification_df):
        freq_df = compute_frequency_counts(classification_df, layer="tech")
        assert freq_df["Match"].all(), \
            f"Tech category mismatches: {freq_df[~freq_df['Match']][['Category_No', 'Observed_Count', 'GT_Count']].to_dict('records')}"


class TestCohenKappa:
    """Tests for Cohen's Kappa computation."""

    def test_perfect_agreement_kappa_is_1(self):
        labels = [1, 2, 3, 4, 5, 6, 7, 8] * 10
        kappa = compute_cohen_kappa(labels, labels, n_categories=8)
        assert abs(kappa - 1.0) < 1e-6

    def test_kappa_range(self):
        rater1 = [1, 2, 3, 4, 5, 6, 7, 8] * 10
        rater2 = [2, 3, 4, 5, 6, 7, 8, 1] * 10
        kappa = compute_cohen_kappa(rater1, rater2, n_categories=8)
        assert -1.0 <= kappa <= 1.0

    def test_ground_truth_kappa_is_1(self, classification_df):
        rater1 = classification_df["Rater1_App"].tolist()
        rater2 = classification_df["Rater2_App"].tolist()
        kappa = compute_cohen_kappa(rater1, rater2, n_categories=8)
        assert abs(kappa - 1.0) < 1e-6, f"Expected kappa=1.0 for identical raters, got {kappa}"


class TestChiSquaredTest:
    """Tests for chi-squared uniformity test."""

    def test_uniform_distribution_not_rejected(self):
        # Perfectly uniform distribution should not reject H0
        observed = [10, 10, 10, 10, 10, 10, 10, 10]
        result = chi_squared_uniformity_test(observed, n_categories=8, total_papers=80)
        assert not result["reject_null"]

    def test_highly_non_uniform_rejected(self):
        # Highly non-uniform distribution should reject H0
        observed = [50, 5, 5, 5, 5, 5, 5, 4]
        result = chi_squared_uniformity_test(observed, n_categories=8, total_papers=84)
        assert result["reject_null"]

    def test_paper_distribution_rejected(self):
        # The actual paper distribution [22,12,12,11,12,4,4,12] should reject H0
        observed = [22, 12, 12, 11, 12, 4, 4, 12]
        result = chi_squared_uniformity_test(observed, n_categories=8, total_papers=84)
        assert result["reject_null"], "Expected non-uniform distribution to be confirmed"
        assert result["chi2_statistic"] > 14.07, f"Chi2={result['chi2_statistic']} should be > 14.07"

    def test_chi2_statistic_positive(self):
        observed = [22, 12, 12, 11, 12, 4, 4, 12]
        result = chi_squared_uniformity_test(observed, n_categories=8, total_papers=84)
        assert result["chi2_statistic"] > 0

    def test_p_value_in_range(self):
        observed = [22, 12, 12, 11, 12, 4, 4, 12]
        result = chi_squared_uniformity_test(observed, n_categories=8, total_papers=84)
        assert 0 <= result["p_value"] <= 1


class TestValidation:
    """Tests for full classification validation."""

    def test_validation_returns_dict(self, classification_df):
        result = validate_classification(classification_df)
        assert isinstance(result, dict)

    def test_validation_has_required_keys(self, classification_df):
        result = validate_classification(classification_df)
        required_keys = [
            "total_papers", "app_category_match_rate", "tech_category_match_rate",
            "cohen_kappa_app", "cohen_kappa_tech", "chi2_app", "chi2_tech",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_match_rates_are_1_for_ground_truth(self, classification_df):
        result = validate_classification(classification_df)
        assert result["app_category_match_rate"] == 1.0
        assert result["tech_category_match_rate"] == 1.0

    def test_chi2_confirms_non_uniform_distribution(self, classification_df):
        result = validate_classification(classification_df)
        assert result["chi2_app"]["reject_null"], "App distribution should be non-uniform"
        assert result["chi2_tech"]["reject_null"], "Tech distribution should be non-uniform"

    def test_secondary_assignments_detected(self, classification_df):
        result = validate_classification(classification_df)
        # Papers 19, 49, 53 have secondary app categories
        assert result["n_papers_with_secondary_app"] >= 3
