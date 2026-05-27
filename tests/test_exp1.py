"""
Tests for Experiment 1: Systematic Literature Review Corpus Construction.

Validates corpus construction methodology, deduplication, inclusion/exclusion
criteria, paper numbering, and output format.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.corpus_builder import (
    GROUND_TRUTH_CORPUS,
    _extract_surname,
    deduplicate_papers,
    apply_inclusion_exclusion,
    assign_paper_numbers,
    build_corpus,
    validate_corpus,
    INCLUSION_KEYWORDS,
    EQUITY_KEYWORDS,
)


class TestSurnameExtraction:
    """Tests for author surname extraction."""

    def test_simple_name(self):
        assert _extract_surname("John Smith") == "Smith"

    def test_comma_format(self):
        assert _extract_surname("Smith, John") == "Smith"

    def test_single_name(self):
        assert _extract_surname("Madonna") == "Madonna"

    def test_hyphenated_surname(self):
        assert _extract_surname("Mary Lopez-Lira") == "Lopez-Lira"

    def test_whitespace_handling(self):
        assert _extract_surname("  Smith, John  ") == "Smith"

    def test_empty_string(self):
        result = _extract_surname("")
        assert isinstance(result, str)


class TestDeduplication:
    """Tests for paper deduplication logic."""

    def test_exact_title_dedup(self):
        papers = [
            {"Title": "LLM for Stock Investing", "DOI": ""},
            {"Title": "LLM for Stock Investing", "DOI": ""},
            {"Title": "Different Paper", "DOI": ""},
        ]
        result = deduplicate_papers(papers)
        assert len(result) == 2

    def test_case_insensitive_dedup(self):
        papers = [
            {"Title": "LLM for Stock Investing", "DOI": ""},
            {"Title": "llm for stock investing", "DOI": ""},
        ]
        result = deduplicate_papers(papers)
        assert len(result) == 1

    def test_doi_dedup(self):
        papers = [
            {"Title": "Paper A", "DOI": "10.1234/abc"},
            {"Title": "Paper A (preprint)", "DOI": "10.1234/abc"},
        ]
        result = deduplicate_papers(papers)
        assert len(result) == 1

    def test_no_duplicates(self):
        papers = [
            {"Title": "Paper A", "DOI": "10.1234/a"},
            {"Title": "Paper B", "DOI": "10.1234/b"},
            {"Title": "Paper C", "DOI": ""},
        ]
        result = deduplicate_papers(papers)
        assert len(result) == 3

    def test_empty_list(self):
        result = deduplicate_papers([])
        assert result == []


class TestInclusionExclusion:
    """Tests for inclusion/exclusion screening criteria."""

    def test_include_llm_equity_paper(self):
        papers = [{
            "Title": "GPT-4 for Stock Market Prediction",
            "Abstract": "We use large language models to predict stock returns.",
            "Year": 2023,
        }]
        included, excluded = apply_inclusion_exclusion(papers)
        assert len(included) == 1
        assert len(excluded) == 0

    def test_exclude_no_llm(self):
        papers = [{
            "Title": "Technical Analysis for Stock Trading",
            "Abstract": "We use moving averages to predict stock prices.",
            "Year": 2023,
        }]
        included, excluded = apply_inclusion_exclusion(papers)
        assert len(included) == 0
        assert len(excluded) == 1

    def test_exclude_no_equity(self):
        papers = [{
            "Title": "GPT-4 for Credit Scoring",
            "Abstract": "We use large language models for credit risk assessment.",
            "Year": 2023,
        }]
        included, excluded = apply_inclusion_exclusion(papers)
        assert len(included) == 0
        assert len(excluded) == 1

    def test_exclude_old_paper(self):
        papers = [{
            "Title": "BERT for Stock Prediction",
            "Abstract": "We use BERT to predict stock market returns.",
            "Year": 2020,
        }]
        included, excluded = apply_inclusion_exclusion(papers)
        assert len(included) == 0
        assert len(excluded) == 1

    def test_include_2025_paper(self):
        papers = [{
            "Title": "LLaMA for Equity Investing",
            "Abstract": "We use LLaMA to analyze stock market data.",
            "Year": 2025,
        }]
        included, excluded = apply_inclusion_exclusion(papers)
        assert len(included) == 1

    def test_exclusion_reason_recorded(self):
        papers = [{
            "Title": "Technical Analysis",
            "Abstract": "Moving averages for trading.",
            "Year": 2023,
        }]
        _, excluded = apply_inclusion_exclusion(papers)
        assert excluded[0]["Exclusion_Reason"] != ""
        assert excluded[0]["Final_Included"] is False


class TestPaperNumbering:
    """Tests for alphabetical paper numbering."""

    def test_alphabetical_ordering(self):
        papers = [
            {"Title": "Paper C", "First_Author_Surname": "Zhao", "All_Authors": "Zhao et al.", "Year": 2023},
            {"Title": "Paper A", "First_Author_Surname": "Adams", "All_Authors": "Adams et al.", "Year": 2023},
            {"Title": "Paper B", "First_Author_Surname": "Brown", "All_Authors": "Brown et al.", "Year": 2023},
        ]
        df = assign_paper_numbers(papers)
        assert df.iloc[0]["First_Author_Surname"] == "Adams"
        assert df.iloc[1]["First_Author_Surname"] == "Brown"
        assert df.iloc[2]["First_Author_Surname"] == "Zhao"

    def test_sequential_paper_numbers(self):
        papers = [
            {"Title": f"Paper {i}", "All_Authors": f"Author{i} et al.", "Year": 2023}
            for i in range(10)
        ]
        df = assign_paper_numbers(papers)
        assert list(df["Paper_No"]) == list(range(1, 11))

    def test_paper_numbers_start_at_1(self):
        papers = [{"Title": "Paper A", "All_Authors": "Smith et al.", "Year": 2023}]
        df = assign_paper_numbers(papers)
        assert df.iloc[0]["Paper_No"] == 1


class TestGroundTruthCorpus:
    """Tests for the ground-truth corpus data."""

    def test_corpus_size(self):
        assert len(GROUND_TRUTH_CORPUS) == 84

    def test_paper_numbers_sequential(self):
        paper_nos = [p["Paper_No"] for p in GROUND_TRUTH_CORPUS]
        assert paper_nos == list(range(1, 85))

    def test_all_required_fields_present(self):
        required_fields = ["Paper_No", "Title", "First_Author_Surname", "Year", "Venue_Type"]
        for paper in GROUND_TRUTH_CORPUS:
            for field in required_fields:
                assert field in paper, f"Missing field {field} in paper {paper.get('Paper_No')}"

    def test_years_in_valid_range(self):
        for paper in GROUND_TRUTH_CORPUS:
            assert 2022 <= paper["Year"] <= 2025, f"Paper {paper['Paper_No']} has invalid year {paper['Year']}"

    def test_venue_types_valid(self):
        valid_types = {"journal", "conference", "arXiv_preprint", "workshop"}
        for paper in GROUND_TRUTH_CORPUS:
            assert paper["Venue_Type"] in valid_types, \
                f"Paper {paper['Paper_No']} has invalid venue type {paper['Venue_Type']}"

    def test_titles_non_empty(self):
        for paper in GROUND_TRUTH_CORPUS:
            assert len(paper["Title"]) > 0, f"Paper {paper['Paper_No']} has empty title"

    def test_abstracts_non_empty(self):
        for paper in GROUND_TRUTH_CORPUS:
            assert len(paper.get("Abstract", "")) > 0, f"Paper {paper['Paper_No']} has empty abstract"


class TestBuildCorpus:
    """Tests for the full corpus building pipeline."""

    def test_build_corpus_ground_truth(self):
        raw_df, filtered_df, exclusion_df = build_corpus(use_ground_truth=True)
        assert len(filtered_df) == 84
        assert "Paper_No" in filtered_df.columns

    def test_corpus_within_acceptable_range(self):
        _, filtered_df, _ = build_corpus(use_ground_truth=True)
        assert 82 <= len(filtered_df) <= 86

    def test_validate_corpus_passes(self):
        _, filtered_df, _ = build_corpus(use_ground_truth=True)
        validation = validate_corpus(filtered_df)
        assert validation["within_acceptable_range"]
        assert validation["has_paper_numbers"]
        assert validation["paper_numbers_sequential"]

    def test_year_distribution_has_2022_2024(self):
        _, filtered_df, _ = build_corpus(use_ground_truth=True)
        years = filtered_df["Year"].unique()
        assert 2022 in years
        assert 2023 in years or 2024 in years

    def test_majority_arxiv_preprints(self):
        _, filtered_df, _ = build_corpus(use_ground_truth=True)
        arxiv_count = (filtered_df["Venue_Type"] == "arXiv_preprint").sum()
        assert arxiv_count > len(filtered_df) * 0.5, "Expected majority arXiv preprints"

    def test_output_has_required_columns(self):
        _, filtered_df, _ = build_corpus(use_ground_truth=True)
        required_cols = ["Paper_No", "Title", "Year", "Venue_Type", "Abstract"]
        for col in required_cols:
            assert col in filtered_df.columns, f"Missing column: {col}"
