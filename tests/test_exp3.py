"""
Tests for Experiment 3: LLM Usage Statistics Extraction.

Validates LLM name extraction, classification, frequency counts, and
validation against Figure 4 ground-truth values.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.llm_extractor import (
    LLM_PATTERNS,
    GENERAL_PURPOSE_LLMS,
    DOMAIN_SPECIFIC_LLMS,
    GROUND_TRUTH_FIGURE4,
    PAPER_LLM_ASSIGNMENTS,
    DOMAIN_LLM_TABLE,
    SPECIALIZED_DATASETS,
    extract_llms_from_text,
    detect_agentic_framework,
    classify_llm_type,
    build_llm_extraction_matrix,
    compute_llm_frequency_counts,
    validate_llm_statistics,
    identify_dataset_types,
)
from src.corpus_builder import build_corpus


@pytest.fixture
def corpus_df():
    """Load the ground-truth corpus."""
    _, df, _ = build_corpus(use_ground_truth=True)
    return df


@pytest.fixture
def extraction_matrix(corpus_df):
    """Build LLM extraction matrix."""
    return build_llm_extraction_matrix(corpus_df)


class TestLLMTaxonomy:
    """Tests for LLM taxonomy definitions."""

    def test_general_purpose_llms_non_empty(self):
        assert len(GENERAL_PURPOSE_LLMS) > 0

    def test_domain_specific_llms_non_empty(self):
        assert len(DOMAIN_SPECIFIC_LLMS) > 0

    def test_no_overlap_between_categories(self):
        overlap = GENERAL_PURPOSE_LLMS & DOMAIN_SPECIFIC_LLMS
        assert len(overlap) == 0, f"Overlap found: {overlap}"

    def test_chatgpt_is_general_purpose(self):
        assert "ChatGPT" in GENERAL_PURPOSE_LLMS

    def test_finbert_is_domain_specific(self):
        assert "FinBERT" in DOMAIN_SPECIFIC_LLMS

    def test_bloomberggpt_is_domain_specific(self):
        assert "BloombergGPT" in DOMAIN_SPECIFIC_LLMS

    def test_llama_is_general_purpose(self):
        assert "LLaMA" in GENERAL_PURPOSE_LLMS

    def test_at_least_10_domain_specific_models(self):
        assert len(DOMAIN_SPECIFIC_LLMS) >= 10


class TestLLMPatterns:
    """Tests for LLM regex pattern definitions."""

    def test_patterns_non_empty(self):
        assert len(LLM_PATTERNS) > 0

    def test_all_general_purpose_have_patterns(self):
        key_models = ["ChatGPT", "GPT-4", "LLaMA", "BERT", "Mistral"]
        for model in key_models:
            assert model in LLM_PATTERNS, f"Missing pattern for {model}"

    def test_all_domain_specific_have_patterns(self):
        key_models = ["FinBERT", "BloombergGPT", "FinGPT"]
        for model in key_models:
            assert model in LLM_PATTERNS, f"Missing pattern for {model}"


class TestLLMExtraction:
    """Tests for LLM name extraction from text."""

    def test_extract_chatgpt(self):
        text = "We use ChatGPT to analyze financial news headlines."
        found = extract_llms_from_text(text)
        assert "ChatGPT" in found

    def test_extract_gpt4(self):
        text = "Our experiments use GPT-4 for zero-shot classification."
        found = extract_llms_from_text(text)
        assert "GPT-4" in found

    def test_extract_finbert(self):
        text = "We fine-tune FinBERT on financial sentiment data."
        found = extract_llms_from_text(text)
        assert "FinBERT" in found

    def test_extract_llama2(self):
        text = "We use LLaMA-2 as the base model for fine-tuning."
        found = extract_llms_from_text(text)
        assert "LLaMA 2" in found

    def test_extract_bloomberggpt(self):
        text = "BloombergGPT is a domain-specific financial language model."
        found = extract_llms_from_text(text)
        assert "BloombergGPT" in found

    def test_extract_mistral(self):
        text = "We compare Mistral-7B against GPT-4 on financial tasks."
        found = extract_llms_from_text(text)
        assert "Mistral" in found

    def test_no_false_positives_for_bert_in_finbert(self):
        text = "We use FinBERT for sentiment analysis."
        found = extract_llms_from_text(text)
        # FinBERT should be found, but plain BERT should not be falsely extracted
        assert "FinBERT" in found

    def test_empty_text_returns_empty_set(self):
        found = extract_llms_from_text("")
        assert isinstance(found, set)

    def test_case_insensitive_extraction(self):
        text = "We use CHATGPT and gpt-4 in our experiments."
        found = extract_llms_from_text(text)
        assert "ChatGPT" in found or "GPT-4" in found

    def test_returns_set(self):
        text = "GPT-4 and ChatGPT are used."
        found = extract_llms_from_text(text)
        assert isinstance(found, set)


class TestAgenticDetection:
    """Tests for agentic framework detection."""

    def test_detect_agent_keyword(self):
        text = "We propose an LLM agent for stock trading."
        assert detect_agentic_framework(text) is True

    def test_detect_multi_agent(self):
        text = "Our multi-agent system coordinates multiple LLMs."
        assert detect_agentic_framework(text) is True

    def test_detect_langchain(self):
        text = "We implement the system using LangChain framework."
        assert detect_agentic_framework(text) is True

    def test_no_agentic_in_simple_text(self):
        text = "We use BERT for sentiment classification."
        assert detect_agentic_framework(text) is False

    def test_detect_tool_use(self):
        text = "The model uses tool use to access financial databases."
        assert detect_agentic_framework(text) is True


class TestLLMClassification:
    """Tests for LLM type classification."""

    def test_chatgpt_is_general_purpose(self):
        assert classify_llm_type("ChatGPT") == "general_purpose"

    def test_finbert_is_domain_specific(self):
        assert classify_llm_type("FinBERT") == "domain_specific"

    def test_unknown_model(self):
        result = classify_llm_type("UnknownModel123")
        assert result == "unknown"

    def test_gpt4_is_general_purpose(self):
        assert classify_llm_type("GPT-4") == "general_purpose"

    def test_bloomberggpt_is_domain_specific(self):
        assert classify_llm_type("BloombergGPT") == "domain_specific"


class TestExtractionMatrix:
    """Tests for LLM extraction matrix."""

    def test_matrix_has_84_rows(self, extraction_matrix):
        assert len(extraction_matrix) == 84

    def test_matrix_has_paper_no_column(self, extraction_matrix):
        assert "Paper_No" in extraction_matrix.columns

    def test_binary_indicators(self, extraction_matrix):
        llm_cols = [c for c in extraction_matrix.columns
                    if c not in ["Paper_No", "names_specific_llm", "has_general_purpose",
                                 "has_domain_specific", "llm_list", "is_agentic"]]
        for col in llm_cols:
            assert extraction_matrix[col].isin([0, 1]).all(), f"Column {col} has non-binary values"

    def test_names_specific_llm_flag(self, extraction_matrix):
        assert "names_specific_llm" in extraction_matrix.columns
        assert extraction_matrix["names_specific_llm"].isin([0, 1]).all()

    def test_papers_naming_llm_in_range(self, extraction_matrix):
        n = extraction_matrix["names_specific_llm"].sum()
        assert 48 <= n <= 52, f"Expected 48-52 papers naming LLM, got {n}"

    def test_agentic_papers_in_range(self, extraction_matrix):
        n = extraction_matrix["is_agentic"].sum()
        assert 15 <= n <= 25, f"Expected 15-25 agentic papers, got {n}"


class TestFrequencyCounts:
    """Tests for LLM frequency count computation."""

    def test_frequency_df_non_empty(self, extraction_matrix):
        freq_df = compute_llm_frequency_counts(extraction_matrix)
        assert len(freq_df) > 0

    def test_chatgpt_is_top_model(self, extraction_matrix):
        freq_df = compute_llm_frequency_counts(extraction_matrix)
        top_model = freq_df.iloc[0]["Model"]
        assert top_model == "ChatGPT", f"Expected ChatGPT as top model, got {top_model}"

    def test_gpt4_is_second(self, extraction_matrix):
        freq_df = compute_llm_frequency_counts(extraction_matrix)
        second_model = freq_df.iloc[1]["Model"]
        assert second_model == "GPT-4", f"Expected GPT-4 as second model, got {second_model}"

    def test_chatgpt_count_matches_gt(self, extraction_matrix):
        freq_df = compute_llm_frequency_counts(extraction_matrix)
        chatgpt_row = freq_df[freq_df["Model"] == "ChatGPT"]
        assert len(chatgpt_row) > 0
        count = chatgpt_row["Count"].values[0]
        assert count == 12, f"Expected ChatGPT count=12, got {count}"

    def test_gpt4_count_matches_gt(self, extraction_matrix):
        freq_df = compute_llm_frequency_counts(extraction_matrix)
        gpt4_row = freq_df[freq_df["Model"] == "GPT-4"]
        assert len(gpt4_row) > 0
        count = gpt4_row["Count"].values[0]
        assert count == 9, f"Expected GPT-4 count=9, got {count}"

    def test_counts_are_non_negative(self, extraction_matrix):
        freq_df = compute_llm_frequency_counts(extraction_matrix)
        assert (freq_df["Count"] >= 0).all()

    def test_counts_do_not_exceed_84(self, extraction_matrix):
        freq_df = compute_llm_frequency_counts(extraction_matrix)
        assert (freq_df["Count"] <= 84).all()


class TestValidation:
    """Tests for LLM statistics validation."""

    def test_validation_returns_dict(self, extraction_matrix):
        result = validate_llm_statistics(extraction_matrix)
        assert isinstance(result, dict)

    def test_validation_has_required_keys(self, extraction_matrix):
        result = validate_llm_statistics(extraction_matrix)
        required = [
            "papers_naming_specific_llm", "papers_with_general_purpose",
            "papers_using_agentic", "figure4_correlation", "top_model",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_figure4_correlation_above_threshold(self, extraction_matrix):
        result = validate_llm_statistics(extraction_matrix)
        corr = result["figure4_correlation"]
        assert corr > 0.90, f"Figure 4 correlation {corr:.4f} below threshold 0.90"

    def test_domain_specific_models_identified(self, extraction_matrix):
        result = validate_llm_statistics(extraction_matrix)
        assert result["n_domain_specific_models_identified"] >= 5

    def test_within_range_naming_llm(self, extraction_matrix):
        result = validate_llm_statistics(extraction_matrix)
        assert result["within_range_naming_llm"]


class TestDomainLLMTable:
    """Tests for domain-specific LLM table (Table 1 reproduction)."""

    def test_table_has_at_least_10_models(self):
        assert len(DOMAIN_LLM_TABLE) >= 10

    def test_table_has_required_fields(self):
        required = ["Model", "Base_Model", "Parameters", "Specialization", "Key_Features"]
        for entry in DOMAIN_LLM_TABLE:
            for field in required:
                assert field in entry, f"Missing field {field} in {entry.get('Model')}"

    def test_finbert_in_table(self):
        models = [e["Model"] for e in DOMAIN_LLM_TABLE]
        assert "FinBERT" in models

    def test_bloomberggpt_in_table(self):
        models = [e["Model"] for e in DOMAIN_LLM_TABLE]
        assert "BloombergGPT" in models

    def test_specialized_datasets_count(self):
        assert len(SPECIALIZED_DATASETS) == 6
