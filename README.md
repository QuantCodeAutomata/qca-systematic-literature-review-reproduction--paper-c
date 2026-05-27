# Systematic Literature Review Reproduction: LLMs for Stock Investing

This repository reproduces the systematic literature review on Large Language Models (LLMs) for stock investing, implementing four experiments that validate the paper's corpus construction, classification framework, LLM usage statistics, and empirical backtesting pipeline.

## Repository Structure

```
repo/
├── data/                  # Data loading and storage scripts
│   └── download_data.py   # Downloads price and news data
├── src/                   # Core implementation
│   ├── corpus_builder.py  # exp_1: Literature search & corpus construction
│   ├── classifier.py      # exp_2: Dual-layer classification framework
│   ├── llm_extractor.py   # exp_3: LLM usage statistics extraction
│   ├── sentiment_backtester.py  # exp_4: Sentiment analysis backtesting
│   └── utils.py           # Shared utilities
├── exp/                   # Experiment runner scripts
│   ├── run_exp1.py        # Run corpus construction experiment
│   ├── run_exp2.py        # Run classification experiment
│   ├── run_exp3.py        # Run LLM extraction experiment
│   └── run_exp4.py        # Run backtesting experiment
├── tests/                 # pytest test suite
│   ├── test_exp1.py
│   ├── test_exp2.py
│   ├── test_exp3.py
│   └── test_exp4.py
├── results/               # Outputs: metrics, charts, tables
│   └── RESULTS.md         # Summary of findings
└── README.md
```

## Experiments

### Experiment 1: Corpus Construction
Reproduces the systematic literature search using arXiv API and Google Scholar to identify 84 papers on LLMs for stock investing (2022–2025). Applies inclusion/exclusion criteria and assigns Paper Numbers 1–84 alphabetically.

### Experiment 2: Dual-Layer Classification
Classifies all 84 papers into 8 financial application categories and 9 technical methodology categories. Validates frequency distributions against paper-stated values and computes inter-rater reliability (Cohen's Kappa).

### Experiment 3: LLM Usage Statistics
Extracts LLM model names from paper texts using regex patterns, classifies as general-purpose vs. domain-specific, and validates counts against Figure 4 of the original review.

### Experiment 4: Sentiment Analysis Backtesting
Implements the full LLM sentiment → trading signal → portfolio backtesting pipeline using FinBERT on S&P 100 stocks (2022–2024). Includes look-ahead bias and distraction effect tests.

## Setup

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
# Run all experiments
python exp/run_exp1.py
python exp/run_exp2.py
python exp/run_exp3.py
python exp/run_exp4.py

# Run tests
pytest tests/ -v
```

## Environment Variables

- `MASSIVE_TOKEN`: Massive API key (optional, for alternative data source)
- `OPENAI_API_KEY`: OpenAI API key (optional, for GPT-4/GPT-3.5 sentiment scoring in exp_4)
- `NEWS_API_KEY`: NewsAPI key (optional, for news headline retrieval in exp_4)

## Results

See `results/RESULTS.md` for a summary of all experimental findings.
