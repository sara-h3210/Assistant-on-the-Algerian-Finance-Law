# Assistant on the Algerian Finance Law (RAG)

Answers questions on the Algerian finance laws 2025 and 2026, cites the article, year
and Journal officiel page, and refuses when the corpus has no answer.

## Requirements

Python 3.10+ and [Ollama](https://ollama.com) installed and running.

## Installation and launch

```bash
ollama pull qwen2.5:7b-instruct
pip install -r requirements.txt
streamlit run interface.py
```

## Contents

- `finance_law_rag.ipynb`: the full pipeline and all measurements
- `test_set.csv`: the 30 test questions (18 factual, 2 amendment, 5 year-on-year, 5 out of corpus)
- `chunks_article.json`, `embeddings_article.npy`: the index used by the interface
- `results.json`, `run_manual_check.csv`, `labels.csv`: measurements and manual labels
- Bonus: `test_set_ar.csv`, `run_arabic.csv`, `labels_ar.csv`, `embedding_comparison.csv`, `results_bonus.json`

## Results

Recall@5 100%, answer accuracy 88% (22/25), correct citations 92% (23/25),
correct refusals 100% (5/5).

## Authors

Bounafa Douaa Aya, Chaghi Belsem, Boumedien Sarah

This tool does not constitute legal or tax advice. Always check the Journal officiel.
