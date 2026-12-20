# Human or AI? Text Origin Miner

**DS-311 Data Mining · Semester Project P04 · Group 7 · BS-AI 2024F (Section A) · NUST Balochistan Campus · Fall 2026**
Instructor: Dr. Zirak Khan · Lab: Syed Daniyal Asghar

Can **classical text mining** (TF-IDF, Naive Bayes, Logistic Regression, SVM, Random Forest, K-means; no deep learning) tell
**(1)** whether a news article was written by a human or an LLM, and **(2)** which of six LLMs wrote it?

**Live app:** https://textoriginminer-cqnfuf6yqynccs4dtrg4bx.streamlit.app

> ⚠️ **Ethics.** AI-text detectors make mistakes, including on genuine human writing. This is a course research demo and must **never** be used to accuse anyone of using AI.

## Team

| Member | Reg. no. | Lead role | Mining technique |
|---|---|---|---|
| Syed Ali Asghar (team lead) | 508491 | Mining lead | Attribution classifier: Linear SVM vs Random Forest, word vs character n-grams |
| Waniya Khan | 527292 | Data lead | Clustering: TruncatedSVD + K-means; outliers; leakage check |
| Duaa Amna Durrani | 514986 | Product lead | Detection classifier: Naive Bayes vs Logistic Regression; Streamlit app |

## Results (test split unless stated)

| Task | Best model | Macro-F1 | Baseline |
|---|---|---|---|
| Detection (human vs AI) | TF-IDF word 1–2-grams + Logistic Regression | 0.988 (human recall 0.999) | 0.464 (always "AI") |
| Attribution (6 LLMs) | TF-IDF char 3–5-grams + Linear SVM | 0.925 (validation) | 0.175 (stratified dummy) |
| Clustering (k = 7 vs sources) | SVD (100) + K-means | ARI 0.009 → clusters follow topic, not generator | 0 (random) |

Known limitation: leftover NYT website lines alone separate human from AI texts (macro-F1 0.864), so part of the detection score comes from dataset artefacts. Robustness on unseen data is measured in notebook 05.

## Notebooks

Each notebook runs on its own, top to bottom, on free Google Colab (Runtime → Run all). All start with the same shared cleaning cell (`load_clean`), so every member works on identical data.

| Notebook | Owner | What it does | Open |
|---|---|---|---|
| `01_data_quality_eda.ipynb` | Waniya | Data-quality report, cleaning rules, TF-IDF → TruncatedSVD, K-means, outliers, leakage + shortcut check | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/TextOriginMiner/blob/main/notebooks/01_data_quality_eda.ipynb) |
| `02_baseline_detection.ipynb` | Duaa | EDA plots, Naive Bayes vs Logistic Regression detection, test scores, error analysis, saves `detector.joblib` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/TextOriginMiner/blob/main/notebooks/02_baseline_detection.ipynb) |
| `03_features_attribution.ipynb` | Ali | Style features + Mann-Whitney U, word/char TF-IDF, chi-squared, attribution (SVM vs RF), 5-fold CV, saves `attributor.joblib` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/TextOriginMiner/blob/main/notebooks/03_features_attribution.ipynb) |
| `05_raid_robustness.ipynb` | Waniya | Expert module: detector on unseen generators, domains and attacks (RAID) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/TextOriginMiner/blob/main/notebooks/05_raid_robustness.ipynb) |
| `06_minilm_vs_tfidf.ipynb` | Ali | Expert module: MiniLM sentence embeddings vs TF-IDF (T4 GPU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/TextOriginMiner/blob/main/notebooks/06_minilm_vs_tfidf.ipynb) |

## App

`app/streamlit_app.py`: paste a text → (1) probability it is AI-written, (2) most likely generator, (3) highlighted tell-tale words, (4) style dashboard against the median of each source.

Run locally:
```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```
The models in `app/models/` (`detector.joblib`, `attributor.joblib`) are saved by notebooks 02 and 03. `scikit-learn` in `app/requirements.txt` must match the version printed by those notebooks. On Streamlit Cloud, deploy with **Python 3.12**.

## Data

- **Defactify Text Dataset**: `Rajarshi-Roy-research/Defactify_Text_Dataset` (Hugging Face). R. Roy et al., "A Comprehensive Dataset for Human vs. AI Generated Text Detection," DeFactify 4.0 Workshop, 2025, arXiv:2510.22874. Licence: see the dataset card.
- **RAID**: `liamdugan/raid` (MIT licence). L. Dugan et al., "RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors," ACL 2024, arXiv:2405.07940.

The data is downloaded inside the notebooks and is not stored in this repository.

## AI-use disclosure

Generative AI (Claude) helped draft code, explanations and the report. Every member ran the notebooks, checked the results and can explain each line of their own module.
