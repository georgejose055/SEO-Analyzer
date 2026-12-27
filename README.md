# SEO Analyzer

**Machine learning and readability analysis for web content**

A Streamlit application that helps prioritize web pages for editorial review using content-quality indicators. It extracts page text, computes readability and structural features, flags thin content, and compares text similarity.

## Features

- Flesch reading ease and basic text statistics
- Random Forest content-quality classification
- Semantic similarity using Sentence Transformers, with fallback behavior
- Thin-content detection and exploratory model visualizations

## Technology

Python · Streamlit · scikit-learn · BeautifulSoup · NLTK · Sentence Transformers · pandas

## Run locally

Create a Python environment (the repository specifies Python 3.12.7), install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use URLs or text that you have permission to analyze. Initial model or language-resource downloads may require internet access. The application can generate demonstration training data if saved models or data are unavailable.

## Repository guide

- `app.py` — interactive analysis interface
- `seo_pipeline.ipynb` — analysis/model-development notebook
- `requirements.txt` — Python dependencies
- Model and data files — project artifacts; only load trusted serialized models

## Evaluation

![Confusion matrix](confusion_matrix.png)

![Feature importances](feature_importances.png)

These are project evaluation artifacts, not an independent guarantee of search-engine rankings. The classifier is a prototype and should be evaluated against representative labeled data before use in production.
