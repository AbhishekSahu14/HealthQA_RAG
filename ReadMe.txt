-> Healthcare Awareness Assistant — RAG + Machine Learning

An intelligent Healthcare Q&A chatbot built using Retrieval-Augmented Generation (RAG), classic ML models, and interactive visualizations.
The system answers medical queries, predicts diseases from symptoms, recommends precautions, and reveals patterns through data analytics.

-> Features:

1. RAG-based Q&A Chatbot

Uses Sentence-BERT to encode health-related text into semantic embeddings.

Stores embeddings in a FAISS index for fast and accurate retrieval.

Generates natural, context-aware responses with Flan-T5 LLM.

Includes fallback handling for unmatched queries.

2. Symptom & Disease Tools

Disease lookup from symptoms.

Precaution recommendation for each disease.

Merged datasets of diseases, symptoms, and precautions for richer insights.

3. Machine Learning Models

Disease prediction (multi-class classification) using Decision Tree, Random Forest, Naive Bayes, XGBoost.

Disease/Symptom clustering (unsupervised) with KMeans.

4.Interactive Visual Analytics

Univariate, bivariate, and multivariate visualizations using Matplotlib.

Insights like Top diseases by frequency and Symptom co-occurrence patterns.

5. Streamlit Deployment

User-friendly UI with chat history, context display, and visual dashboards.

-> Dataset Metadata:

Dataset 1: Symptoms & Diseases
Contains diseases and associated symptoms. Cleaned, stripped strings, and no duplicates.

Dataset 2: Precautions
Disease name with 4 precaution steps (missing values handled).

-> Tech Stack:

Language: Python

Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, FAISS, Sentence-Transformers, Hugging Face Transformers, Streamlit

Models: Flan-T5, DecisionTree, RandomForest, Naive Bayes, XGBoost, KMeans

Deployment: Streamlit