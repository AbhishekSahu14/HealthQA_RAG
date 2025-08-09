import streamlit as st
import faiss
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# ✅ Set page config (must be FIRST Streamlit command)
st.set_page_config(page_title="Healthcare RAG Bot 🤖", layout="wide")

# ✅ Load FAISS index & QA pairs
index = faiss.read_index("faiss_health_index.index")
with open("faiss_health_qa_pairs.pkl", "rb") as f:
    qa_pairs = pickle.load(f)

# ✅ Load embedding model and LLM
embedder = SentenceTransformer("all-MiniLM-L6-v2")
rag_pipeline = pipeline("text2text-generation", model="google/flan-t5-small", max_length=256)

# ✅ Load merged dataset for chart
@st.cache_data
def load_merged_data():
    return pd.read_csv("merged_disease_data.csv")  # Make sure this file exists

merged_df = load_merged_data()

# ✅ Initialize Streamlit UI
st.title("🩺 Healthcare Awareness RAG Q&A Bot")

# ✅ Initialize chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ✅ Input field
query = st.text_input("Ask a health-related question...", "")

# ✅ Run only when button is clicked
if st.button("Get Answer"):
    if query:
        # Embed the query
        query_embedding = embedder.encode([query]).astype('float32')

        # Search top K similar questions
        top_k = 3
        distances, indices = index.search(query_embedding, top_k)

        # Remove duplicates
        unique_pairs = []
        seen = set()
        for i in indices[0]:
            pair = (qa_pairs[i]["question"], qa_pairs[i]["answer"])
            if pair not in seen:
                seen.add(pair)
                unique_pairs.append(pair)

        # Keyword filtering for prevention-related questions
        prevention_keywords = ["precaution", "prevent", "avoid", "safety", "protection"]
        def is_prevention_related(text):
            return any(keyword in text.lower() for keyword in prevention_keywords)

        if is_prevention_related(query):
            filtered_pairs = [(q, a) for q, a in unique_pairs if is_prevention_related(q)]
            context = " ".join([a for _, a in filtered_pairs]) if filtered_pairs else " ".join([a for _, a in unique_pairs])
        else:
            context = " ".join([a for _, a in unique_pairs])

        # Prompt for LLM
        prompt = f"""
You are a knowledgeable healthcare assistant. Given the context below, extract all relevant and complete information to answer the question accurately. If the question is about precautions or prevention, list all measures mentioned.

Context: {context}

Question: {query}

Answer:
"""
        response = rag_pipeline(prompt)[0]['generated_text'].strip()

        # Fallback if response is short or weak
        if len(response.split()) < 5 or "consult" in response.lower():
            if "include:" in context.lower():
                fallback_answer = context.split("include:", 1)[-1].strip().rstrip(".")
                response = fallback_answer

        # ✅ Show answer
        st.subheader("💡 Answer")
        st.markdown(response)

        # ✅ Save to memory
        st.session_state.chat_history.append((query, response))
        # Save retrieved pairs to session for context toggle
        st.session_state.last_context = unique_pairs

# ✅ Show chat history
if st.session_state.chat_history:
    st.markdown("### 🧠 Chat History")
    for i, (q, a) in enumerate(reversed(st.session_state.chat_history)):
        st.write(f"**Q{i+1}:** {q}")
        st.write(f"**A{i+1}:** {a}")

# ✅ Show context toggle
if st.checkbox("📚 Show Retrieved Context"):
    if "last_context" in st.session_state:
        for question, answer in st.session_state.last_context:
            st.write(f"**Q:** {question}")
            st.write(f"**A:** {answer}")
    else:
        st.info("Ask a question to view retrieved context.")

# ✅ Chart for top 5 disease frequency
if st.checkbox("📊 Show Top 5 Diseases by Frequency"):
    top_diseases = merged_df['Disease'].value_counts().nlargest(5)
    fig, ax = plt.subplots()
    top_diseases.plot(kind='bar', ax=ax)
    ax.set_title("Top 5 Most Frequent Diseases")
    ax.set_ylabel("Frequency")
    ax.set_xlabel("Disease")
    st.pyplot(fig)

# ================================
# 🔍 Disease-wise Lookup Tool
# ================================
st.markdown("### 🔍 Disease-wise Lookup")

diseases = merged_df['Disease'].unique()
selected_disease = st.selectbox("Select a disease to view details:", diseases)

if selected_disease:
    row = merged_df[merged_df['Disease'] == selected_disease].iloc[0]
    
    st.write("**Symptoms:**")
    symptoms = [row[col] for col in merged_df.columns if col.startswith("Symptom") and pd.notna(row[col])]
    st.markdown(", ".join(symptoms))

    st.write("**Precautions:**")
    precautions = [row[col] for col in merged_df.columns if col.startswith("Precaution") and pd.notna(row[col])]
    st.markdown(", ".join(precautions))

# ================================
# 🚦 Search by Symptom
# ================================
st.markdown("### 🚦 Search Diseases by Symptom")

symptom_input = st.text_input("Enter a symptom (e.g., headache, fatigue, vomiting):").strip().lower()

if symptom_input:
    symptom_cols = [col for col in merged_df.columns if col.startswith("Symptom")]
    matches = merged_df[merged_df[symptom_cols].apply(lambda row: symptom_input in row.astype(str).str.lower().values, axis=1)]
    
    if not matches.empty:
        st.write(f"#### Diseases related to symptom: `{symptom_input}`")
        for disease in matches['Disease'].unique():
            st.markdown(f"- {disease}")
    else:
        st.warning("No diseases found with this symptom.")

# ================================
# ✅ Precaution Recommender
# ================================
st.markdown("### ✅ Precaution Recommendation")

# Get all unique non-null symptoms across all Symptom columns
symptom_cols = [col for col in merged_df.columns if col.startswith("Symptom")]
all_symptoms = pd.unique(merged_df[symptom_cols].values.ravel())
all_symptoms = sorted([s for s in all_symptoms if isinstance(s, str) and s.strip() != ""])

symptoms_selected = st.multiselect("Select your symptoms:", all_symptoms)


if symptoms_selected:
    symptom_cols = [col for col in merged_df.columns if col.startswith("Symptom")]
    matches = merged_df[merged_df[symptom_cols].apply(lambda row: any(sym in row.values for sym in symptoms_selected), axis=1)]
    
    if not matches.empty:
        precautions_set = set()
        for _, row in matches.iterrows():
            precautions = [row[col] for col in merged_df.columns if col.startswith("Precaution") and pd.notna(row[col])]
            precautions_set.update(precautions)

        if precautions_set:
            st.write("#### Recommended Precautions Based on Symptoms:")
            for p in sorted(precautions_set):
                st.markdown(f"- {p}")
        else:
            st.info("No precautions found for these symptoms.")
    else:
        st.warning("No matching diseases found for selected symptoms.")
