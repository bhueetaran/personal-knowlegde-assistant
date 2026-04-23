import os
import tempfile
import streamlit as st
from langchain_ollama import OllamaLLM
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.metrics import precision_score, recall_score, f1_score


def load_and_split_pdf(uploaded_file):
    #PDF Loaded aur chunks mein split krna
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_file_path = tmp_file.name

    loader = PyPDFLoader(tmp_file_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)
    return chunks


def create_vectorstore(chunks):
    #FAISS vector database chunks se create ho raha hai
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def get_answer(vectorstore, query):
    #RANKING ho rhi hai
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(query)

    context = "\n\n".join([d.page_content for d in docs])
    llm = OllamaLLM(model="llama3")

    prompt = f"""
    You are a helpful research assistant.
    Use the following context to answer the question.

    Context:
    {context}
    Question:
    {query}

    Answer clearly and concisely:
    """

    return llm.invoke(prompt)


def calculate_graded_metrics(prediction, ground_truth):
    """Graded metrics: Precision, Recall, and F1 (token overlap)."""
    pred_tokens = set(prediction.lower().split())
    true_tokens = set(ground_truth.lower().split())

    tp = len(pred_tokens & true_tokens)
    fp = len(pred_tokens - true_tokens)
    fn = len(true_tokens - pred_tokens)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return round(precision, 3), round(recall, 3), round(f1, 3)


def calculate_binary_metric(f1_score, threshold=0.75):
    """Binary metric: 1 if F1 ≥ threshold, else 0."""
    return 1 if f1_score >= threshold else 0


def main():
    st.set_page_config(page_title="📚 Personal Knowledge Assistant", layout="wide")
    st.title("📘 Personal Knowledge Assistant using RAG")

    uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

    if uploaded_file:
        st.success("PDF uploaded successfully!")
        chunks = load_and_split_pdf(uploaded_file)
        vectorstore = create_vectorstore(chunks)
        st.success(" Document processed and indexed!")

        query = st.text_input("Ask a question about your document:")

        if query:
            with st.spinner("Thinking..."):
                answer = get_answer(vectorstore, query)
                st.markdown("### Model Answer:")
                st.write(answer)


            st.markdown("---")
            st.subheader("Evaluate Model Answer")

            st.write("To evaluate the model’s accuracy, please enter the **ground truth answer** (the correct answer).")

            ground_truth = st.text_area("Ground Truth Answer:")

            if ground_truth.strip():
                precision, recall, f1 = calculate_graded_metrics(answer, ground_truth)
                binary_result = calculate_binary_metric(f1, threshold=0.75)
                st.markdown("### ✅ Evaluation Results:")
                st.write(f"**Precision:** {precision}")
                st.write(f"**Recall:** {recall}")
                st.write(f"**F1 Score (Graded):** {f1}")
                st.write(f"**Binary Correctness (F1 ≥ 0.75):** {binary_result}")


if __name__ == "__main__":
    main()
