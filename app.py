import streamlit as st
from pdf_loader import load_pdf
from rag_pipeline import split_text_into_chunks, create_embeddings, search_similar_chunks, generate_ai_answer

st.title("LegalDoc Assistant")

uploaded_file = st.file_uploader("Upload a legal PDF", type="pdf")

if uploaded_file is not None:
    st.success("PDF uploaded successfully!")

    text = load_pdf(uploaded_file)

    
    chunks = split_text_into_chunks(text)

    
    embeddings, index = create_embeddings(chunks)

    
    question = st.text_input("Ask a question about the document")

    if question:
        results = search_similar_chunks(question, chunks, embeddings, index)
        answer = generate_ai_answer(question, results)

        st.subheader("AI Answer:")
        st.write(answer)
