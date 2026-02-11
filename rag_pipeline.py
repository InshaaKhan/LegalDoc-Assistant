from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# QA model
qa_model = pipeline("question-answering")

# -----------------------------
# TEXT SPLITTING
# -----------------------------
def split_text_into_chunks(text, chunk_size=500):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)

    return chunks

# -----------------------------
# CREATE EMBEDDINGS + INDEX
# -----------------------------
def create_embeddings(chunks):
    embeddings = embedding_model.encode(chunks)

    embeddings = np.array(embeddings).astype('float32')

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return embeddings, index

# -----------------------------
# SEARCH SIMILAR CHUNKS
# -----------------------------
def search_similar_chunks(question, chunks, embeddings, index):
    question_embedding = embedding_model.encode([question])
    question_embedding = np.array(question_embedding).astype('float32')

    distances, indices = index.search(question_embedding, k=3)

    results = [chunks[i] for i in indices[0]]
    return results

# -----------------------------
# GENERATE AI ANSWER
# -----------------------------
def generate_ai_answer(question, context_chunks):
    context = " ".join(context_chunks)

    result = qa_model(
        question=question,
        context=context
    )

    return result['answer']
