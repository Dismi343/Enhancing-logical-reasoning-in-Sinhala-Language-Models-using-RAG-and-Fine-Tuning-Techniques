from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
import faiss
import torch


# Load Bi-Encoder and Cross-Encoder models
bi_encoder_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")
tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
# Precompute document embeddings with Bi-Encoder
documents = [
    "Machine learning is a branch of artificial intelligence that enables computers to learn patterns from data and make predictions without being explicitly programmed.",
    
    "Deep learning uses artificial neural networks with multiple layers to learn complex representations from large datasets.",
    
    "Natural language processing focuses on enabling computers to understand, interpret, and generate human language.",
    
    "Retrieval-Augmented Generation (RAG) combines information retrieval with a language model. Relevant documents are retrieved from a knowledge base and provided to the language model as context.",
    
    "In a RAG system, a vector database stores numerical representations called embeddings. When a user submits a query, the query is converted into an embedding and similar documents are retrieved.",
    
    "A cross-encoder receives a query and a candidate document together and calculates a relevance score. It is commonly used to rerank documents retrieved by a bi-encoder.",
    
    "A bi-encoder independently converts queries and documents into vector representations. Similarity between the vectors can then be calculated using cosine similarity or another distance measure.",
    
    "FAISS is a library for efficient similarity search over dense vectors. It is commonly used to retrieve the nearest document embeddings for a given query embedding.",
    
    "Supervised fine-tuning trains a pretrained language model on a task-specific dataset so that the model can perform better on the target task.",
    
    "Convolutional neural networks are commonly used for image classification because they can learn spatial features from images.",
    
    "Database indexing improves the efficiency of database queries by allowing the database system to locate relevant records without scanning the entire table.",
    
    "Reinforcement learning trains an agent through interactions with an environment, using rewards and penalties to encourage desirable behavior."
]


doc_embeddings = bi_encoder_model.encode(documents)
# Initialize FAISS index
faiss_index = faiss.IndexFlatL2(doc_embeddings.shape[1])
faiss_index.add(doc_embeddings)
# Encode query and retrieve top-k candidates
query = "How does a cross-encoder improve document retrieval in a RAG system?"
query_embedding = bi_encoder_model.encode([query])

_, top_k_indices = faiss_index.search(query_embedding, k=10)
top_k_docs = [documents[i] for i in top_k_indices[0]]
pairs = [
    (query, document)
    for document in top_k_docs
]
scores = cross_encoder_model.predict(pairs)

reranked_results = sorted(
    zip(top_k_docs, scores),
    key=lambda item: item[1],
    reverse=True
)

reranked_docs = [document for document, score in reranked_results]

for document, score in reranked_results:
    print(f"{score:.4f}: {document}")
