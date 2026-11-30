from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
import faiss
import torch


# Load Bi-Encoder and Cross-Encoder models
bi_encoder_model = SentenceTransformer("BAAI/bge-m3")
cross_encoder_model = CrossEncoder("BAAI/bge-reranker-v2-m3")
tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
# Precompute document embeddings with Bi-Encoder
documents = [
    "යන්ත්‍ර ඉගෙනීම යනු කෘත්‍රිම බුද්ධියේ ශාඛාවක් වන අතර, දත්ත භාවිතයෙන් රටා හඳුනාගෙන පුරෝකථන සිදු කිරීමට පරිගණක පද්ධතිවලට ඉගෙන ගැනීමට හැකියාව ලබා දෙයි.",

    "ගැඹුරු ඉගෙනීම යනු ස්ථර කිහිපයකින් සමන්විත කෘත්‍රිම ස්නායු ජාල භාවිතයෙන් දත්තවල සංකීර්ණ රටා සහ ලක්ෂණ ඉගෙන ගන්නා යන්ත්‍ර ඉගෙනුම් ක්‍රමයකි.",

    "ස්වාභාවික භාෂා සැකසීම මඟින් මිනිසුන් භාවිතා කරන භාෂාව පරිගණකවලට අවබෝධ කර ගැනීමට, විශ්ලේෂණය කිරීමට සහ ජනනය කිරීමට හැකියාව ලබා දේ.",

    "Retrieval-Augmented Generation හෙවත් RAG යනු තොරතුරු ලබාගැනීමේ පද්ධතියක් සහ විශාල භාෂා ආකෘතියක් එකට භාවිතා කරන ක්‍රමයකි. පරිශීලකයාගේ ප්‍රශ්නයට අදාළ ලේඛන දැනුම් පදනමකින් ලබාගෙන ඒවා භාෂා ආකෘතියට සන්දර්භයක් ලෙස ලබා දෙයි.",

    "RAG පද්ධතියකදී ලේඛනවල සංඛ්‍යාත්මක නිරූපණයන් වන embedding දත්ත vector database එකක ගබඩා කරනු ලැබේ. පරිශීලකයා ප්‍රශ්නයක් ලබා දුන් විට එයද embedding එකක් බවට පරිවර්තනය කර සමාන ලේඛන සොයා ගනී.",

    "Cross-encoder ආකෘතියක් මඟින් විමසුම සහ එක් ලේඛනයක් එකට සලකා බලා ඒවා අතර අදාළත්වය සඳහා ලකුණක් ලබා දෙයි. සාමාන්‍යයෙන් එය bi-encoder මඟින් මුලින් ලබාගත් ලේඛන නැවත ශ්‍රේණිගත කිරීමට භාවිතා කරයි.",

    "Bi-encoder ආකෘතියක් මඟින් විමසුම සහ ලේඛන වෙන වෙනම embedding බවට පරිවර්තනය කරයි. ඉන්පසු එම embedding අතර cosine similarity වැනි ක්‍රමයක් භාවිතයෙන් සමානත්වය ගණනය කළ හැකිය.",

    "FAISS යනු විශාල ප්‍රමාණයක dense vector අතර කාර්යක්ෂම similarity search සිදු කිරීම සඳහා භාවිතා කරන පුස්තකාලයකි. RAG පද්ධතිවල අදාළ ලේඛන වේගයෙන් ලබා ගැනීමට එය භාවිතා කළ හැකිය.",

    "Supervised fine-tuning යනු විශේෂිත කාර්යයක් සඳහා සකස් කරන ලද දත්ත කට්ටලයක් භාවිතයෙන් පෙර පුහුණු කළ භාෂා ආකෘතියක් තවදුරටත් පුහුණු කිරීමේ ක්‍රියාවලියකි.",

    "Convolutional neural networks සාමාන්‍යයෙන් රූප වර්ගීකරණ කාර්යයන් සඳහා භාවිතා කරයි. ඒවාට රූප තුළ ඇති දාර, හැඩතල සහ අනෙකුත් අවකාශීය ලක්ෂණ ඉගෙන ගැනීමට හැකිය.",

    "දත්ත සමුදායක indexing භාවිතා කිරීමෙන් අවශ්‍ය දත්ත ඉක්මනින් සොයාගත හැකිය. එමඟින් සම්පූර්ණ දත්ත සමුදායම පරීක්ෂා කිරීමේ අවශ්‍යතාව අඩු වේ.",

    "Reinforcement learning මඟින් පරිසරයක් සමඟ අන්තර්ක්‍රියා කරන agent කෙනෙකුට rewards සහ penalties ලබා දෙමින් සුදුසු ක්‍රියා තෝරා ගැනීමට ඉගෙන ගැනීමට අවස්ථාව ලබා දෙයි."
]



doc_embeddings = bi_encoder_model.encode(documents)
# Initialize FAISS index
faiss_index = faiss.IndexFlatL2(doc_embeddings.shape[1])
faiss_index.add(doc_embeddings)
# Encode query and retrieve top-k candidates
query = "RAG පද්ධතියක අදාළ ලේඛන නැවත ශ්‍රේණිගත කිරීමට Cross-encoder එකක් භාවිතා කරන්නේ කෙසේද?"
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
