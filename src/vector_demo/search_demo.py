from sentence_transformers import SentenceTransformer, util

from vector_demo import MODEL_NAME

model = SentenceTransformer(MODEL_NAME)

docs = [
    "How to change a flat tyre on your car",
    "Best banana bread recipe",
    "Choosing a second-hand vehicle",
    "Training tips for judo competitions",
    "Fixing a puncture on a bicycle",
]
query = "my wheel has a hole in it"

doc_vectors = model.encode(docs)
query_vector = model.encode(query)

# semantic_search returns one list of hits per query, best first
hits = util.semantic_search(query_vector, doc_vectors, top_k=len(docs))[0]
for hit in hits:
    print(f"{hit['score']:.2f}  {docs[hit['corpus_id']]}")
