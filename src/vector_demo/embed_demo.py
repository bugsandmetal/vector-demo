from sentence_transformers import SentenceTransformer, util

from vector_demo import MODEL_NAME

model = SentenceTransformer(MODEL_NAME)

words = ["car", "vehicle", "banana"]
vectors = model.encode(words)

print(len(vectors[0]))  # how many numbers per text
print(vectors[0][:5])  # first five numbers
print(util.cos_sim(vectors[0], vectors[1]))  # car vs vehicle
print(util.cos_sim(vectors[0], vectors[2]))  # car vs banana
