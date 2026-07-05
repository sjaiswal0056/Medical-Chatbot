from embeddings import embeddings

vector = embeddings.embed_query("What is diabetes?")
print(len(vector))  # should print something like 384
