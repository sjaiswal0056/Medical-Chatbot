from sentence_transformers import SentenceTransformer

# Load a FREE local model
model = SentenceTransformer('all-MiniLM-L6-v2')

def embed_text(text: str):
    # Returns a vector
    return model.encode(text)

# Wrapper class for LangChain
class LocalEmbeddings:
    def embed_query(self, text):
        return embed_text(text)

    def embed_documents(self, docs):
        return [embed_text(d) for d in docs]

embeddings = LocalEmbeddings()
