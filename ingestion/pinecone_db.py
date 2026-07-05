import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index_name = "medical-chatbot"

existing_indexes = [index.name for index in pc.list_indexes()]

if index_name in existing_indexes:
    pc.delete_index(index_name)
    print("Old index deleted")

pc.create_index(
    name=index_name,
    dimension=384,   # IMPORTANT: matches free local embeddings
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1"
    )
)

print("Pinecone index created successfully")
