import time
import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from embeddings import embeddings

load_dotenv()

# Load PDF
loader = PyPDFLoader("data/medical_book.pdf")
documents = loader.load()

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(documents)

# Pinecone client
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("medical-chatbot")

# Smaller batch size (IMPORTANT)
BATCH_SIZE = 50
MAX_RETRIES = 5

def upload_batch(vectors, batch_num):
    for attempt in range(MAX_RETRIES):
        try:
            index.upsert(vectors=vectors)
            print(f"✅ Uploaded batch {batch_num}")
            return
        except Exception as e:
            print(f"⚠️ Batch {batch_num} failed (attempt {attempt+1})")
            time.sleep(5)

    raise Exception(f"❌ Batch {batch_num} failed after retries")

# Upload loop
batch_num = 1
for i in range(0, len(chunks), BATCH_SIZE):
    batch = []
    for j, doc in enumerate(chunks[i:i+BATCH_SIZE]):
        vector = embeddings.embed_query(doc.page_content)
        batch.append({
            "id": f"doc-{i+j}",
            "values": vector,
            "metadata": {"text": doc.page_content}
        })

    upload_batch(batch, batch_num)
    batch_num += 1
    time.sleep(1)  # rate-limit protection

print("🎉 ALL medical data uploaded successfully!")
