from flask import Flask, request, jsonify
from flask_cors import CORS
from pinecone import Pinecone
from ingestion.embeddings import embeddings
from gpt4all import GPT4All
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

# Pinecone client
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("medical-chatbot")

# Load local GPT4All model (will download automatically if not present)
chat_model = GPT4All("ggml-gpt4all-j-v1.3-groovy")  # small, fast, local model

# Helper: retrieve top 5 relevant chunks
def retrieve_chunks(query, top_k=5):
    query_vector = embeddings.embed_query(query)
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )
    return [match['metadata']['text'] for match in results['matches']]

# Generate answer using GPT4All
def generate_answer(prompt):
    return chat_model.generate(prompt, n_predict=200)

# Flask route
@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question", "")
    
    if not question:
        return jsonify({"error": "No question provided"}), 400

    # Retrieve relevant context
    context_chunks = retrieve_chunks(question)

    # Build prompt
    prompt = "Answer the question based on the following medical context:\n\n"
    prompt += "\n\n".join(context_chunks)
    prompt += f"\n\nQuestion: {question}\nAnswer:"

    # Generate answer locally
    answer = generate_answer(prompt)

    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(debug=True)
