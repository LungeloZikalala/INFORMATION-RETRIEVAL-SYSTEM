from flask import Flask, request, jsonify
from flask_cors import CORS
from rag.pipeline import RAGPipeline

app = Flask(__name__)
CORS(app, origins=["http://localhost:3001"])  # Allow requests from React frontend

# Initialize RAG system
rag_pipeline = RAGPipeline()

@app.route('/api/get-answer', methods=['POST'])
def get_answer():
    data = request.get_json()
    print("Received data:", data)  # <-- add this to debug
    query = data.get('query', '') if data else ''
    if not query.strip():
        return jsonify({"error": "Query is required"}), 400
    
    answer = rag_pipeline.run(query)
    return jsonify({"answer": answer})


if __name__ == '__main__':
    app.run(port=5001, debug=True)
