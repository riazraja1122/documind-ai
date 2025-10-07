from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict
from typing import List, Optional, Dict
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import requests
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from ddgs import DDGS
import os
import uuid
import json
from datetime import datetime
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

app = FastAPI(title="Enhanced Ollama RAG Chatbot")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
OLLAMA_API_URL = "http://localhost:11434/api"
EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Initialize ChromaDB
chroma_client = chromadb.Client(Settings(
    anonymized_telemetry=False,
    allow_reset=True
))

try:
    collection = chroma_client.get_collection("rag_documents")
except:
    collection = chroma_client.create_collection(
        name="rag_documents",
        metadata={"description": "RAG knowledge base"}
    )

# Models
class QueryRequest(BaseModel):
    question: str
    model: str = "llama3.1"
    mode: str = "rag"
    top_k: int = 3
    chat_id: Optional[str] = None

class WebsiteRequest(BaseModel):
    url: str

class ChatResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    answer: str
    sources: List[dict]
    model_used: str
    mode_used: str

class SaveChatRequest(BaseModel):
    chat_id: str
    title: str
    messages: List[Dict]
    mode: str = "rag"

class ChatHistoryResponse(BaseModel):
    chat_id: str
    title: str
    created_at: str
    message_count: int
    mode: str

# In-memory chat storage
chat_storage = {}

# Helper Functions
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    
    return chunks

def create_embedding(text: str):
    """Create embedding for text"""
    return EMBEDDING_MODEL.encode(text).tolist()

def extract_text_from_pdf(file_content: bytes) -> str:
    """Extract text from PDF"""
    from io import BytesIO
    pdf_reader = PdfReader(BytesIO(file_content))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text

def scrape_website(url: str) -> str:
    """Scrape text from website"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        for script in soup(["script", "style", "nav", "footer"]):
            script.decompose()
        
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to scrape website: {str(e)}")

def add_to_vectordb(chunks: List[str], metadata: dict):
    """Add document chunks to vector database"""
    ids = []
    embeddings = []
    documents = []
    metadatas = []
    
    for i, chunk in enumerate(chunks):
        chunk_id = f"{metadata['source_id']}_chunk_{i}"
        embedding = create_embedding(chunk)
        
        ids.append(chunk_id)
        embeddings.append(embedding)
        documents.append(chunk)
        metadatas.append({**metadata, 'chunk_id': i})
    
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

def retrieve_documents(query: str, top_k: int = 3):
    """Retrieve relevant documents from vector database"""
    try:
        count = collection.count()
        if count == 0:
            return []
        
        query_embedding = create_embedding(query)
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count)
        )
        
        retrieved_docs = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                retrieved_docs.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })
        
        return retrieved_docs
    except Exception as e:
        print(f"Error retrieving documents: {e}")
        return []

def web_search(query: str, max_results: int = 5):
    """Search the web for recent information"""
    try:
        ddgs = DDGS()
        results = list(ddgs.text(query, max_results=max_results))
        
        search_results = []
        for result in results:
            search_results.append({
                'title': result.get('title', ''),
                'snippet': result.get('body', ''),
                'url': result.get('href', '')
            })
        
        return search_results
    except Exception as e:
        print(f"Web search error: {e}")
        return []

def query_ollama(prompt: str, model: str = "llama3.1"):
    """Query Ollama model"""
    try:
        if 'deepseek' in model.lower():
            full_prompt = f"""{prompt}

Please provide a comprehensive, detailed answer. Do NOT include your reasoning process."""
            
        elif 'chevalblanc' in model.lower() or 'gpt-4o-mini' in model.lower():
            full_prompt = f"""[IMPORTANT: Respond in English ONLY.]

{prompt}

[Provide a complete, comprehensive response in English.]"""
        else:
            full_prompt = f"""You are a helpful AI assistant. Provide a comprehensive, detailed, and well-structured response.

{prompt}

Provide a complete answer with clear formatting."""
        
        response = requests.post(
            f"{OLLAMA_API_URL}/generate",
            json={
                "model": model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "num_predict": 2000,
                }
            },
            timeout=180
        )
        response.raise_for_status()
        return response.json()['response'].strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}")

# API Endpoints
@app.get("/")
async def root():
    return {"message": "Enhanced Ollama RAG Chatbot API", "status": "running"}

@app.get("/models")
async def get_models():
    """Get available Ollama models"""
    try:
        response = requests.get(f"{OLLAMA_API_URL}/tags")
        models = response.json()
        return {"models": [model['name'] for model in models.get('models', [])]}
    except:
        return {"models": ["llama3.1:latest", "mistral:latest"]}

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and process PDF file"""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")
    
    try:
        content = await file.read()
        text = extract_text_from_pdf(content)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="No text found in PDF")
        
        chunks = chunk_text(text)
        source_id = str(uuid.uuid4())
        metadata = {
            'source_id': source_id,
            'source_type': 'pdf',
            'filename': file.filename
        }
        add_to_vectordb(chunks, metadata)
        
        return {
            "message": "PDF processed successfully",
            "filename": file.filename,
            "chunks_created": len(chunks),
            "source_id": source_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/ingest-website")
async def ingest_website(request: WebsiteRequest):
    """Scrape and ingest website"""
    try:
        text = scrape_website(request.url)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="No text found")
        
        chunks = chunk_text(text)
        source_id = str(uuid.uuid4())
        metadata = {
            'source_id': source_id,
            'source_type': 'website',
            'url': request.url
        }
        add_to_vectordb(chunks, metadata)
        
        return {
            "message": "Website ingested successfully",
            "url": request.url,
            "chunks_created": len(chunks),
            "source_id": source_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/query", response_model=ChatResponse)
async def query_rag(request: QueryRequest):
    """Query the system"""
    try:
        mode = request.mode
        sources = []
        prompt = ""
        
        if mode == "rag":
            retrieved_docs = retrieve_documents(request.question, request.top_k)
            
            if not retrieved_docs:
                doc_count = collection.count()
                return ChatResponse(
                    answer=f"No documents found. Count: {doc_count}. Upload PDFs or websites first.",
                    sources=[],
                    model_used=request.model,
                    mode_used="rag"
                )
            
            context = "\n\n".join([f"Source {i+1}:\n{doc['text']}" 
                                  for i, doc in enumerate(retrieved_docs)])
            
            prompt = f"""Answer based ONLY on the context below.

Context:
{context}

Question: {request.question}

Answer:"""
            
            sources = [{
                'text': doc['text'][:200] + "...",
                'relevance': 1 - doc['distance'],
                'metadata': doc['metadata'],
                'type': 'document'
            } for doc in retrieved_docs]
        
        elif mode == "web" or mode == "web_search":
            search_results = web_search(request.question, max_results=5)
            
            if not search_results:
                return ChatResponse(
                    answer="Couldn't retrieve web results. Check connection.",
                    sources=[],
                    model_used=request.model,
                    mode_used="web"
                )
            
            context_parts = []
            for i, result in enumerate(search_results, 1):
                context_parts.append(f"""Result {i}:
Title: {result['title']}
Content: {result['snippet']}
URL: {result['url']}
---""")
            
            context = "\n".join(context_parts)
            
            prompt = f"""Answer using ONLY the search results below.

Date: {datetime.now().strftime('%Y-%m-%d')}

Search Results:
{context}

Question: {request.question}

Answer:"""
            
            sources = [{
                'text': result['snippet'],
                'relevance': 1.0,
                'metadata': {
                    'title': result['title'],
                    'url': result['url'],
                    'source_type': 'web_search'
                },
                'type': 'web_search'
            } for result in search_results]
        
        else:  # direct
            prompt = f"""Answer the following question.

Question: {request.question}

Answer:"""
        
        answer = query_ollama(prompt, request.model)
        
        return ChatResponse(
            answer=answer,
            sources=sources,
            model_used=request.model,
            mode_used=mode
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/stats")
async def get_stats():
    """Get stats"""
    try:
        return {
            "total_chunks": collection.count(),
            "collection_name": collection.name
        }
    except Exception as e:
        return {"error": str(e)}

@app.delete("/reset")
async def reset_database():
    """Reset database"""
    global collection
    try:
        chroma_client.delete_collection("rag_documents")
        collection = chroma_client.create_collection(
            name="rag_documents",
            metadata={"description": "RAG knowledge base"}
        )
        return {"message": "Database reset"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Chat History
@app.post("/chat/save")
async def save_chat(request: SaveChatRequest):
    """Save chat"""
    try:
        chat_storage[request.chat_id] = {
            "chat_id": request.chat_id,
            "title": request.title,
            "messages": request.messages,
            "mode": request.mode,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        }
        return {"message": "Saved", "chat_id": request.chat_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chat/list")
async def list_chats():
    """List chats"""
    try:
        chats = []
        for chat_id, chat_data in chat_storage.items():
            chats.append({
                "chat_id": chat_id,
                "title": chat_data["title"],
                "created_at": chat_data["created_at"],
                "message_count": len(chat_data["messages"]),
                "mode": chat_data.get("mode", "rag")
            })
        chats.sort(key=lambda x: x["created_at"], reverse=True)
        return {"chats": chats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chat/{chat_id}")
async def get_chat(chat_id: str):
    """Get chat"""
    if chat_id not in chat_storage:
        raise HTTPException(status_code=404, detail="Not found")
    return chat_storage[chat_id]

@app.delete("/chat/{chat_id}")
async def delete_chat(chat_id: str):
    """Delete chat"""
    if chat_id not in chat_storage:
        raise HTTPException(status_code=404, detail="Not found")
    del chat_storage[chat_id]
    return {"message": "Deleted"}

if __name__ == "__main__":
    import uvicorn
    print("Starting Enhanced Chatbot Server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)