# DocuMind AI - Intelligent Document Assistant

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)

A powerful AI-powered document analysis and chat assistant that combines RAG (Retrieval-Augmented Generation), web search, and direct AI chat capabilities. Built with FastAPI backend and modern vanilla JavaScript frontend.

## ✨ Features

### 🎯 Three Intelligent Modes

1. **📚 Document Analysis (RAG Mode)**
   - Upload PDF documents
   - Index website content
   - Ask questions about your documents
   - Get answers with source citations

2. **💡 Direct Chat Mode**
   - General AI conversations
   - Leverage extensive AI knowledge
   - No documents required

3. **🌐 Web Research Mode**
   - Real-time web search
   - Current events and news
   - Latest information retrieval

### 🚀 Core Capabilities

- **Multi-Model Support**: Works with Llama 3.1, Mistral, Qwen, Gemma, DeepSeek R1
- **Vector Search**: Semantic document retrieval using ChromaDB
- **Smart Chunking**: Intelligent text splitting with overlap
- **Chat History**: Auto-save and manage conversations
- **Dark Mode**: Professional UI with theme toggle
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Code Highlighting**: Syntax highlighting for code blocks
- **Message Editing**: Edit and resend messages

## 📋 Prerequisites

- Python 3.8 or higher
- [Ollama](https://ollama.ai/) installed and running
- Modern web browser (Chrome, Firefox, Safari, Edge)

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/riazraja1122/documind-ai.git
cd documind-ai
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
```txt
fastapi==0.104.1
uvicorn==0.24.0
chromadb==0.4.18
sentence-transformers==2.2.2
PyPDF2==3.0.1
beautifulsoup4==4.12.2
requests==2.31.0
duckduckgo-search==3.9.6
python-multipart==0.0.6
reportlab==4.0.7
```

### 3. Install and Setup Ollama

1. Download Ollama from [https://ollama.ai](https://ollama.ai)
2. Install Ollama on your system
3. Pull your desired models:

```bash
ollama pull llama3.1
ollama pull mistral
ollama pull qwen3
ollama pull gemma2:9b
ollama pull deepseek-r1
```

### 4. Start Ollama Server

```bash
ollama serve
```

Ollama should now be running on `http://localhost:11434`

## 🚀 Usage

### Start the Backend Server

```bash
python backend.py
```

The API will be available at `http://localhost:8000`

### Access the Frontend

1. Open `index.html` in your web browser, or
2. Use a simple HTTP server:

```bash
# Python 3
python -m http.server 8080

# Or use Node.js
npx http-server -p 8080
```

Then navigate to `http://localhost:8080`

## 📖 How to Use

### Document Analysis Mode

1. Click on **Document Analysis** tab
2. Upload a PDF or enter a website URL
3. Wait for processing
4. Ask questions about the content
5. Get answers with source citations

### Direct Chat Mode

1. Click on **Direct Chat** tab
2. Ask any question
3. Get responses from AI's knowledge base

### Web Research Mode

1. Click on **Web Research** tab
2. Enter your search query
3. Get real-time information from the web

### Managing Chats

- **New Chat**: Click "✨ New Conversation"
- **Save**: Chats auto-save automatically
- **Load**: Click on any chat in history
- **Delete**: Hover over chat and click 🗑️
- **Switch Models**: Select from dropdown in sidebar

## 🏗️ Architecture

### Backend (FastAPI)

```
backend.py
├── FastAPI Server
├── ChromaDB (Vector Database)
├── SentenceTransformer (Embeddings)
├── Ollama Integration
├── Web Scraping (BeautifulSoup)
├── PDF Processing (PyPDF2)
└── DuckDuckGo Search
```

**Key Endpoints:**
- `POST /upload-pdf` - Upload PDF documents
- `POST /ingest-website` - Index website content
- `POST /query` - Ask questions (RAG/Direct/Web)
- `GET /stats` - Get database statistics
- `POST /chat/save` - Save conversation
- `GET /chat/list` - List all chats
- `DELETE /reset` - Clear all documents

### Frontend (Vanilla JavaScript)

```
index.html
├── Modern UI/UX
├── Three Mode Tabs
├── Chat Management
├── Message Rendering
├── Code Highlighting
├── Dark Mode
└── Responsive Design
```

## 🔧 Configuration

### Backend Configuration (backend.py)

```python
OLLAMA_API_URL = "http://localhost:11434/api"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
```

### Frontend Configuration (index.html)

```javascript
const API_BASE = 'http://localhost:8000';
```

## 📊 API Documentation

Once the server is running, visit:
- Interactive API docs: `http://localhost:8000/docs`
- Alternative docs: `http://localhost:8000/redoc`

## 🎨 Features in Detail

### Intelligent Document Processing

- **Chunking Strategy**: Overlapping chunks for better context
- **Vector Embeddings**: Semantic search using sentence transformers
- **Multiple Sources**: PDFs and websites supported
- **Metadata Tracking**: Source tracking and relevance scoring

### Advanced Chat Features

- **Message Editing**: Edit and resend any message
- **Copy to Clipboard**: Copy messages and code blocks
- **Markdown Support**: Bold, headers, lists, code blocks
- **Syntax Highlighting**: 180+ programming languages
- **Timestamps**: Track conversation flow

### Professional UI/UX

- **Gradient Design**: Modern, eye-catching interface
- **Smooth Animations**: Fade-in effects and transitions
- **Glass Morphism**: Contemporary design elements
- **Custom Scrollbars**: Polished details
- **Responsive Layout**: Works on all screen sizes

## 🔒 Security Notes

- This is a local application designed for personal use
- No authentication is implemented
- CORS is open for development (`allow_origins=["*"]`)
- For production deployment, implement proper security measures

## 🐛 Troubleshooting

### Ollama Connection Issues

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Restart Ollama
ollama serve
```

### CORS Errors

Make sure the backend is running and CORS is properly configured.

### No Documents Found

Upload at least one PDF or website before using RAG mode.

### Model Not Found

Pull the model first:
```bash
ollama pull llama3.1
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ollama](https://ollama.ai/) - Local LLM runtime
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [FastAPI](https://fastapi.tiangolo.com/) - Modern web framework
- [Sentence Transformers](https://www.sbert.net/) - Embeddings
- [Highlight.js](https://highlightjs.org/) - Syntax highlighting
- [Tailwind CSS](https://tailwindcss.com/) - Styling framework

## 📧 Contact

Your Name - [@yourtwitter](https://twitter.com/yourtwitter)

Project Link: [https://github.com/riazraja/documind-ai](https://github.com/riazraja112/documind-ai)

---

⭐ If you find this project useful, please consider giving it a star!

## 🗺️ Roadmap

- [ ] Add support for more document types (DOCX, TXT, MD)
- [ ] Implement user authentication
- [ ] Add persistent storage (SQLite/PostgreSQL)
- [ ] Real-time streaming responses
- [ ] Multi-language support
- [ ] Advanced analytics dashboard
- [ ] Docker containerization
- [ ] Cloud deployment guides
- [ ] Mobile app version

## 📸 Screenshots

### Document Analysis Mode
![Document Analysis](screenshots/rag-mode.png)

### Direct Chat Mode
![Direct Chat](screenshots/direct-mode.png)

### Web Research Mode
![Web Research](screenshots/web-mode.png)

### Dark Mode
![Dark Mode](screenshots/dark-mode.png)

---

Made with ❤️ by Riaz Hussain# documind-ai
# documind-ai
