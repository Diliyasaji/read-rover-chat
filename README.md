# ReadRover Chat Service

A RAG (Retrieval-Augmented Generation) powered chat service for the ReadRover library management system. This service provides AI-powered assistance for library users to find books, get recommendations, and access library resources through natural language queries.

## 🌟 Features

- **Natural Language Search**: Ask questions about books and library resources in plain English
- **Book Recommendations**: Get personalized book suggestions based on your interests
- **Knowledge Base**: Access comprehensive library information and policies
- **Multi-Modal Storage**: Supports both document knowledge base and structured book data
- **Cloud & Local Deployment**: Flexible ChromaDB deployment options (local, server, cloud)
- **Health Monitoring**: Built-in health checks and status endpoints

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   FastAPI       │    │   LangGraph      │    │   ChromaDB      │
│   REST API      │───▶│   RAG Pipeline   │───▶│   Vector Store  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌──────────────────┐
                       │   Azure OpenAI   │
                       │   GPT-4o + Ada   │
                       └──────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Azure OpenAI account with GPT-4o and embedding deployments
- ChromaDB (local, server, or cloud)

### Installation

1. **Clone and setup environment:**
```bash
git clone <repository-url>
cd read-rover-chat-service
pip install -r requirements.txt
```

2. **Configure environment variables:**
Create a `.env` file:
```env
# Azure OpenAI (Required)
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4o
AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-ada-002

# ChromaDB (Choose one deployment mode)
# Local mode (default)
CHROMA_PERSIST_DIR=./chroma

# OR Server mode
# CHROMA_SERVER_URL=http://localhost:8000

# OR Cloud mode
# CHROMA_API_KEY=your_cloud_api_key
# CHROMA_TENANT=your_tenant
# CHROMA_DATABASE=ReadRover

# Optional: SQL Database
# SQL_SERVER=your_server.database.windows.net
# SQL_DATABASE=ReadRover
# SQL_USERNAME=your_username
# SQL_PASSWORD=your_password
```

3. **Start the service:**
```bash
python main.py
```

The service will be available at `http://localhost:8000`

## 📖 API Usage

### Health Check
```bash
curl http://localhost:8000/v1/health
```

### Chat Endpoint
```bash
curl -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Can you recommend some science fiction books?",
    "collection_name": "readrover-knowledge"
  }'
```

## 🗂️ Data Management

### Ingesting Documents
```bash
# Ingest text/Word documents into knowledge base
python scripts/ingest_files.py

# Ingest book data from SQL database
python scripts/ingest_sql.py

# Query books directly
python scripts/query_books.py "fantasy novels"
```

## 🧪 Testing

Run the test suite:
```bash
pytest tests/
```

## 🔍 Monitoring

- **Health endpoint**: `/v1/health` - Comprehensive system status
- **Simple health**: `/v1/health/simple` - Basic status for load balancers
- **Logging**: Structured logging with configurable levels

## 🤝 Contributing

1. Fork the repository 
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request