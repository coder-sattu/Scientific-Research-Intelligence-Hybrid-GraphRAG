# Scientific Research Intelligence — Hybrid GraphRAG

<div align="center">

**Evidence-grounded question answering for scientific research literature**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-green)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%2B-blue)](https://react.dev/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Solution](#solution)
- [Key Features](#key-features)
- [Use Cases](#use-cases)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Performance](#performance)
- [Quick Start](#quick-start)
- [Screenshots](#screenshots)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Problem Statement

Researchers face significant challenges when working with scientific literature:

1. **Information Overload**: Hundreds of research papers with inconsistent data formats make it difficult to extract insights systematically
2. **Disconnected Knowledge**: Relationships between entities (catalysts, synthesis methods, performance metrics) are buried in unstructured text
3. **Time-Consuming Manual Analysis**: Researchers spend hours manually cross-referencing papers to answer questions like "Which catalysts have the best stability under alkaline conditions?"
4. **No Unified Query Interface**: No way to ask natural language questions across the entire research corpus and get evidence-backed answers
5. **Citation Validation**: Difficulty verifying that answers are grounded in actual research papers, not hallucinations

---

## 💡 Solution

**Scientific Research Intelligence** is a full-stack Hybrid GraphRAG system that combines:

- **Graph Retrieval** (Neo4j) — Captures entity relationships (8,901 entities, 58,107 relationships)
- **Vector Search** (FAISS + BGE-M3) — Semantic similarity across 5,911 text chunks
- **Keyword Search** (BM25) — Precise term matching
- **LangGraph Agent** — Citation-validated answer generation
- **Interactive Dashboard** — 8-page React interface for exploration

The system ingests research papers from Excel, extracts structured data using rule-based NLP, builds a knowledge graph, and enables natural language queries with evidence-backed answers.

---

## ✨ Key Features

### 🔄 Intelligent Ingestion Pipeline
- **Idempotent & Checkpointed**: Safe to re-run; only processes changed papers
- **Layout-Aware Parsing**: Handles 3 different Excel column layouts automatically
- **Entity Extraction**: Extracts catalysts, materials, crystal phases, synthesis methods, and measurements
- **Relationship Mapping**: Builds 58,107 relationships between entities
- **Measurement Extraction**: Captures 4,733 electrochemical measurements (overpotential, Tafel slope, stability)

### 🔍 Hybrid Retrieval System
- **Graph Retrieval**: Excels at multi-hop reasoning (e.g., catalyst → synthesis → performance)
- **Vector Search**: Semantic similarity with BGE-M3 embeddings
- **BM25**: Precise keyword matching for title/DOI lookups
- **Reranking**: Cross-encoder improves result relevance
- **92.3% Recall@5** on benchmark questions

### 🤖 Citation-Validated AI Agent
- **LangGraph Workflow**: Structured reasoning with multiple nodes
- **Citation Validation**: Rejects hallucinations and fake citations
- **Evidence Grounding**: Every answer includes source paper references
- **Retry Logic**: Automatically retries on hallucination detection
- **Off-Topic Handling**: Gracefully declines unanswerable questions

### 🖥️ Interactive Dashboard
- **8 Pages**: Dashboard, Papers, Chat, Graph Explorer, Ingestion, Hardware, Evaluation, Comparison
- **Real-Time Graph Visualization**: Interactive entity-relationship exploration
- **Hardware Monitoring**: CPU/GPU status and memory usage
- **Ingestion Progress**: Live progress tracking with detailed reports
- **Comparison Analytics**: Side-by-side catalyst performance comparison

### ⚡ Performance Optimization
- **CPU/GPU Switching**: Seamless switching via `.env` configuration
- **Batch Processing**: Configurable batch sizes for embeddings
- **FP16 Support**: Half-precision for GPU acceleration
- **Memory Management**: Automatic batch size halving on OOM errors
- **Atomic Writes**: Corrupt-resistant FAISS index updates

---

## 🎯 Use Cases

### For Researchers
- **Literature Review**: "Compare nickel sulfide catalysts reported in different papers"
- **Method Discovery**: "Which materials were synthesized using hydrothermal methods?"
- **Performance Analysis**: "What is the overpotential of Ni3S2 at 10 mA/cm²?"
- **Stability Assessment**: "Which catalysts have better stability under alkaline conditions?"
- **Multi-Hop Reasoning**: "How are synthesis method, morphology, and electrochemical activity related?"

### For Data Scientists
- **Knowledge Graph Construction**: Automatically build graphs from unstructured text
- **Entity Linking**: Connect entities across multiple papers
- **Measurement Extraction**: Extract structured numerical data from text
- **Relationship Mining**: Discover hidden patterns in research data

### For Organizations
- **Research Intelligence**: Centralized knowledge base for research teams
- **Onboarding**: Help new researchers quickly understand existing literature
- **Decision Support**: Evidence-backed recommendations for experimental directions
- **Gap Analysis**: Identify under-researched areas in the literature

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         React Frontend                           │
│  (Dashboard, Chat, Graph Explorer, Ingestion, Analytics)        │
└─────────────────────────────┬───────────────────────────────────┘
                              │ HTTP/SSE
┌─────────────────────────────▼───────────────────────────────────┐
│                         FastAPI Backend                          │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │   Routes    │  │   Services   │  │      LangGraph       │   │
│  └─────────────┘  └──────────────┘  │      Agent           │   │
│                                       └──────────────────────┘   │
└─────────────────────────────┬───────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
┌───────▼────────┐   ┌────────▼────────┐   ┌──────▼──────┐
│     Neo4j      │   │     SQLite      │   │    FAISS     │
│   (Graph DB)   │   │  (Graph Mirror) │   │ (Vector DB)  │
└────────────────┘   └─────────────────┘   └───────────────┘
        │                     │                     │
        └─────────────────────┴─────────────────────┘
                              │
                    ┌─────────▼─────────┐
                    │  Excel Ingestion   │
                    │  (413 papers)      │
                    └───────────────────┘
```

### Data Flow

1. **Ingestion**: Excel → Entity Extraction → Graph Building → Embedding Generation
2. **Query**: User Question → Hybrid Retrieval (Graph + Vector + BM25) → Reranking → Agent Reasoning → Citation Validation
3. **Response**: Evidence-backed answer with paper references and confidence scores

---

## 🛠️ Tech Stack

### Backend
- **FastAPI**: High-performance async web framework
- **PyTorch**: Deep learning framework (CPU/GPU support)
- **LangGraph**: Agent workflow orchestration
- **Neo4j**: Graph database for entity relationships
- **SQLite**: Lightweight database with graph mirror
- **FAISS**: Vector similarity search
- **BGE-M3**: Multilingual embedding model
- **BM25**: Keyword search algorithm
- **google-genai**: Gemini LLM integration

### Frontend
- **React 18**: UI framework
- **TypeScript**: Type-safe development
- **Vite**: Fast build tool
- **TanStack Query**: Data fetching and caching
- **Cytoscape.js**: Graph visualization
- **TailwindCSS**: Utility-first styling

### Infrastructure
- **Docker**: Containerization
- **Docker Compose**: Multi-container orchestration
- **pytest**: Backend testing
- **Vitest**: Frontend testing

---

## 📁 Project Structure

```
Scientific-Research-Intelligence/
├── sri/
│   ├── backend/
│   │   ├── app/
│   │   │   ├── agents/          # LangGraph agent implementation
│   │   │   ├── api/             # FastAPI routes
│   │   │   ├── core/            # Configuration, hardware, logging
│   │   │   ├── evaluation/      # Benchmark questions and metrics
│   │   │   ├── graph/           # Neo4j client and schema
│   │   │   ├── ingestion/       # Excel parsing and extraction
│   │   │   ├── llm/             # Gemini client
│   │   │   ├── models/          # SQLAlchemy models
│   │   │   ├── retrieval/       # Hybrid retrieval system
│   │   │   └── services/        # Business logic
│   │   ├── scripts/             # Utility scripts (ingest, benchmark)
│   │   ├── tests/               # Backend tests (76 tests)
│   │   ├── requirements.txt     # Python dependencies
│   │   └── .env.example         # Environment template
│   ├── frontend/
│   │   ├── src/
│   │   │   ├── components/      # Reusable components
│   │   │   ├── pages/           # Page components (8 pages)
│   │   │   ├── services/        # API client
│   │   │   └── types/           # TypeScript types
│   │   ├── package.json         # Node dependencies
│   │   └── vite.config.ts       # Vite configuration
│   ├── docs/                    # Architecture and benchmark reports
│   ├── docker-compose.yml       # Multi-container setup
│   └── README.md                # Technical documentation
└── README.md                    # This file
```

---

## 📊 Performance

### Retrieval Benchmark (77 questions, 10 categories)

| Configuration | Recall@5 | MRR |
|---------------|----------|-----|
| BM25 only | 0.783 | 0.745 |
| Graph only (SQLite) | 0.797 | 0.640 |
| **BM25 + Graph** | **0.923** | **0.834** |

### Key Insights
- **Graph retrieval** excels at multi-hop questions (75% vs 0% for BM25)
- **BM25** is better for title and DOI lookups
- **Hybrid approach** combines strengths of both methods

### Dataset Statistics
- **413 papers** ingested from Excel
- **5,911 chunks** for vector search
- **8,901 entities** extracted (catalysts, materials, phases, etc.)
- **58,107 relationships** between entities
- **4,733 measurements** (overpotential, Tafel slope, stability)

### Test Coverage
- **Backend**: 76 tests passed (pytest)
- **Frontend**: 12 tests passed (Vitest)
- **No API keys or network required** for tests (all mocked)

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11–3.13
- Node.js 20+
- Docker (for Neo4j)
- NVIDIA GPU (optional, for acceleration)

### Installation

#### 1. Clone the Repository
```bash
git clone https://github.com/coder-sattu/Scientific-Research-Intelligence-Hybrid-GraphRAG.git
cd Scientific-Research-Intelligence-Hybrid-GraphRAG
```

#### 2. Start Neo4j
```bash
cd sri
export NEO4J_PASSWORD=your-password
docker compose up -d neo4j
# Access Neo4j browser at http://localhost:7474
```

#### 3. Backend Setup
```bash
cd sri/backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set: NEO4J_PASSWORD, GEMINI_API_KEY, GEMINI_MODEL
python -m scripts.check_hardware
python -m scripts.ingest  # First run downloads BGE-M3 (~2.3 GB)
uvicorn app.main:app --reload --port 8000
```

#### 4. Frontend Setup
```bash
cd sri/frontend
npm install
npm run dev
# Access dashboard at http://localhost:5173
```

### Docker Setup (All-in-One)
```bash
cd sri
docker compose up -d --build
# Access at http://localhost:8080
# Run ingestion: docker compose exec backend python -m scripts.ingest
```

### GPU Setup (Optional)
```bash
nvidia-smi  # Check GPU driver
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu124
# Set USE_GPU=true in backend/.env
# Restart backend
```

---

## 📸 Screenshots

### Dashboard
![Dashboard](docs/screenshots/dashboard.png)

### Graph Explorer
![Graph Explorer](docs/screenshots/graph-explorer.png)

### Chat Interface
![Chat](docs/screenshots/chat.png)

### Ingestion Progress
![Ingestion](docs/screenshots/ingestion.png)

---

## 🧪 Running Tests

```bash
# Backend tests
cd sri/backend
pytest  # 76 tests passed

# Frontend tests
cd sri/frontend
npm test  # 12 tests passed

# Benchmark
cd sri/backend
python -m scripts.run_benchmark  # Retrieval metrics
python -m scripts.run_benchmark --answers  # + answer quality metrics
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Write tests for new features
- Follow existing code style
- Update documentation as needed
- Ensure all tests pass before submitting

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **BAAI/bge-m3** for the multilingual embedding model
- **Google Gemini** for LLM capabilities
- **Neo4j** for the graph database
- The open-source community for the amazing tools and libraries

---

## 📧 Contact

- **GitHub**: [@coder-sattu](https://github.com/coder-sattu)
- **Project**: [Scientific Research Intelligence](https://github.com/coder-sattu/Scientific-Research-Intelligence-Hybrid-GraphRAG)

---

## ⭐ Star the Repository

If you find this project useful, please consider giving it a star on GitHub!

<div align="center">

**Built with ❤️ for the scientific research community**

</div>
