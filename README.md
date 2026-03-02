# Neo4j Compliance Graph with RAG

This project creates a knowledge graph in Neo4j from regulatory documents and enables semantic search with RAG (Retrieval-Augmented Generation) for intelligent Q&A.

## Features

✅ **PDF Parsing** - Extracts text from regulatory documents  
✅ **AI-Powered Extraction** - Uses Gemini to extract structured obligations and clauses  
✅ **Knowledge Graph** - Models relationships between regulations, sections, obligations, penalties, policies, and clauses  
✅ **Vector Embeddings** - Generates semantic embeddings using Gemini embedding-001 (3072 dimensions)  
✅ **RAG Query System** - Natural language Q&A with citations from the knowledge graph  

## Prerequisites

- Python 3.11+
- Neo4j Aura database
- Google API Key (for Gemini)
- PDF files: `reg.pdf` and `policy.pdf`

## Setup Instructions

### 1. Install Dependencies

```bash
# Activate virtual environment
source venv/bin/activate  # On macOS/Linux

# Install required packages
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file with:

```env
URI="neo4j+s://your-instance.databases.neo4j.io"
USERNAME="neo4j"
PASSWORD="your-password"
GOOGLE_API_KEY="your-gemini-api-key"
```

### 3. Ingest Data and Create Graph

```bash
python ingest_graph.py
```

This will:
- Clear existing graph data
- Parse PDFs with pdfplumber
- Extract obligations and clauses using Gemini AI
- Create nodes and relationships in Neo4j
- Generate compliance gap analysis

### 4. Generate Vector Embeddings

```bash
python add_embeddings.py
```

This will:
- Generate embeddings for all Obligation and Clause nodes
- Store 3072-dimension vectors using Gemini embedding-001
- Create vector indexes for semantic search

### 5. Query the RAG System

```bash
python query_rag.py "What are the requirements for customer complaints?"
```

Example queries:
```bash
python query_rag.py "How is customer data protected?"
python query_rag.py "What penalties exist for non-compliance?"
python query_rag.py "What are the board-level obligations?"
```

## Project Structure

```
ingest_graph.py       # Main ingestion script (PDF → Neo4j graph)
add_embeddings.py     # Generate and store vector embeddings
query_rag.py          # RAG query interface with citations
requirements.txt      # Python dependencies
.env                  # Environment variables (not tracked in git)
README.md             # This file
```

## How It Works

### 1. Data Ingestion (`ingest_graph.py`)
- Parses PDFs using pdfplumber for layout-preserving extraction
- Uses Gemini AI to extract structured obligations and clauses from text
- Creates graph nodes: Regulation, Section, Obligation, Penalty, Policy, Clause
- Establishes relationships: HAS_SECTION, HAS_OBLIGATION, HAS_PENALTY, HAS_CLAUSE, COVERS
- Rate limiting (2-second delays) prevents API 403 errors
- Connection stays open for immediate graph viewing

### 2. Embedding Generation (`add_embeddings.py`)
- Generates semantic embeddings for all Obligation and Clause nodes
- Uses Gemini `gemini-embedding-001` model (outputs 3072-dim vectors)
- Stores embeddings as node properties in Neo4j
- Creates vector indexes for fast similarity search
- Rate limiting (1-second delays) for stability

### 3. RAG Query System (`query_rag.py`)
- Accepts natural language questions via command line
- Generates query embedding using Gemini
- Performs vector similarity search in Neo4j (with fallback)
- Retrieves full graph context (penalties, relationships, sources)
- Uses Gemini 2.5-flash to generate answers with citations
- Displays both answer and source context

## Graph Schema

```
(Regulation)-[:HAS_SECTION]->(Section)-[:HAS_OBLIGATION]->(Obligation)-[:HAS_PENALTY]->(Penalty)
(Policy)-[:HAS_CLAUSE]->(Clause)-[:COVERS]->(Obligation)
```

**Node Types:**
- `Regulation` - RBI Customer Service Regulations
- `Section` - Sections within regulations
- `Obligation` - Specific compliance requirements
- `Penalty` - Consequences for non-compliance
- `Policy` - Prosus HR Data Privacy Policy
- `Clause` - Policy statements that address obligations

## Example Queries

**Cypher Queries (Neo4j Browser):**
```cypher
// View compliance gaps
MATCH (o:Obligation)
WHERE NOT (o)<-[:COVERS]-(:Clause)
RETURN o.text as uncovered_obligation

// Find obligations with penalties
MATCH (o:Obligation)-[:HAS_PENALTY]->(p:Penalty)
RETURN o.text, p.text

// Get coverage statistics
MATCH (o:Obligation)
WITH count(o) as total
MATCH (covered:Obligation)<-[:COVERS]-()
RETURN total, count(covered) as covered, 
       total - count(covered) as gaps
```

**RAG Queries (command line):**
```bash
python query_rag.py "What are customer complaint handling requirements?"
python query_rag.py "Explain the Customer Service Committee role"
python query_rag.py "What data protection measures are required?"
```

## Troubleshooting

**Issue:** Embeddings fail with 404 error  
**Solution:** Ensure you have the latest `google-genai` package (not `google-generativeai`)
```bash
pip install --upgrade google-genai
```

**Issue:** Vector search fails with dimension mismatch  
**Solution:** Gemini embedding-001 produces 3072-dim vectors. Recreate indexes:
```python
DROP INDEX obligation_embeddings IF EXISTS
CREATE VECTOR INDEX obligation_embeddings
FOR (o:Obligation) ON (o.embedding)
OPTIONS {indexConfig: {
    `vector.dimensions`: 3072,
    `vector.similarity_function`: 'cosine'
}}
```

**Issue:** API rate limiting (403 errors)  
**Solution:** Script includes built-in delays. If issues persist, increase sleep times in the code.

## Tech Stack

- **Neo4j Aura**: Cloud graph database with vector search (Neo4j 5.11+)
- **Python 3.11**: Core language
- **pdfplumber**: PDF text extraction with layout preservation
- **google-genai**: Gemini API for embeddings and text generation
- **neo4j-driver**: Python driver for Neo4j connectivity

## Sample Output

**Ingestion:**
```
✓ Creating regulation: RBI Customer Service Regulations
  ├─ 3 sections, 13 obligations
  [✓] Found 31 obligations
```

**Embeddings:**
```
[1/26] ✓ Obligation: Banks should ensure prompt resolution...
[26/26] ✓ Clause: We will notify you when updates are made...
✓ All embeddings generated and stored
```

**RAG Query:**
```
QUESTION: What are the requirements for handling customer complaints?

ANSWER:
- All complaints resolved within 30 business days [1]
- Maintain comprehensive tracking system [2]
- Ensure prompt resolution [3]

SOURCES:
[1] Clause: All customer complaints will be resolved within 30 business days
    Source: Prosus Human Resources Data Privacy Policy
[2] Obligation: Banks must maintain a comprehensive complaint tracking system
    Source: RBI Customer Service Regulations > Customer Complaint Resolution
```

## Next Steps

- Add more regulatory documents for broader coverage
- Implement compliance scoring/metrics
- Build web UI for easier querying
- Add more sophisticated compliance gap analysis
- Fine-tune extraction prompts for better accuracy

## License

This is a demo project for educational purposes.
(Regulation)-[:HAS_SECTION]->(Section)-[:HAS_OBLIGATION]->(Obligation)-[:HAS_PENALTY]->(Penalty)
                                                              ↑
(Policy)-[:HAS_CLAUSE]->(Clause)-[:COVERS or :MISSES]-------/
```

## Customization

- **Add more PDFs**: Modify the `prepare_sample_data()` function to include additional documents
- **Improve extraction**: Enhance regex patterns in `extract_regulations_from_text()` and `extract_policy_clauses_from_text()`
- **Add NLP**: Use spaCy or similar libraries for better text extraction
- **Auto-match clauses**: Implement similarity matching to automatically create COVERS relationships
- **Clear graph**: Uncomment `graph_manager.clear_graph()` in main() to reset the database each time

## Troubleshooting

**Connection Error**: Verify your Neo4j credentials in `.env` file
**PDF Not Found**: Ensure `reg.pdf` and `policy.pdf` are in the same directory as the script
**Import Error**: Run `pip install -r requirements.txt` to install dependencies

## Project Structure

```
major1/
├── ingest_graph.py      # Main ingestion script
├── requirements.txt     # Python dependencies
├── .env                # Neo4j credentials
├── reg.pdf             # Regulation document
├── policy.pdf          # Policy document
└── README.md           # This file
```
