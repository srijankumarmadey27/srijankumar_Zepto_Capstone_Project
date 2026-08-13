# Zepto Support Assistant — Module 3

## Overview

This project implements the required offline-first Zepto support assistant using a local embedding model, ChromaDB, LangGraph, Pydantic, and FastAPI.

The graded baseline is `MOCK_LLM` left unset or set to `1`. In that mode there is no LLM-provider API call. The retrieval step is still real: the query is embedded locally and searched against ChromaDB.

## Project structure

```text
support_assistant/
├── docs/
│   ├── doc_01.txt
│   ├── doc_02.txt
│   ├── doc_03.txt
│   ├── doc_04.txt
│   ├── doc_05.txt
│   ├── doc_06.txt
│   ├── doc_07.txt
│   └── doc_08.txt
├── main.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Architecture

```text
8 Zepto policy TXT files
        |
        v
INGESTION: ingest_documents() in main.py
(one document = one chunk)
        |
        v
EMBEDDING: SentenceTransformer(all-MiniLM-L6-v2)
        |
        v
ChromaDB persistent collection: zepto_policy
        |
        v
QUERY -> classify_intent (LangGraph)
        |
        +---- policy_question ----> retrieve_and_answer
        |                            |
        |                            +--> embed query
        |                            +--> ChromaDB top-3 cosine retrieval
        |                            +--> generation
        |
        +---- general_question ----> direct_answer
                                     |
                                     +--> generation without retrieval
```

### Stage-by-stage flow

1. **Ingestion:** `ingest_documents()` reads the eight files in `docs/`, validates that all eight exist, and uses one whole document as one chunk.
2. **Embedding:** the same function uses `SentenceTransformer("all-MiniLM-L6-v2")` to generate normalized local embeddings.
3. **Vector storage:** embeddings, text, and document metadata are upserted into the persistent ChromaDB collection named `zepto_policy` under `chroma_db/`.
4. **Intent routing:** the LangGraph `StateGraph` starts at `classify_intent`. In mock mode it uses the required keyword heuristic. A conditional edge routes policy questions to `retrieve_and_answer` and general questions to `direct_answer`.
5. **Retrieval:** `retrieve_and_answer` embeds the incoming query and asks ChromaDB for the top 3 chunks. This retrieval always happens for policy questions, regardless of `MOCK_LLM`.
6. **Generation:** in mock mode, `retrieve_and_answer` returns `Based on the retrieved context: ...` using the first 200 characters of the top chunk. `direct_answer` returns a fixed policy-only message. In optional real-LLM mode, the prompt template below is sent to the configured Groq backend.
7. **Structured output:** `AnswerResponse` validates `answer`, `sources`, and a 0–1 `confidence`. Mock responses are constructed directly by Python, so they are deterministic. The real-LLM policy path attempts JSON validation up to 3 total attempts and returns a clearly marked error response after failure.
8. **API:** FastAPI exposes `POST /ask` and returns the validated response model.

## Structured prompt

The real-LLM path uses this role-context-task-format-length template:

```text
ROLE:
You are Zepto's policy support assistant. Answer customers accurately and only from the supplied Zepto policy context.

CONTEXT:
{context}

TASK:
Answer the customer's question using only the context above. If the context does not contain the answer, say that the available policy context does not specify it.

FORMAT:
Return JSON matching this schema exactly: {"answer": string, "sources": [string], "confidence": number}.

LENGTH:
Keep the answer concise: 1-3 sentences, preferably under 80 words.

NEGATIVE CONSTRAINT:
Do not answer using information not present in the provided context. Do not invent policy, prices, dates, eligibility rules, or support channels.

FEW-SHOT EXAMPLE:
Question: How long can I report a damaged grocery item?
Context: Grocery and perishable items may be reported for a return within 24 hours of delivery if damaged, spoiled, or incorrect.
Good answer: {"answer":"Damaged grocery items may be reported within 24 hours of delivery.","sources":["doc_02"],"confidence":1.0}

CUSTOMER QUESTION:
{query}
```

## Setup in VS Code / Windows

Open this folder in VS Code and open **Terminal → New Terminal**.

### 1. Create and activate a virtual environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first application start may download the `all-MiniLM-L6-v2` model. This is the local embedding model; it is not an LLM-provider API call.

### 3. Run the API in graded mock mode

Leave `MOCK_LLM` unset. The application treats unset as mock mode.

```powershell
uvicorn main:app --reload --port 8000
```

Open another terminal for the calls below.

## Required example calls and raw JSON

### Policy/retrieval example

```powershell
curl.exe -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"query\":\"What is the delivery fee below INR 149?\"}"
```

Example raw response shape:

```json
{"answer":"Based on the retrieved context: Zepto delivers grocery and household essentials to serviceable pin codes within 10 to 30 minutes of order confirmation, depending on the customer's delivery zone and current order volume. Standard delivery is free on orders over INR 149; orders below this threshold incur a flat INR 25 delivery fee.","sources":["doc_01","doc_05","doc_04"],"confidence":1.0}
```

The exact order of the three source IDs can depend on the embedding-library version, but the top result for the example should be `doc_01`.

### General/direct example

```powershell
curl.exe -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"query\":\"What is the capital of France?\"}"
```

Raw response:

```json
{"answer":"I can only answer questions about Zepto policies right now.","sources":[],"confidence":1.0}
```

## Intent heuristic

In mock mode the exact required keywords are:

- `delivery`
- `return`
- `refund`
- `membership`
- `tracking`
- `cancel`
- `gift card`
- `support hours`

A query containing any one of these case-insensitively becomes `policy_question`; all other queries become `general_question`.

## Graph requirements

The graph contains exactly the required named nodes:

- `classify_intent`
- `retrieve_and_answer`
- `direct_answer`

The conditional edge from `classify_intent` selects the appropriate node. `MOCK_LLM` changes only generation/classification behavior; the graph routing itself is independent of the toggle, and policy retrieval always uses real local embeddings + ChromaDB.

## Optional real LLM mode

This is not required for grading. To use Groq, create an API key and set it only in your local environment:

```powershell
$env:MOCK_LLM="0"
$env:GROQ_API_KEY="your-key"
uvicorn main:app --reload --port 8000
```

The code uses `GROQ_MODEL` if supplied, otherwise `llama-3.1-8b-instant`. Never commit an API key to Git.

## Docker

Build:

```powershell
docker build -t zepto-support-assistant .
```

Run the required mock baseline:

```powershell
docker run --rm -p 7860:7860 zepto-support-assistant
```

Then call:

```powershell
curl.exe -X POST http://127.0.0.1:7860/ask -H "Content-Type: application/json" -d "{\"query\":\"How long do I have to report a refund issue?\"}"
```

The Docker image starts Uvicorn on `0.0.0.0:7860` and uses mock mode by default.
