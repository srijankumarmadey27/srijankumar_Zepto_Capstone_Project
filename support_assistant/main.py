import os
from pathlib import Path
from typing import Literal, TypedDict

import chromadb
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from langgraph.graph import END, START, StateGraph

MOCK_LLM = os.getenv("MOCK_LLM", "1") != "0"
BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "zepto_policy"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
_embedder = None
_collection = None


class AskRequest(BaseModel):
    query: str = Field(min_length=1)


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]
    confidence: float = Field(ge=0.0, le=1.0)


class GraphState(TypedDict, total=False):
    query: str
    intent: Literal["policy_question", "general_question"]
    retrieved: list[dict]
    answer: str
    sources: list[str]
    confidence: float
    error: str


PROMPT_TEMPLATE = """
ROLE:
You are Zepto's policy support assistant. Answer customers accurately and only from the supplied Zepto policy context.

CONTEXT:
{context}

TASK:
Answer the customer's question using only the context above. If the context does not contain the answer, say that the available policy context does not specify it.

FORMAT:
Return JSON matching this schema exactly: {{"answer": string, "sources": [string], "confidence": number}}.

LENGTH:
Keep the answer concise: 1-3 sentences, preferably under 80 words.

NEGATIVE CONSTRAINT:
Do not answer using information not present in the provided context. Do not invent policy, prices, dates, eligibility rules, or support channels.

FEW-SHOT EXAMPLE:
Question: How long can I report a damaged grocery item?
Context: Grocery and perishable items may be reported for a return within 24 hours of delivery if damaged, spoiled, or incorrect.
Good answer: {{"answer":"Damaged grocery items may be reported within 24 hours of delivery.","sources":["doc_02"],"confidence":1.0}}

CUSTOMER QUESTION:
{query}
""".strip()


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def ingest_documents() -> None:
    """Load one chunk per required document and upsert it into ChromaDB."""
    collection = get_collection()
    files = sorted(DOCS_DIR.glob("doc_*.txt"))
    if len(files) != 8:
        raise RuntimeError(f"Expected 8 corpus files, found {len(files)}")

    ids = []
    texts = []
    metadatas = []
    for path in files:
        doc_id = path.stem
        text = path.read_text(encoding="utf-8").strip()
        ids.append(doc_id)
        texts.append(text)
        metadatas.append({"document_id": doc_id, "chunk_id": doc_id + "_chunk_01"})

    embeddings = get_embedder().encode(texts, normalize_embeddings=True).tolist()
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


def classify_intent_mock(query: str) -> str:
    keywords = [
        "delivery", "return", "refund", "membership", "tracking",
        "cancel", "gift card", "support hours",
    ]
    lowered = query.lower()
    return "policy_question" if any(k in lowered for k in keywords) else "general_question"


def real_llm():
    """Optional Groq backend. Not used in the graded default mode."""
    from langchain_groq import ChatGroq
    return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0)


def classify_intent(state: GraphState) -> GraphState:
    query = state["query"]
    if MOCK_LLM:
        intent = classify_intent_mock(query)
    else:
        llm = real_llm()
        prompt = f"Classify this query as exactly policy_question or general_question. Query: {query}"
        raw = llm.invoke(prompt).content.strip().lower()
        intent = "policy_question" if "policy_question" in raw else "general_question"
    return {"intent": intent}


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    collection = get_collection()
    query_embedding = get_embedder().encode([query], normalize_embeddings=True).tolist()[0]
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    retrieved = []
    for i, doc in enumerate(result["documents"][0]):
        metadata = result["metadatas"][0][i]
        retrieved.append({
            "id": result["ids"][0][i],
            "document_id": metadata["document_id"],
            "content": doc,
            "distance": result["distances"][0][i],
        })
    return retrieved


def generate_real_answer(query: str, retrieved: list[dict]) -> AnswerResponse:
    llm = real_llm()
    context = "\n\n".join(f"[{x['id']}] {x['content']}" for x in retrieved)
    prompt = PROMPT_TEMPLATE.format(context=context, query=query)
    last_error = ""
    for attempt in range(3):
        correction = ""
        if attempt:
            correction = "\nReturn ONLY valid JSON with answer, sources, and confidence. No markdown fences."
        raw = llm.invoke(prompt + correction).content
        try:
            import json
            data = json.loads(raw)
            return AnswerResponse.model_validate(data)
        except Exception as exc:
            last_error = str(exc)
    return AnswerResponse(
        answer=f"ERROR: Unable to validate the LLM response after 3 attempts: {last_error}",
        sources=[],
        confidence=0.0,
    )


def retrieve_and_answer(state: GraphState) -> GraphState:
    retrieved = retrieve(state["query"], top_k=3)
    if MOCK_LLM:
        snippet = retrieved[0]["content"][:200]
        answer = f"Based on the retrieved context: {snippet}"
        response = AnswerResponse(
            answer=answer,
            sources=[x["id"] for x in retrieved],
            confidence=1.0,
        )
    else:
        response = generate_real_answer(state["query"], retrieved)
    return {
        "retrieved": retrieved,
        "answer": response.answer,
        "sources": response.sources,
        "confidence": response.confidence,
    }


def direct_answer(state: GraphState) -> GraphState:
    if MOCK_LLM:
        response = AnswerResponse(
            answer="I can only answer questions about Zepto policies right now.",
            sources=[],
            confidence=1.0,
        )
    else:
        llm = real_llm()
        prompt = PROMPT_TEMPLATE.format(context="No policy retrieval was requested.", query=state["query"])
        raw = llm.invoke(prompt).content
        try:
            import json
            response = AnswerResponse.model_validate(json.loads(raw))
        except Exception:
            response = AnswerResponse(
                answer="ERROR: The real-LLM response was not valid JSON.",
                sources=[],
                confidence=0.0,
            )
    return {"answer": response.answer, "sources": response.sources, "confidence": response.confidence}


def route_by_intent(state: GraphState) -> str:
    return "retrieve_and_answer" if state["intent"] == "policy_question" else "direct_answer"


def build_graph():
    builder = StateGraph(GraphState)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("retrieve_and_answer", retrieve_and_answer)
    builder.add_node("direct_answer", direct_answer)
    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "retrieve_and_answer": "retrieve_and_answer",
            "direct_answer": "direct_answer",
        },
    )
    builder.add_edge("retrieve_and_answer", END)
    builder.add_edge("direct_answer", END)
    return builder.compile()


app = FastAPI(title="Zepto Support Assistant")
graph = None


@app.on_event("startup")
def startup_event():
    global graph
    ingest_documents()
    graph = build_graph()


@app.post("/ask", response_model=AnswerResponse)
def ask(request: AskRequest) -> AnswerResponse:
    if graph is None:
        raise RuntimeError("Graph has not been initialized")
    result = graph.invoke({"query": request.query})
    return AnswerResponse(
        answer=result["answer"],
        sources=result.get("sources", []),
        confidence=result.get("confidence", 0.0),
    )


@app.get("/health")
def health():
    return {"status": "ok", "mock_llm": MOCK_LLM, "collection": COLLECTION_NAME}
