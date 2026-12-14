import datetime
from ddgs import DDGS
import inngest
import inngest.fast_api # Adapter that connects inngest to a FastAPI app
import logging
import os
import requests
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI
from inngest.experimental import ai
from rag_ai_agents.data_loader import embed_text, load_and_chunk_pdf
from rag_ai_agents.vector_db import QdrantStorage
from rag_ai_agents.custom_types import RAGChunckAndSrc, RAGQueryResult, RAGSearchResult, RAGUpsertResult

load_dotenv() # Load environment variables

web_url = "https://electronics.stackexchange.com/"
web_search = DDGS(web_url, max_results=5)

# Create the inngest client that serves as the hub for the app
inngest_client = inngest.Inngest(
    app_id="rag_app", # Name of the app in inngest dashboard
    logger=logging.getLogger("uvicorn"), # Inngest logs to uvicorn's console output
    is_production=False, # While in development mode, set to false
    serializer=inngest.PydanticSerializer() # Converts Pydantic models to/from json for step results
)

# Decorator to wrap the PDF inngest 
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf") # Trigger to ingest client server
)

# Async functions are needed for inngest to allow server to stay responsive while waiting for I/O
# this event is needed for an await on something that is asynchronous 
async def rag_ingest_pdf(ctx: inngest.Context):
    """Steps to load and add to the vector DB"""
    def _load(ctx: inngest.Context) -> RAGChunckAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)

        return RAGChunckAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunckAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_text(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)

        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunckAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)

    return ingested.model_dump()

@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)

async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5):
        query_vec = embed_text([question])[0] # Query question that will get embedded to maintain vector DB format
        store = QdrantStorage()
        found = store.search(query_vec, top_k)

        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))
    found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult)

    context_block = "\n\n.".join(f"- {c}" for c in found.contexts)

    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )

    adapter = ai.openai.Adapter(
        auth_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o-mini"
    )

    res = await ctx.step.ai.infer(
        "llm-amswer",
        adapter=adapter,
        body={
            "max_tokens": 1024,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": "You answer questions using only the provided context."},
                {"role": "user", "content": user_content}
            ]
        }
    )

    answer = res["choices"][0]["message"]["content"].strip()
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}

# @inngest_client.create_function(
#     fn_id="Query Duck-Duck-Go",
#     trigger=inngest.TriggerEvent(event="")
# )

# Create Fast API web app
app = FastAPI()

# Mount to inngest's HTTP endpoint on the app ("default path /api/inngest")
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])