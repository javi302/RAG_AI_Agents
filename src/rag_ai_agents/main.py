import datetime
import inngest
import inngest.fast_api # Adapter that connects inngest to a FastAPI app
import logging
import os
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI
from inngest.experimental import ai
from rag_ai_agents.data_loader import embed_text, load_and_chunk_pdf
from rag_ai_agents.vector_db import QdrantStorage
from rag_ai_agents.custom_types import RAGChunckAndSrc, RAGQueryResult, RAGSearchResult, RAGUpsertResult

load_dotenv() # Load environment variables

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

# Create Fast API web app
app = FastAPI()

# Mount to inngest's HTTP endpoint on the app ("default path /api/inngest")
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf])