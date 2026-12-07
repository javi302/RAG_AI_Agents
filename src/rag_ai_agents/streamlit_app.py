import asyncio
from pathlib import Path
import time

import streamlit as st
import inngest
from dotenv import load_dotenv
import os
import requests

load_dotenv()

# Streamlit command app
st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")

# Run once, then return the same object in every rerun
@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    # Client to only send events and doesn't regestier functions
    return inngest.Inngest(app_id="rag_app", is_production=False)


def save_uploaded_pdf(file) -> Path:
    # Function to upload/save file in streamlit's memory
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)  # Create folder if needed, no error if it exists
    file_path = uploads_dir / file.name # Join file path segments
    file_bytes = file.getbuffer() # Raw bytes of uploaded PDF
    file_path.write_bytes(file_bytes) # Write to disk (overwrites existing file with same name)
    return file_path


async def send_rag_ingest_event(pdf_path: Path) -> None:
    client = get_inngest_client() # Cached client
    await client.send( 
        inngest.Event(
            name="rag/ingest_pdf", # Trigger from main.py
            data={
                "pdf_path": str(pdf_path.resolve()), # Absolute path, so FastAPI finds the file regardless of folder origin
                "source_id": pdf_path.name, # Store in Qdrant's payload
            },
        )
    )


st.title("Upload a PDF to Ingest")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None and st.session_state.get("last_ingested") != uploaded.file_id: # Remember what has been sent and do not re-ingest
    with st.spinner("Uploading and triggering ingestion..."): # Spinner while the block runs
        path = save_uploaded_pdf(uploaded) # Save PDF to disk
        # Kick off the event and block until the send completes
        asyncio.run(send_rag_ingest_event(path))
        # Small pause for user feedback continuity
        time.sleep(0.3)
    # Trigger to confirm event was sent
    st.session_state["last_ingested"] = uploaded.file_id # Skip this file on later re-runs
    st.success(f"Triggered ingestion for: {path.name}")
    st.caption("You can upload another PDF if you like.")

st.divider()
st.title("Ask a question about your PDFs")


async def send_rag_query_event(question: str, top_k: int) -> str:
    client = get_inngest_client()
    result = await client.send( # send() returns a list of event IDs
        inngest.Event(
            name="rag/query_pdf_ai", # Trigger from main.py
            data={
                "question": question,
                "top_k": top_k,
            },
        )
    )

    return result[0]


def _inngest_api_base() -> str:
    # Local dev server default; configurable via env
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")


def fetch_runs(event_id: str) -> list[dict]:
    # Ask Inngest: "Which function runs did this event start, and what's their status?"
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url)
    resp.raise_for_status() # Raise an error on HTTP 4xx/5xx instead of continuing silently
    data = resp.json()
    return data.get("data", []) # List of runs, empty if the run hasn't started yet


def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
    # Function to check the run's status ever 0.5s untol it finishs
    start = time.time()
    last_status = None
    while True:
        runs = fetch_runs(event_id) # Check if event ID is triggered
        if runs: # If triggered
            run = runs[0] 
            status = run.get("status")
            last_status = status or last_status
            if status in ("Completed", "Succeeded", "Success", "Finished"): # Covers different status messages
                return run.get("output") or {} # Status fetch_runs returns
            if status in ("Failed", "Cancelled"):
                raise RuntimeError(f"Function run {status}") # Stop waiting, run will not finish
        if time.time() - start > timeout_s: # Timeout if run is > 120 s
            raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")
        time.sleep(poll_interval_s) # Wait before checking again


with st.form("rag_query_form"):
    # Check if "Ask" is clicked
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
    submitted = st.form_submit_button("Ask") # True only on the re-run caused by clicking Ask

    if submitted and question.strip(): # Ignore empty or whitespace-only questions
        with st.spinner("Sending event and generating answer..."):
            # Send the query event and is /iD back
            event_id = asyncio.run(send_rag_query_event(question.strip(), int(top_k)))
            # #Wait until the query function finishes, then read its return value
            output = wait_for_run_output(event_id)
            answer = output.get("answer", "") # These keys must match what your query function returns
            sources = output.get("sources", [])

        # Show the result
        st.subheader("Answer")
        st.write(answer or "(No answer)")
        if sources:
            st.caption("Sources")
            for s in sources:
                st.write(f"- {s}")