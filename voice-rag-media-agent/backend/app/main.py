import asyncio
import json
import os
import tempfile
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from faster_whisper import WhisperModel

from ai_pipeline.rag.retriever import LectureRetriever
from ai_pipeline.media_agent.prompts import build_visual_plan
from ai_pipeline.media_agent.generator import generate_image_file, generate_video_file

app = FastAPI(title="Voice-to-Media RAG Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MEDIA_DIR = "generated_media"
os.makedirs(MEDIA_DIR, exist_ok=True)
app.mount("/media", StaticFiles(directory=MEDIA_DIR), name="media")

whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
retriever = None


def get_retriever():
    global retriever
    if retriever is None:
        retriever = LectureRetriever()
    return retriever


def transcribe_webm_bytes(audio_bytes: bytes) -> str:
    if len(audio_bytes) < 1000:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp_file:
        tmp_file.write(audio_bytes)
        tmp_path = tmp_file.name
    try:
        segments, _ = whisper_model.transcribe(tmp_path, language="ru", vad_filter=True)
        return " ".join(segment.text.strip() for segment in segments).strip()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


class TextQuery(BaseModel):
    query: str


async def ndjson_pipeline(audio_bytes: bytes | None = None, text_query: str | None = None):
    if audio_bytes is not None:
        transcript = await asyncio.to_thread(transcribe_webm_bytes, audio_bytes)
        if not transcript:
            yield json.dumps({"stage": "error", "transcript": "Речь не распознана. Попробуйте громче."}) + "\n"
            return
        yield json.dumps({"stage": "asr_done", "transcript": transcript}) + "\n"
    else:
        transcript = text_query

    rag = get_retriever()
    citation = await asyncio.to_thread(rag.search, transcript, 3)
    yield json.dumps({
        "stage": "rag_done",
        "transcript": transcript,
        "source_citation": {
            "lecture": citation["lecture"],
            "page": citation["page"],
            "quote": citation["quote"],
        },
    }) + "\n"

    plan = await build_visual_plan(transcript, citation["full_context"])
    image_url = await generate_image_file(plan["image_prompt"])
    yield json.dumps({
        "stage": "image_ready",
        "image_url": image_url,
    }) + "\n"

    video_url = await generate_video_file(image_url)
    yield json.dumps({
        "stage": "video_ready",
        "image_url": image_url,
        "video_url": video_url,
    }) + "\n"


@app.post("/api/voice-to-media")
async def voice_to_media_endpoint(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    return StreamingResponse(ndjson_pipeline(audio_bytes=audio_bytes), media_type="application/x-ndjson")


@app.post("/api/text-to-media")
async def text_to_media_endpoint(payload: TextQuery):
    return StreamingResponse(ndjson_pipeline(text_query=payload.query), media_type="application/x-ndjson")
