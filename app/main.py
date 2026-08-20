"""
Terminator-Core real-time chat service.

FastAPI app that loads the trained checkpoint once and streams generated
text over HTTP as it's produced (chunked response, not a single blocking
JSON reply) -- the server-side half of "real-time chat."
"""
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.model_service import service, ModelUnavailableError

app = FastAPI(title="Terminator-Core Chat API")

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(120, ge=1, le=400)
    temperature: float = Field(0.8, ge=0.05, le=2.0)
    top_k: int = Field(40, ge=0, le=200)


@app.get("/health")
def health():
    try:
        service.load()
        return {"status": "ok", "model_loaded": True}
    except ModelUnavailableError as e:
        return {"status": "degraded", "model_loaded": False, "detail": str(e)}


@app.get("/api/info")
def info():
    try:
        service.load()
    except ModelUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return service.meta


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    try:
        service.load()
    except ModelUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))

    def event_source():
        try:
            for delta in service.stream_chat(
                req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
            ):
                # Server-Sent Events framing: each chunk is its own "data:" line.
                # Newlines inside a token piece would break SSE framing, so
                # escape them; the client reverses this before displaying.
                safe = delta.replace("\n", "\\n")
                yield f"data: {safe}\n\n"
            yield "event: done\ndata: [DONE]\n\n"
        except Exception as e:  # noqa: BLE001
            yield f"event: error\ndata: {str(e)}\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Render (and most reverse proxies) buffer responses by default,
            # which would defeat streaming entirely -- this tells the proxy
            # to forward chunks as they arrive instead of waiting to batch them.
            "X-Accel-Buffering": "no",
        },
    )


# Serve the frontend last, so /api/* and /health above take precedence.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
