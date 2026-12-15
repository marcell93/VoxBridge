#!/usr/bin/env python3
"""Fast local MT for VoxBridge (Helsinki-NLP Opus-MT / Marian).

OpenAI-compatible chat endpoint so VoxBridge `translator = "http"` works:
  POST /v1/chat/completions

Uses MarianMTModel directly (transformers v5 removed pipeline('translation')).
Typical CPU latency after warm-up: ~50–200 ms.
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from transformers import MarianMTModel, MarianTokenizer
import uvicorn

app = FastAPI(title="VoxBridge Opus-MT")
_models: dict[tuple[str, str], tuple[MarianTokenizer, MarianMTModel]] = {}


def get_pair(source: str, target: str) -> tuple[MarianTokenizer, MarianMTModel]:
    key = (source, target)
    if key not in _models:
        name = f"Helsinki-NLP/opus-mt-{source}-{target}"
        print(f"Loading MT model {name} …")
        t0 = time.perf_counter()
        tok = MarianTokenizer.from_pretrained(name)
        model = MarianMTModel.from_pretrained(name)
        model.eval()
        _models[key] = (tok, model)
        print(f"Loaded {name} in {int((time.perf_counter() - t0) * 1000)} ms")
    return _models[key]


# Tech loanwords Marian often mangles (es→en). Apply before encode.
_GLOSSARY_ES_EN = [
    (re.compile(r"\bdeployamos\b", re.I), "hacemos el deploy de"),
    (re.compile(r"\bdeployar\b", re.I), "hacer deploy de"),
    (re.compile(r"\bdeploy\b", re.I), "deploy"),
    (re.compile(r"\bpull request\b", re.I), "pull request"),
    (re.compile(r"\bSlack\b"), "Slack"),
]


def apply_glossary(text: str, source: str, target: str) -> str:
    if source == "es" and target == "en":
        for pat, repl in _GLOSSARY_ES_EN:
            text = pat.sub(repl, text)
    return text


def translate_text(text: str, source: str, target: str) -> str:
    text = apply_glossary(text, source, target)
    tok, model = get_pair(source, target)
    batch = tok([text], return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        # beam=1: ~2× faster on CPU for short call utterances.
        gen = model.generate(**batch, max_new_tokens=96, num_beams=1, do_sample=False)
    return tok.decode(gen[0], skip_special_tokens=True)


def detect_pair_from_system(system: str) -> tuple[str, str]:
    s = (system or "").lower()
    m = re.search(r"from\s+([a-z]{2})\s+to\s+([a-z]{2})", s)
    if m:
        return m.group(1), m.group(2)
    m = re.search(r"from\s+([a-z]{2})\s+into\s+([a-z]{2})", s)
    if m:
        return m.group(1), m.group(2)
    if "spanish" in s and "english" in s:
        if s.find("spanish") < s.find("english"):
            return "es", "en"
        return "en", "es"
    return "es", "en"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: list[ChatMessage] = Field(default_factory=list)
    temperature: Optional[float] = 0.0


class TranslateRequest(BaseModel):
    text: str
    source: str = "es"
    target: str = "en"


@app.get("/health")
def health():
    return {
        "ok": True,
        "engine": "opus-mt",
        "loaded": [f"{a}->{b}" for a, b in _models.keys()],
    }


@app.post("/v1/translate")
def translate_plain(req: TranslateRequest):
    t0 = time.perf_counter()
    src = (req.source or "es")[:2].lower()
    tgt = (req.target or "en")[:2].lower()
    text = (req.text or "").strip()
    if not text:
        return {"text": "", "inference_ms": 0}
    out = translate_text(text, src, tgt)
    ms = int(round((time.perf_counter() - t0) * 1000))
    print(f"[mt] {src}->{tgt} {ms}ms {text!r} → {out!r}")
    return {"text": out, "source": src, "target": tgt, "inference_ms": ms}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    t0 = time.perf_counter()
    system = ""
    user = ""
    for m in req.messages:
        if m.role == "system" and not system:
            system = m.content
        if m.role == "user":
            user = m.content
    user = re.sub(r"^/no_think\s*", "", user or "", flags=re.I).strip()
    if not user:
        return JSONResponse({"error": "empty user message"}, status_code=400)

    src, tgt = detect_pair_from_system(system)
    out = translate_text(user, src, tgt)
    ms = int(round((time.perf_counter() - t0) * 1000))
    print(f"[mt] {src}->{tgt} {ms}ms {user!r} → {out!r}")
    return {
        "id": "opus-mt",
        "object": "chat.completion",
        "model": req.model or "opus-mt",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": out},
                "finish_reason": "stop",
            }
        ],
        "usage": {"inference_ms": ms},
    }


if __name__ == "__main__":
    get_pair("es", "en")
    get_pair("en", "es")
    host = os.environ.get("VOXBRIDGE_MT_HOST", "127.0.0.1")
    port = int(os.environ.get("VOXBRIDGE_MT_PORT", "8082"))
    uvicorn.run(app, host=host, port=port, log_level="info")
