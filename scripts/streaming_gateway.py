#!/usr/bin/env python3
"""Opt-in loopback PCM → Soniox real-time translation gateway.

Protocol: one JSON hello line (source, target), then u32 little-endian byte
length + mono PCM16/16 kHz frames. A zero-length frame finishes gracefully.
TCP disconnect cancels the cloud stream. Responses are newline-delimited JSON.
No credentials or microphone data are written to disk.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
import re
import struct
from functools import partial

from websockets.asyncio.client import connect

from load_env import cloud_opt_in, env_flag, load_repo_env

HOST = "127.0.0.1"
PORT = 8085
URL = "wss://stt-rt.soniox.com/transcribe-websocket"
REGION_URLS = {
    "us": URL,
    "eu": "wss://stt-rt.eu.soniox.com/transcribe-websocket",
    "jp": "wss://stt-rt.jp.soniox.com/transcribe-websocket",
    "in": "wss://stt-rt.in.soniox.com/transcribe-websocket",
}
MAX_FRAME = 6400  # 200 ms; capture normally sends 20 ms.
MAX_TEXT = 32_768
# Wait for whitespace following punctuation (or a confirmed endpoint). This
# avoids speaking a dot that might be part of a decimal or unfinished token.
SENTENCE = re.compile(r"[!?](?=\s)|(?<!\d)\.(?=\s)")


class ProviderError(RuntimeError):
    """Safe diagnostics: only bounded machine codes and known config fields."""

    def __init__(self, message):
        code = message.get("error_code")
        kind = message.get("error_type", "")
        if not isinstance(code, int) or not 100 <= code <= 599:
            code = "unknown"
        if not isinstance(kind, str) or not re.fullmatch(r"[a-z_]{1,48}", kind):
            kind = "unknown"
        raw = str(message.get("error_message", "")).lower()
        fields = [field for field in ("model", "translation", "language_hints",
                  "max_endpoint_delay_ms", "endpoint_sensitivity", "audio_format",
                  "sample_rate", "num_channels", "billing", "credit", "quota",
                  "permission", "region", "api_key")
                  if field in raw]
        super().__init__(f"Soniox error {code} ({kind})" +
                         (f"; related fields: {', '.join(fields)}" if fields else ""))


class Tokens:
    """Only final tokens can be spoken; provisional tokens replace captions."""

    def __init__(self, quality=False):
        self.quality = quality
        self.confidence_sum = self.confidence_weight = 0.0
        self.original = ""
        self.translation = ""
        self.pending = ""
        self.partial = ""

    def _flush(self):
        events = []
        if self.pending.strip():
            events.append({"kind": "speech", "text": self.pending.strip()})
        if self.original.strip():
            events.append({"kind": "transcript", "text": self.original.strip()})
        if self.translation.strip():
            events.append({"kind": "translation", "text": self.translation.strip()})
        if self.quality and (self.original.strip() or self.translation.strip()):
            score = self.confidence_sum / self.confidence_weight if self.confidence_weight else None
            events.append({"kind": "quality", "source_text": self.original.strip(),
                           "target_text": self.translation.strip(), "confidence": score})
        self.confidence_sum = self.confidence_weight = 0.0
        self.original = self.translation = self.pending = self.partial = ""
        return events

    def ingest(self, message):
        if message.get("error_code") is not None:
            # Provider error bodies can contain sensitive input; don't log them.
            raise ProviderError(message)
        events, provisional = [], ""
        for token in message.get("tokens", []):
            text = token["text"]
            status = token.get("translation_status", "none")
            if text in ("<end>", "<fin>"):
                if token.get("is_final"):
                    events.extend(self._flush())
                    provisional = ""
                continue
            if token.get("is_final") is not True:
                if status != "translation":
                    provisional += text
                continue
            if status == "translation":
                self.translation += text
                self.pending += text
                while match := SENTENCE.search(self.pending):
                    cut = match.end()
                    sentence, self.pending = self.pending[:cut], self.pending[cut:]
                    if sentence.strip():
                        events.append({"kind": "speech", "text": sentence.strip()})
            elif status in ("original", "none"):
                self.original += text
                confidence = token.get("confidence")
                weight = sum(c.isalnum() for c in text)
                if isinstance(confidence, (int, float)) and not isinstance(confidence, bool) and 0 <= confidence <= 1:
                    self.confidence_sum += confidence * weight
                    self.confidence_weight += weight
            if max(len(self.original), len(self.translation), len(provisional)) > MAX_TEXT:
                raise RuntimeError("Stream text exceeded safe buffer limit")
        if message.get("finished"):
            events.extend(self._flush())
            events.append({"kind": "finished"})
        elif provisional:
            caption = (self.original + provisional).strip()
            if caption and caption != self.partial:
                self.partial = caption
                events.append({"kind": "partial", "text": caption})
        return events


# Domain vocabulary, not expected benchmark sentences. Spoken-language spelling
# is listed first; inbound sessions reverse the same glossary.
# Keep uncommon technical words; leave out everyday words that can bias ASR.
SOFTWARE_TERMS = {
    "es": ["API", "backend", "frontend", "servidor", "repositorio", "deploy",
           "pull request", "GitHub", "base de datos", "commit", "branch",
           "pipeline", "rollback", "endpoint", "Slack", "Teams", "Zoom",
           "compartir pantalla", "jueves de mañana"],
    "en": ["API", "backend", "frontend", "server", "repository", "deploy",
           "pull request", "GitHub", "database", "commit", "branch",
           "pipeline", "rollback", "endpoint", "Slack", "Teams", "Zoom",
           "screen sharing", "Thursday morning"],
}
SOFTWARE_TRANSLATIONS = [("servidor", "server"), ("repositorio", "repository"),
                         ("producción", "production"), ("base de datos", "database"),
                         ("despliegue", "deployment"), ("incidencia", "incident"),
                         ("compartir pantalla", "share the screen"),
                         ("compartí la pantalla", "share the screen"),
                         ("compartí tu pantalla", "share your screen"),
                         ("me pasás el dato", "can you give me that info"),
                         ("jueves de mañana", "Thursday morning"),
                         ("pull request", "pull request"), ("Slack", "Slack")]
CONTEXT_TEXT = {
    "es": ("Llamada de trabajo en vivo, a menudo en Slack o Teams. El español puede "
           "ser latinoamericano o rioplatense. Los imperativos con voseo como "
           "\"compartí\", \"mandá\" o \"pasame\" son órdenes, no pasado. "
           "Se mencionan servidores, repositorios, pull requests, producción, "
           "pantallas compartidas y horarios. \"Jueves de mañana\" significa "
           "Thursday morning. Si se habla de dinero, \"invertir\" significa "
           "invest; si se habla de datos, puede significar invert."),
    "en": ("Live workplace call, often on Slack or Teams. Speakers may mix English "
           "with software terms. Topics include servers, repositories, pull requests, "
           "production, screen sharing and schedules. \"Thursday morning\" means "
           "jueves de mañana, not tomorrow Thursday. Rioplatense voseo imperatives "
           "are commands. \"Invertir\" means invest money unless the sentence is "
           "about reversing or inverting data."),
}


def configuration(source, target, *, profile="baseline", context="general", endpoint_ms=800):
    if (source, target) not in (("es", "en"), ("en", "es")):
        raise ValueError("Only es/en directions are currently supported")
    if profile not in ("baseline", "tuned") or context not in ("general", "software") or not 500 <= endpoint_ms <= 3000:
        raise ValueError("Invalid Soniox streaming profile")
    config = {
        "model": "stt-rt-v6",
        "audio_format": "pcm_s16le",
        "sample_rate": 16000, "num_channels": 1,
        "language_hints": [source],
        "enable_endpoint_detection": True,
        "max_endpoint_delay_ms": 500,
        "translation": {"type": "one_way", "target_language": target},
    }
    if profile == "tuned":
        # Negative sensitivity waits through fillers and short pauses.
        config.update(language_hints_strict=True, max_endpoint_delay_ms=endpoint_ms,
                      endpoint_sensitivity=-0.3)
        config["context"] = {
            "general": [{"key": "topic", "value": "live workplace conversation"},
                        {"key": "Spanish dialect", "value": "Latin American and Rioplatense Spanish"}]
        }
        config["context"]["text"] = CONTEXT_TEXT[source]
        if context == "software":
            config["context"]["general"].append({"key": "domain", "value": "software engineering and IT"})
            config["context"]["terms"] = SOFTWARE_TERMS[source]
            pairs = SOFTWARE_TRANSLATIONS if source == "es" else [(b, a) for a, b in SOFTWARE_TRANSLATIONS]
            config["context"]["translation_terms"] = [{"source": a, "target": b} for a, b in pairs]
    return config


@asynccontextmanager
async def soniox_session(key, source, target, *, profile="baseline", context="general", endpoint_ms=800, region="us"):
    config = configuration(source, target, profile=profile, context=context, endpoint_ms=endpoint_ms)
    async with connect(REGION_URLS[region], additional_headers={"Authorization": f"Bearer {key}"},
                       open_timeout=8, close_timeout=1, max_size=256 * 1024,
                       max_queue=8, compression=None) as socket:
        await socket.send(json.dumps(config))
        yield socket


async def receive_events(socket, emit, *, quality=False):
    tokens = Tokens(quality=quality)
    async for raw in socket:
        for event in tokens.ingest(json.loads(raw)):
            await emit(event)
            if event["kind"] == "finished":
                return
    raise RuntimeError("Soniox closed before finishing")


async def handle_client(reader, writer, key, session_factory=soniox_session, *, quality=False):
    async def emit(event):
        writer.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")
        await asyncio.wait_for(writer.drain(), 2)

    async def upload(socket):
        while True:
            header = await asyncio.wait_for(reader.readexactly(4), 8)
            length, = struct.unpack("<I", header)
            if length > MAX_FRAME or length % 2:
                raise ValueError("Invalid PCM frame length")
            if not length:
                await socket.send("")
                return
            pcm = await asyncio.wait_for(reader.readexactly(length), 2)
            await asyncio.wait_for(socket.send(pcm), 2)

    tasks = []
    try:
        hello = json.loads(await asyncio.wait_for(reader.readline(), 3))
        source, target = hello["source"], hello["target"]
        configuration(source, target)
        async with session_factory(key, source, target) as socket:
            await emit({"kind": "ready"})
            sending = asyncio.create_task(upload(socket))
            receiving = asyncio.create_task(receive_events(socket, emit, quality=quality))
            tasks = [sending, receiving]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
                if receiving not in done:
                    await asyncio.wait_for(receiving, 8)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except (asyncio.IncompleteReadError, ConnectionError):
        pass  # Client left, including mute/stop. Never play buffered output.
    except Exception as exc:
        # Never emit arbitrary provider exception messages / credentials.
        if isinstance(exc, ProviderError):
            detail = str(exc)
        else:
            detail = f"Streaming connection failed ({type(exc).__name__})"
        print(detail, flush=True)
        try:
            await emit({"kind": "error", "text": detail})
        except Exception:
            pass
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except ConnectionError:
            pass


async def serve(key, port, profile="tuned", context="general", endpoint_ms=800, fallback=False, confidence=.70, vad_threshold=.012, speculate_ms=0, hangover_ms=600, region="us", quiet_input=False, fluid_turns=False):
    # At most two simultaneous directions; don't queue additional cloud streams.
    active = 0

    async def client(reader, writer):
        nonlocal active
        if active >= 2:
            writer.close()
            await writer.wait_closed()
            return
        active += 1
        try:
            factory = partial(soniox_session, profile=profile, context=context, endpoint_ms=endpoint_ms, region=region)
            if fallback:
                from streaming_guard import FALLBACK_TIMEOUT_S, handle_guarded_client, pooled_groq_fallback, pooled_groq_translate
                import httpx
                async with httpx.AsyncClient(timeout=FALLBACK_TIMEOUT_S, trust_env=False, follow_redirects=False) as http:
                    await handle_guarded_client(reader, writer, key, factory, partial(pooled_groq_fallback, http),
                                                min_confidence=confidence, vad_threshold=vad_threshold,
                                                speculate_ms=speculate_ms, hangover_ms=hangover_ms, quiet_input=quiet_input,
                                                fluid_turns=fluid_turns, translate_only=partial(pooled_groq_translate, http))
            else:
                await handle_client(reader, writer, key, factory, quality=True)
        finally:
            active -= 1

    server = await asyncio.start_server(client, HOST, port, limit=4096)
    print(f"Soniox streaming gateway listening on {HOST}:{port}; live audio is sent to Soniox while enabled.", flush=True)
    async with server:
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--profile", choices=["baseline", "tuned"], default="tuned")
    parser.add_argument("--context", choices=["general", "software"], default=None)
    parser.add_argument("--endpoint-ms", type=int, default=800)
    parser.add_argument("--region", choices=sorted(REGION_URLS), default="us",
                        help="Region of the Soniox project key; never send the key to another region")
    parser.add_argument("--fallback-groq", action="store_true",
                        help="Opt in to per-turn quality checks and local Groq gateway fallback")
    parser.add_argument("--min-confidence", type=float, default=.70)
    parser.add_argument("--vad-threshold", type=float, default=.012)
    parser.add_argument("--speculate-ms", type=int, default=0,
                        help="Opt-in early Groq recovery after local silence (0 disables extra paid requests)")
    parser.add_argument("--quiet-input", action="store_true",
                        help="Opt-in low-volume detection and bounded per-turn microphone gain")
    parser.add_argument("--fluid-turns", action="store_true",
                        help="Experimental adaptive turn closing, ordered overlap and MT-only recovery")
    parser.add_argument("--hangover-ms", type=int, default=600,
                        help="Local speech-turn silence in milliseconds (300–1200)")
    load_repo_env()
    args = parser.parse_args()
    if not cloud_opt_in(args.allow_cloud):
        parser.error("Explicit --allow-cloud or VOXBRIDGE_ALLOW_CLOUD=1 is required")
    key = os.environ.get("SONIOX_API_KEY", "").strip()
    if not key:
        parser.error("Set SONIOX_API_KEY in the environment")
    context = args.context or os.environ.get("VOXBRIDGE_SONIOX_CONTEXT", "general").strip().lower() or "general"
    fallback = args.fallback_groq or env_flag("VOXBRIDGE_SONIOX_GUARD")
    quiet_input = args.quiet_input or env_flag("VOXBRIDGE_SONIOX_QUIET")
    if context not in {"general", "software"}:
        parser.error("VOXBRIDGE_SONIOX_CONTEXT must be general or software")
    if not 500 <= args.endpoint_ms <= 3000 or not 0 <= args.min_confidence <= 1 or not 0 < args.vad_threshold < 1:
        parser.error("Invalid endpoint delay, confidence or VAD threshold")
    if not 300 <= args.hangover_ms <= 1200 or (args.speculate_ms and
            (not fallback or not 200 <= args.speculate_ms < args.hangover_ms)):
        parser.error("Speculation needs --fallback-groq and 200 <= speculate-ms < hangover_ms")
    fluid_turns = args.fluid_turns or env_flag("VOXBRIDGE_SONIOX_FLUID")
    if fluid_turns and (not fallback or args.speculate_ms):
        parser.error("--fluid-turns requires guarded recovery and cannot be combined with speculation")
    if quiet_input and not fallback:
        parser.error("--quiet-input requires --fallback-groq or VOXBRIDGE_SONIOX_GUARD=1")
    if fallback and not os.environ.get("GROQ_API_KEY", "").strip():
        parser.error("Guarded Soniox recovery requires GROQ_API_KEY")
    try:
        asyncio.run(serve(key, args.port, args.profile, context, args.endpoint_ms,
                          fallback, args.min_confidence, args.vad_threshold,
                          args.speculate_ms, args.hangover_ms, args.region, quiet_input, fluid_turns))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
