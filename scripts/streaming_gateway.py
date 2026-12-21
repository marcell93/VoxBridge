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

from websockets.asyncio.client import connect

HOST = "127.0.0.1"
PORT = 8085
URL = "wss://stt-rt.soniox.com/transcribe-websocket"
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
                  "max_endpoint_delay_ms", "audio_format", "sample_rate", "num_channels",
                  "billing", "credit", "quota", "permission", "region", "api_key")
                  if field in raw]
        super().__init__(f"Soniox error {code} ({kind})" +
                         (f"; related fields: {', '.join(fields)}" if fields else ""))


class Tokens:
    """Only final tokens can be spoken; provisional tokens replace captions."""

    def __init__(self):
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


def configuration(source, target):
    if (source, target) not in (("es", "en"), ("en", "es")):
        raise ValueError("Only es/en directions are currently supported")
    return {
        "model": "stt-rt-v6",
        "audio_format": "pcm_s16le",
        "sample_rate": 16000, "num_channels": 1,
        "language_hints": [source],
        "enable_endpoint_detection": True,
        "max_endpoint_delay_ms": 500,
        "translation": {"type": "one_way", "target_language": target},
    }


@asynccontextmanager
async def soniox_session(key, source, target):
    config = configuration(source, target)
    async with connect(URL, additional_headers={"Authorization": f"Bearer {key}"},
                       open_timeout=8, close_timeout=1, max_size=256 * 1024,
                       max_queue=8, compression=None) as socket:
        await socket.send(json.dumps(config))
        yield socket


async def receive_events(socket, emit):
    tokens = Tokens()
    async for raw in socket:
        for event in tokens.ingest(json.loads(raw)):
            await emit(event)
            if event["kind"] == "finished":
                return
    raise RuntimeError("Soniox closed before finishing")


async def handle_client(reader, writer, key, session_factory=soniox_session):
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
            receiving = asyncio.create_task(receive_events(socket, emit))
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


async def serve(key, port):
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
            await handle_client(reader, writer, key)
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
    args = parser.parse_args()
    if not args.allow_cloud:
        parser.error("Explicit --allow-cloud is required")
    key = os.environ.get("SONIOX_API_KEY", "").strip()
    if not key:
        parser.error("Set SONIOX_API_KEY in the environment")
    try:
        asyncio.run(serve(key, args.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
