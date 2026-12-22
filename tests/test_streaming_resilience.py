"""Fault-injection tests over the real guarded loopback protocol, no API calls."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from streaming_gateway import ProviderError, MAX_FRAME  # noqa: E402
from streaming_guard import handle_guarded_client  # noqa: E402


TONE = struct.pack("<h", 3000) * 320
SILENCE = bytes(640)
TURN = b"".join(struct.pack("<I", len(frame)) + frame
                for frame in [TONE] * 8 + [SILENCE] * 30)
EOF = struct.pack("<I", 0)


class FakeSocket:
    def __init__(self, *, first=None, disconnect=False):
        self.events = asyncio.Queue()
        self.disconnect = disconnect
        self.audio = bytearray()
        if first is not None:
            self.events.put_nowait(json.dumps(first))
        if disconnect:
            self.events.put_nowait(OSError("private upstream detail"))

    async def send(self, frame):
        if frame == "":
            if not self.disconnect:
                self.events.put_nowait(json.dumps({"finished": True, "tokens": []}))
        else:
            self.audio.extend(frame)

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.events.get()
        if isinstance(event, Exception):
            raise event
        return event


def endpoint(source, target):
    return {"tokens": [
        {"text": source, "translation_status": "original", "confidence": .98, "is_final": True},
        {"text": target, "translation_status": "translation", "confidence": .98, "is_final": True},
        {"text": "<end>", "translation_status": "none", "confidence": 1, "is_final": True},
    ]}


@asynccontextmanager
async def gateway(factory, fallback, *, fluid=True):
    active = set()
    async def handler(reader, writer):
        task = asyncio.current_task()
        active.add(task)
        try:
            await handle_guarded_client(reader, writer, "fake-key", factory, fallback, fluid_turns=fluid)
        finally:
            active.discard(task)
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    async with server:
        try:
            yield server.sockets[0].getsockname()
        finally:
            for task in tuple(active):
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)


@asynccontextmanager
async def connection(addr, source="es", target="en"):
    reader, writer = await asyncio.open_connection(*addr)
    try:
        writer.write(json.dumps({"source": source, "target": target}).encode() + b"\n")
        await writer.drain()
        assert json.loads(await asyncio.wait_for(reader.readline(), 2))["kind"] == "ready"
        yield reader, writer
    finally:
        writer.close()
        await writer.wait_closed()


async def until(reader, *final):
    rows = []
    while True:
        raw = await asyncio.wait_for(reader.readline(), 3)
        if not raw:
            return rows
        event = json.loads(raw)
        rows.append(event)
        if event["kind"] in final:
            return rows


class ResilienceTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_provider_failure_never_spends_on_fallback(self):
        for code in (401, 403, 429):
            calls = []
            @asynccontextmanager
            async def factory(*_):
                raise ProviderError({"error_code": code, "error_type": "auth_error",
                                     "error_message": "private api_key value"})
                yield
            async def fallback(*_):
                calls.append("fallback")
                return "Bad", "Bad"
            async with gateway(factory, fallback) as addr, connection(addr) as (reader, writer):
                writer.write(TURN + EOF)
                await writer.drain()
                rows = await until(reader, "error", "finished")
                self.assertTrue(any(e["kind"] == "error" for e in rows))
                self.assertFalse(any(e["kind"] == "speech" for e in rows))
                self.assertNotIn("private", json.dumps(rows))
                self.assertEqual(calls, [])

    async def test_transport_failure_budget_two_then_stop(self):
        calls = []
        @asynccontextmanager
        async def factory(*_):
            raise OSError("private upstream detail")
            yield
        async def fallback(*_):
            calls.append("recovery")
            return "Hola", "Hello"
        async with gateway(factory, fallback) as addr, connection(addr) as (reader, writer):
            for expected in (1, 2):
                writer.write(TURN)
                await writer.drain()
                rows = await until(reader, "speech", "error")
                self.assertEqual(rows[-1]["kind"], "speech")
                self.assertEqual(rows[-1]["turn_id"], expected)
            writer.write(TURN + EOF)
            await writer.drain()
            rows = await until(reader, "finished", "error")
            self.assertEqual(rows[-1]["kind"], "error")
            self.assertEqual(calls, ["recovery", "recovery"])

    async def test_disconnect_after_first_committed_endpoint_never_replays_it(self):
        calls = []
        @asynccontextmanager
        async def factory(*_):
            yield FakeSocket(first=endpoint("Hola", "Hello"), disconnect=True)
        async def fallback(*_):
            calls.append("would duplicate")
            return "Hola", "Hello"
        async with gateway(factory, fallback) as addr, connection(addr) as (reader, writer):
            writer.write(TURN + EOF)
            await writer.drain()
            rows = await until(reader, "finished", "error")
        self.assertEqual(rows[-1]["kind"], "finished")
        self.assertEqual([e["text"] for e in rows if e["kind"] == "speech"], ["Hello"])
        self.assertTrue(any(e["kind"] == "warning" for e in rows))
        self.assertEqual(calls, [])

    async def test_two_pending_recoveries_cancel_when_client_disconnects(self):
        entered, cancelled = set(), set()
        both_entered, both_cancelled = asyncio.Event(), asyncio.Event()
        @asynccontextmanager
        async def factory(*_):
            yield FakeSocket()
        async def fallback(*_):
            i = len(entered)
            entered.add(i)
            if len(entered) == 2:
                both_entered.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.add(i)
                if len(cancelled) == 2:
                    both_cancelled.set()
        async with gateway(factory, fallback) as addr:
            async with connection(addr) as (reader, writer):
                writer.write(TURN * 2)
                await writer.drain()
                await asyncio.wait_for(both_entered.wait(), 3)
            await asyncio.wait_for(both_cancelled.wait(), 3)
        self.assertEqual(entered, cancelled)

    async def test_third_backlogged_turn_stops_instead_of_growing_unbounded(self):
        started = set()
        both_started = asyncio.Event()
        @asynccontextmanager
        async def factory(*_):
            yield FakeSocket()
        async def fallback(*_):
            started.add(len(started))
            if len(started) == 2:
                both_started.set()
            await asyncio.Future()
        async with gateway(factory, fallback) as addr, connection(addr) as (reader, writer):
            writer.write(TURN * 2)
            await writer.drain()
            await asyncio.wait_for(both_started.wait(), 3)
            writer.write(TURN)
            await writer.drain()
            rows = await until(reader, "error")
            self.assertEqual(len(started), 2)
            self.assertTrue(any(e["kind"] == "warning" for e in rows))
            self.assertFalse(any(e["kind"] == "speech" for e in rows))

    async def test_invalid_pcm_never_calls_provider(self):
        calls = []
        @asynccontextmanager
        async def factory(*_):
            calls.append("provider")
            yield FakeSocket()
        async def fallback(*_):
            calls.append("fallback")
            return "Bad", "Bad"
        for size in (1, MAX_FRAME + 2, 0xFFFFFFFF):
            async with gateway(factory, fallback) as addr, connection(addr) as (reader, writer):
                writer.write(struct.pack("<I", size))
                await writer.drain()
                rows = await until(reader, "error")
                self.assertEqual(rows[-1]["kind"], "error")
        self.assertEqual(calls, [])

    async def test_simultaneous_directions_preserve_language_and_separate_turn_ids(self):
        calls = []
        @asynccontextmanager
        async def factory(_, source, target):
            calls.append((source, target))
            text = ("Hola", "Hello") if source == "es" else ("Hello", "Hola")
            yield FakeSocket(first=endpoint(*text))
        async def fallback(*_):
            self.fail("Healthy endpoints should not recover")
        async def replay(addr, source, target):
            async with connection(addr, source, target) as (reader, writer):
                for _ in range(5):
                    writer.write(TURN)
                    await writer.drain()
                    rows = await until(reader, "speech", "error")
                    self.assertEqual(rows[-1]["kind"], "speech")
                    self.assertEqual(rows[-1]["turn_id"], _ + 1)
                    self.assertEqual(rows[-1]["text"], "Hello" if target == "en" else "Hola")
                    if not any(e["kind"] == "turn_sealed" for e in rows):
                        await until(reader, "turn_sealed", "error")
                writer.write(EOF)
                await writer.drain()
                await until(reader, "finished", "error")
        async with gateway(factory, fallback) as addr:
            await asyncio.gather(replay(addr, "es", "en"), replay(addr, "en", "es"))
        self.assertEqual(calls.count(("es", "en")), 5)
        self.assertEqual(calls.count(("en", "es")), 5)
