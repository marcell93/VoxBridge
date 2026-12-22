import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from streaming_gateway import Tokens, configuration, handle_client


def token(text, final=True, status="translation"):
    return {"text": text, "is_final": final, "translation_status": status}


class TokenTests(unittest.TestCase):
    def test_provisional_revision_never_spoken_and_final_once(self):
        t = Tokens()
        self.assertEqual(t.ingest({"tokens": [token(" wrong", False)]}), [])
        self.assertEqual(t.ingest({"tokens": [token(" correct", False)]}), [])
        self.assertEqual(t.ingest({"tokens": [token("Correct.")]}), [])
        events = t.ingest({"tokens": [token(" Next"), token(" guess", False)]})
        self.assertEqual(events, [{"kind": "speech", "text": "Correct."}])
        events = t.ingest({"tokens": [token(" item."), token("<end>", True, "none")]})
        self.assertEqual(events, [{"kind": "speech", "text": "Next item."},
                                  {"kind": "translation", "text": "Correct. Next item."}])
        self.assertEqual(t.ingest({"finished": True}), [{"kind": "finished"}])

    def test_decimal_no_split_and_transcript_separate(self):
        t = Tokens()
        events = t.ingest({"tokens": [token("Hay 1.5", True, "original"),
                                     token("There are 1."), token("5 users.")]})
        self.assertEqual(events, [])
        events = t.ingest({"tokens": [token("<end>", True, "none")]})
        self.assertEqual([e["text"] for e in events], ["There are 1.5 users.", "Hay 1.5", "There are 1.5 users."])

    def test_source_caption_replaces_partial(self):
        t = Tokens()
        self.assertEqual(t.ingest({"tokens": [token("No", False, "original")]}),
                         [{"kind": "partial", "text": "No"}])
        self.assertEqual(t.ingest({"tokens": [token("Nos", False, "original")]}),
                         [{"kind": "partial", "text": "Nos"}])

    def test_direction_and_provider_error(self):
        self.assertEqual(configuration("en", "es")["translation"]["target_language"], "es")
        with self.assertRaises(ValueError):
            configuration("fr", "en")
        with self.assertRaises(RuntimeError):
            Tokens().ingest({"error_code": 401, "error_message": "sensitive"})


class FakeSocket:
    def __init__(self):
        self.sent = []
        self.events = asyncio.Queue()

    async def send(self, value):
        self.sent.append(value)
        if value == b"\x01\x00":
            await self.events.put(json.dumps({"tokens": [token("Hola.", True, "original"),
                                                         token("Hello."), token("<end>", True, "none")]}))
        elif value == "":
            await self.events.put(json.dumps({"finished": True}))

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.events.get()


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_speech_before_eof_and_text_frame_finish(self):
        socket = FakeSocket()
        exited = asyncio.Event()

        @asynccontextmanager
        async def session(key, source, target):
            self.assertEqual((key, source, target), ("fake", "es", "en"))
            try:
                yield socket
            finally:
                exited.set()

        async def handler(reader, writer):
            await handle_client(reader, writer, "fake", session)

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            writer.write(b'{"source":"es","target":"en"}\n')
            await writer.drain()
            self.assertEqual(json.loads(await reader.readline())["kind"], "ready")
            writer.write(struct.pack("<I", 2) + b"\x01\x00")
            await writer.drain()
            got = json.loads(await asyncio.wait_for(reader.readline(), 1))
            self.assertEqual(got, {"kind": "speech", "text": "Hello."})
            self.assertEqual(socket.sent, [b"\x01\x00"])
            writer.write(struct.pack("<I", 0))
            await writer.drain()
            self.assertEqual(json.loads(await reader.readline())["kind"], "transcript")
            self.assertEqual(json.loads(await reader.readline())["kind"], "translation")
            self.assertEqual(json.loads(await reader.readline())["kind"], "finished")
            await asyncio.wait_for(exited.wait(), 1)
            self.assertEqual(socket.sent[-1], "")
            writer.close()
            await writer.wait_closed()

    async def test_disconnect_cancels_cloud_session(self):
        exited = asyncio.Event()

        @asynccontextmanager
        async def session(*args):
            try:
                yield FakeSocket()
            finally:
                exited.set()

        server = await asyncio.start_server(lambda r, w: handle_client(r, w, "fake", session), "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            writer.write(b'{"source":"es","target":"en"}\n')
            await writer.drain()
            self.assertEqual(json.loads(await reader.readline())["kind"], "ready")
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(exited.wait(), 1)
