"""Offline verification of the paid multi-turn benchmark's measurement contract."""
import asyncio
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import wave
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ci_conversation_replay import prepare_sessions, replay_session, score
from ci_streaming_providers import select
from test_streaming_providers import corpus


def clips(n=10):
    return [({"source": "es", "target": "en", "id": str(i), "text": "hola mundo"},
             struct.pack("<h", 3000) * 320) for i in range(n)]


class ConversationReplayTests(unittest.IsolatedAsyncioTestCase):
    def test_real_selection_is_balanced_deterministic_and_checksum_verified(self):
        rows = corpus()
        chosen = {r["id"] for r in select(rows, fluid_pair=True)}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "audio").mkdir()
            for i, row in enumerate(rows):
                row["target"] = "en" if row["source"] == "es" else "es"
                row["text"] = "public reference"
                row["duration_ms"] = 20
                if row["id"] in chosen:
                    raw = io.BytesIO()
                    with wave.open(raw, "wb") as wav:
                        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        wav.writeframes(struct.pack("<h", i + 1) * 320)
                    data = raw.getvalue()
                    row["sha256"] = hashlib.sha256(data).hexdigest()
                    (folder / "audio" / (row["id"] + ".wav")).write_bytes(data)
            (folder / "manifest.json").write_text(json.dumps(rows))
            sessions = prepare_sessions(folder)
            self.assertEqual(sessions, prepare_sessions(folder))
            for source, group in sessions.items():
                self.assertEqual(len(group), 10)
                self.assertTrue(all(r["source"] == source for r, _ in group))
                self.assertEqual(sum(r["origin"] == "FLEURS" for r, _ in group), 5)
                self.assertEqual(sum(r["condition"] == "quiet" for r, _ in group), 1)
                self.assertEqual(sum(r["condition"] == "noise-15db" for r, _ in group), 1)
            bad_id = sessions["es"][0][0]["id"]
            with (folder / "audio" / (bad_id + ".wav")).open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare_sessions(folder)

    async def test_ten_turns_one_handshake_ordered_pcm_and_timing(self):
        connections = []
        utterances = []
        async def handler(reader, writer):
            connections.append(json.loads(await reader.readline()))
            async def emit(kind, **kw):
                writer.write(json.dumps({"kind": kind, **kw}).encode() + b"\n")
                await writer.drain()
            try:
                await emit("ready", turn_tracking=True)
                i = 0
                while (size := struct.unpack("<I", await reader.readexactly(4))[0]):
                    frame = await reader.readexactly(size)
                    if any(frame):
                        i += 1
                        utterances.append(frame)
                        await emit("turn_start", turn_id=i)
                        await emit("turn_sealed", turn_id=i)
                        await emit("transcript", text="hola mundo", turn_id=i)
                        await emit("translation", text="hello world", turn_id=i)
                        await emit("speech", text="hello world", turn_id=i)
                await emit("finished")
            finally:
                writer.close()
                await writer.wait_closed()

        async def synth(text, target):
            self.assertEqual((text, target), ("hello world", "en"))
            return {"first_ms": 2, "total_ms": 3, "audio_ms": 200}

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            result = await replay_session(server.sockets[0].getsockname(), clips(), synth,
                                          pace=False, gap_ms=20)
        self.assertEqual(connections, [{"source": "es", "target": "en"}])
        self.assertEqual(len(utterances), 10)
        self.assertEqual(len(result["sent"]), 10)
        self.assertTrue(result["score"]["finished"])
        self.assertIsNone(result["score"]["error"])
        self.assertEqual(result["score"]["session_wer_pct"], 0)
        self.assertEqual(result["score"]["tts_completed"], 10)
        self.assertTrue(result["score"]["spoken_matches_translation"])
        self.assertEqual(result["score"]["seal_to_first_pcm_samples"], 10)
        self.assertEqual([a["turn_id"] for a in result["audio"]], list(range(1, 11)))

    async def test_abort_preserves_partial_metrics_without_leaking_provider_detail(self):
        async def handler(reader, writer):
            try:
                await reader.readline()
                for event in [{"kind": "ready", "turn_tracking": True},
                              {"kind": "transcript", "text": "hola mundo"},
                              {"kind": "error", "text": "secret provider response"}]:
                    writer.write(json.dumps(event).encode() + b"\n")
                await writer.drain()
                await reader.read()
            finally:
                writer.close()
                await writer.wait_closed()

        async def synth(*unused):
            self.fail("No speech should be synthesized")

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            result = await replay_session(server.sockets[0].getsockname(), clips(2), synth,
                                          pace=False, gap_ms=20)
        self.assertFalse(result["score"]["finished"])
        self.assertEqual(result["score"]["session_wer_pct"], 50)
        self.assertEqual(result["score"]["error"], "RuntimeError")
        self.assertNotIn("secret", json.dumps(result))
        self.assertIsNone(result["score"]["seal_to_first_pcm"])

    def test_scoring_does_not_invent_one_to_one_turns_or_latency_for_early_audio(self):
        events = [{"kind": "turn_sealed", "turn_id": 1, "at_ms": 100},
                  {"kind": "turn_sealed", "turn_id": 2, "at_ms": 200},
                  {"kind": "transcript", "text": "hola mundo hola mundo"},
                  {"kind": "translation", "text": "hello world hello world"}]
        audio = [{"turn_id": 1, "text": "hello world", "event_ms": 10, "first_pcm_ms": 20},
                 {"turn_id": 2, "text": "hello world", "event_ms": 205, "first_pcm_ms": 215}]
        stats = score(clips(2), events, audio, True, None)
        self.assertEqual(stats["session_wer_pct"], 0)
        self.assertEqual(stats["seal_to_first_pcm_samples"], 1)
        self.assertEqual(stats["first_pcm_before_seal"], 1)
        self.assertEqual(stats["seal_to_first_pcm"]["p50_ms"], 15)


if __name__ == "__main__":
    unittest.main()
