import asyncio
from contextlib import asynccontextmanager
import json
import struct
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from streaming_gateway import Tokens, configuration
from streaming_guard import QualityGate, handle_guarded_client, wav_bytes, voiced


def final(text, status, confidence=.95):
    return {"text": text, "translation_status": status, "confidence": confidence, "is_final": True}


def quality(source, target, confidence):
    return {"kind": "quality", "source_text": source, "target_text": target, "confidence": confidence}


class QualityTests(unittest.TestCase):
    def test_tuned_profiles_are_bounded_and_reversible(self):
        baseline = configuration("es", "en")
        self.assertNotIn("context", baseline)
        tuned_general = configuration("es", "en", profile="tuned")
        self.assertIn("rioplatense", tuned_general["context"]["text"])
        self.assertNotIn("terms", tuned_general["context"])
        tuned = configuration("es", "en", profile="tuned", context="software")
        self.assertTrue(tuned["language_hints_strict"])
        self.assertEqual(tuned["max_endpoint_delay_ms"], 800)
        self.assertEqual(tuned["endpoint_sensitivity"], -0.3)
        self.assertIn("servidor", tuned["context"]["terms"])
        self.assertNotIn("pantalla", tuned["context"]["terms"])
        self.assertIn("Jueves de mañana", tuned["context"]["text"])
        self.assertIn("voseo", tuned["context"]["text"])
        self.assertIn({"source": "jueves de mañana", "target": "Thursday morning"},
                      tuned["context"]["translation_terms"])
        self.assertIn({"source": "compartí la pantalla", "target": "share the screen"},
                      tuned["context"]["translation_terms"])
        inbound = configuration("en", "es", profile="tuned", context="software")
        self.assertIn("server", inbound["context"]["terms"])
        self.assertIn({"source": "server", "target": "servidor"}, inbound["context"]["translation_terms"])
        self.assertIn({"source": "Thursday morning", "target": "jueves de mañana"},
                      inbound["context"]["translation_terms"])
        with self.assertRaises(ValueError):
            configuration("es", "en", profile="tuned", endpoint_ms=1)

    def test_confidence_excludes_provisional_translation_and_punctuation(self):
        tokens = Tokens(quality=True)
        result = tokens.ingest({"tokens": [
            {"text": "guess", "confidence": .01, "is_final": False},
            final("hola", "original", .9), final(".", "original", .01),
            final("you", "translation", .01), final("<end>", "none")]})
        event = next(e for e in result if e["kind"] == "quality")
        self.assertAlmostEqual(event["confidence"], .9)
        self.assertEqual(event["source_text"], "hola.")
        self.assertEqual(event["target_text"], "you")
        self.assertEqual(tokens.ingest({"finished": True}), [{"kind": "finished"}])

    def test_pcm_voice_and_wav(self):
        tone = struct.pack("<h", 3000) * 320
        self.assertTrue(voiced(tone, .012))
        self.assertFalse(voiced(bytes(640), .012))
        self.assertTrue(wav_bytes(tone).startswith(b"RIFF"))


class GuardTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = []
        self.calls = []

    async def emit(self, event):
        self.events.append(event)

    async def fallback(self, audio, source, target, hint=""):
        self.calls.append((audio, source, target))
        return "Hola.", "Hello."

    async def test_good_endpoint_no_fallback(self):
        g = QualityGate(self.emit, .7)
        await g.event(quality("Adiós.", "Goodbye.", .98))
        await g.finish(b"audio", "es", "en", self.fallback)
        self.assertEqual(self.calls, [])
        self.assertEqual([e["text"] for e in self.events if e["kind"] == "speech"], ["Goodbye."])

    async def test_missing_and_low_confidence_use_one_fallback(self):
        for event in (None, quality("ruido", "noise", .4)):
            self.events.clear()
            self.calls.clear()
            g = QualityGate(self.emit, .7)
            if event:
                await g.event(event)
            await g.finish(b"audio", "es", "en", self.fallback)
            self.assertEqual(self.calls, [(b"audio", "es", "en")])
            self.assertEqual([e["text"] for e in self.events if e["kind"] == "speech"], ["Hello."])

    async def test_never_replay_after_speech_issued(self):
        g = QualityGate(self.emit, .7)
        await g.event(quality("Primero.", "First.", .95))
        await g.event(quality("quizá", "bad", .2))
        await g.event(quality("segundo", "second", .98))
        await g.finish(b"audio", "es", "en", self.fallback)
        self.assertEqual(self.calls, [])
        self.assertEqual([e["text"] for e in self.events if e["kind"] == "speech"], ["First."])
        self.assertTrue(any(e["kind"] == "warning" for e in self.events))

    async def test_no_confidence_no_speech_before_recovery(self):
        g = QualityGate(self.emit, .7)
        await g.event(quality("hola", "hi", None))
        self.assertFalse(g.committed)
        await g.finish(b"audio", "es", "en", self.fallback)
        self.assertEqual(len(self.calls), 1)

    async def test_voseo_imperative_past_translation_uses_fallback(self):
        g = QualityGate(self.emit, .7)
        await g.event(quality("Compartí la pantalla, por favor.",
                              "I shared the screen. Please.", .95))
        await g.finish(b"audio", "es", "en", self.fallback)
        self.assertEqual(self.calls, [(b"audio", "es", "en")])
        self.assertTrue(any(e.get("text") == "voseo imperative translated as past"
                            for e in self.events if e["kind"] == "fallback"))

    async def test_untranslated_endpoint_uses_fallback(self):
        g = QualityGate(self.emit, .7)
        await g.event(quality("Please share your screen now.",
                              "Please share your screen now.", .96))
        await g.finish(b"audio", "en", "es", self.fallback)
        self.assertEqual(self.calls, [(b"audio", "en", "es")])
        self.assertEqual([e["text"] for e in self.events if e["kind"] == "speech"], ["Hello."])
        self.assertTrue(any(e.get("text") == "untranslated output" for e in self.events
                            if e["kind"] == "fallback"))

    async def test_fallback_error_is_visible_not_retried(self):
        async def fail(*args):
            self.calls.append(args)
            raise RuntimeError("provider secret not in message")
        g = QualityGate(self.emit, .7)
        await g.finish(b"audio", "es", "en", fail)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(any(e["kind"] == "warning" for e in self.events))
        self.assertFalse(any(e["kind"] == "speech" for e in self.events))
        self.assertNotIn("provider secret", json.dumps(self.events))


class EmptySocket:
    def __init__(self):
        self.frames = []
        self.events = asyncio.Queue()

    async def send(self, frame):
        self.frames.append(frame)
        if frame == "":
            await self.events.put(json.dumps({"finished": True, "tokens": []}))

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.events.get()


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_silent_provider_recovers_live_turn_without_eof(self):
        sockets, calls = [], []
        @asynccontextmanager
        async def factory(*_):
            socket = EmptySocket()
            sockets.append(socket)
            yield socket

        async def fallback(pcm, source, target, hint=""):
            calls.append((pcm, source, target))
            return "Hola", "Hello"

        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback)

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            writer.write(b'{"source":"es","target":"en"}\n')
            await writer.drain()
            self.assertEqual(json.loads(await reader.readline())["kind"], "ready")
            # Valid voice, 600 ms silence, no global EOF yet.
            tone = struct.pack("<h", 3000) * 320
            frames = [tone] * 10 + [bytes(640)] * 31
            writer.write(b"".join(struct.pack("<I", len(frame)) + frame for frame in frames))
            await writer.drain()
            events = []
            while not events or events[-1]["kind"] != "speech":
                events.append(json.loads(await asyncio.wait_for(reader.readline(), 2)))
            self.assertEqual(events[-1]["text"], "Hello")
            self.assertEqual(len(calls), 1)
            self.assertEqual(sockets[0].frames[0], tone)
            self.assertEqual(sockets[0].frames[-1], "")
            self.assertTrue(calls[0][0].startswith(tone))
            writer.write(struct.pack("<I", 0))
            await writer.drain()
            self.assertEqual(json.loads(await reader.readline())["kind"], "finished")
            writer.close()
            await writer.wait_closed()

    async def test_silence_never_connects_or_uses_paid_fallback(self):
        calls = []
        @asynccontextmanager
        async def factory(*_):
            calls.append("soniox")
            yield EmptySocket()
        async def fallback(*_):
            calls.append("groq")
            return "unexpected", "unexpected"

        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback)

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            writer.write(b'{"source":"es","target":"en"}\n')
            await writer.drain()
            self.assertEqual(json.loads(await reader.readline())["kind"], "ready")
            writer.write((struct.pack("<I", 640) + bytes(640)) * 50 + struct.pack("<I", 0))
            await writer.drain()
            self.assertEqual(json.loads(await asyncio.wait_for(reader.readline(), 2))["kind"], "finished")
            self.assertEqual(calls, [])
            writer.close()
            await writer.wait_closed()

    async def test_disconnect_cancels_pending_recovery_without_speech(self):
        started, cancelled = asyncio.Event(), asyncio.Event()
        @asynccontextmanager
        async def factory(*_):
            yield EmptySocket()
        async def fallback(*_):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback)

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            writer.write(b'{"source":"es","target":"en"}\n')
            await writer.drain()
            self.assertEqual(json.loads(await reader.readline())["kind"], "ready")
            tone = struct.pack("<h", 3000) * 320
            frames = [tone] * 10 + [bytes(640)] * 31
            writer.write(b"".join(struct.pack("<I", len(frame)) + frame for frame in frames))
            await writer.drain()
            await asyncio.wait_for(started.wait(), 2)
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(cancelled.wait(), 2)

    async def test_two_turns_recover_once_each_in_order(self):
        sockets, calls = [], []
        @asynccontextmanager
        async def factory(*_):
            socket = EmptySocket()
            sockets.append(socket)
            yield socket
        async def fallback(*_):
            calls.append(len(calls) + 1)
            return f"Frase {calls[-1]}", f"Turn {calls[-1]}"

        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback)

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            writer.write(b'{"source":"es","target":"en"}\n')
            await writer.drain()
            self.assertEqual(json.loads(await reader.readline())["kind"], "ready")
            tone = struct.pack("<h", 3000) * 320
            frames = ([tone] * 10 + [bytes(640)] * 31) * 2
            writer.write(b"".join(struct.pack("<I", len(frame)) + frame for frame in frames) + struct.pack("<I", 0))
            await writer.drain()
            speech = []
            while True:
                event = json.loads(await asyncio.wait_for(reader.readline(), 2))
                if event["kind"] == "speech":
                    speech.append(event["text"])
                if event["kind"] == "finished":
                    break
            self.assertEqual(speech, ["Turn 1", "Turn 2"])
            self.assertEqual(len(sockets), 2)
            self.assertEqual(calls, [1, 2])
            writer.close()
            await writer.wait_closed()


class SpeculationTests(GuardTests):
    async def test_early_candidate_reused_before_late_fallback(self):
        g = QualityGate(self.emit, .7)
        await g.speculate(b"snapshot", "es", "en", self.fallback)
        await g.finish(b"snapshot plus silence", "es", "en", self.fallback)
        self.assertEqual(self.calls, [(b"snapshot", "es", "en")])
        self.assertEqual(sum(e["kind"] == "speech" for e in self.events), 1)

    async def test_resumed_voice_invalidates_snapshot(self):
        g = QualityGate(self.emit, .7)
        await g.speculate(b"partial", "es", "en", self.fallback)
        await asyncio.sleep(0)
        await g.discard_candidate()
        await g.speculate(b"new prefix", "es", "en", self.fallback)
        await g.finish(b"full turn", "es", "en", self.fallback)
        self.assertEqual(self.calls[-1][0], b"full turn")
        self.assertEqual(sum(e["kind"] == "speculation" for e in self.events), 1)

    async def test_healthy_endpoint_cancels_backup_no_double_speech(self):
        g = QualityGate(self.emit, .7)
        await g.speculate(b"snapshot", "es", "en", self.fallback)
        await g.event(quality("Adiós", "Goodbye", .99))
        await g.finish(b"complete", "es", "en", self.fallback)
        self.assertIsNone(g.candidate)
        self.assertEqual([e["text"] for e in self.events if e["kind"] == "speech"], ["Goodbye"])

    async def test_partial_prevents_unnecessary_speculation(self):
        g = QualityGate(self.emit, .7)
        await g.event({"kind": "partial", "text": "Hola"})
        await g.speculate(b"snapshot", "es", "en", self.fallback)
        self.assertFalse(g.speculated)
        self.assertIsNone(g.candidate)


class QuietInputTests(unittest.TestCase):
    def test_low_level_voice_detected_and_amplified_no_clipping(self):
        from streaming_guard import QuietInput, rms
        quiet = struct.pack("<h", 30) * 320
        pre = [bytes(640)] * 5 + [quiet] * 5
        old, new = QuietInput(.012), QuietInput(.012, True)
        old.calibrate(pre)
        new.calibrate(pre)
        self.assertFalse(voiced(quiet, old.threshold))
        self.assertTrue(voiced(quiet, new.threshold))
        new.activate(pre)
        self.assertGreater(rms(new.amplify(quiet)), rms(quiet) * 10)
        loud = struct.pack("<h", 30000) * 320
        self.assertLessEqual(max(abs(x[0]) for x in struct.iter_unpack("<h", new.amplify(loud))), 30000)

    def test_steady_low_noise_does_not_trigger(self):
        from streaming_guard import QuietInput
        noise = struct.pack("<h", 25) * 320
        input_level = QuietInput(.012, True)
        input_level.calibrate([noise] * 10)
        self.assertFalse(voiced(noise, input_level.threshold))
        self.assertFalse(voiced(bytes(640), input_level.threshold))

    def test_boosted_quiet_speech_stays_above_continue_threshold(self):
        from streaming_guard import QuietInput, rms
        quiet = struct.pack("<h", 20) * 320
        level = QuietInput(.012, True)
        preroll = [bytes(640)] * 5 + [quiet] * 5
        level.calibrate(preroll)
        level.activate(preroll)
        boosted = level.amplify(quiet)
        self.assertGreater(rms(boosted), rms(quiet) * 10)
        self.assertTrue(voiced(boosted, level.speech_threshold()))
        self.assertFalse(voiced(quiet, .012))

    def test_ordinary_speech_keeps_default_quiet_threshold(self):
        from streaming_guard import QuietInput
        loud = struct.pack("<h", 3000) * 320
        level = QuietInput(.012, True)
        level.calibrate([bytes(640)] * 5 + [loud] * 5)
        self.assertEqual(level.threshold, .012)
        self.assertFalse(voiced(struct.pack("<h", 40) * 320, level.threshold))


class FluidRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_high_confidence_retranslates_all_endpoints_without_audio(self):
        events, calls = [], []

        async def emit(event):
            events.append(event)

        async def mt(*args):
            calls.append(args)
            return "Share the screen. Thanks."

        async def stt(*args):
            self.fail("Reliable source must not be transcribed a second time")

        gate = QualityGate(emit, .7, mt, fluid=True)
        await gate.event(quality("Compartí la pantalla.", "I shared the screen.", .96))
        await gate.event(quality("Gracias.", "Thanks.", .91))
        await gate.finish(b"audio", "es", "en", stt)
        self.assertEqual(calls, [("Compartí la pantalla. Gracias.", "es", "en")])
        self.assertEqual([e["text"] for e in events if e["kind"] == "speech"],
                         ["Share the screen. Thanks."])
        self.assertEqual(next(e["recovery"] for e in events if e["kind"] == "fallback"), "translation")

    async def test_uncertain_source_never_reused_as_hint(self):
        for confidence in (None, .55, .8):
            calls = []

            async def emit(_):
                pass

            async def mt(*_):
                self.fail("Uncertain STT cannot be used for translation-only recovery")

            async def stt(*args):
                calls.append(args)
                return "Texto corregido", "Corrected text"

            gate = QualityGate(emit, .7, mt, fluid=True)
            await gate.event(quality("Compartí.", "I shared.", confidence))
            await gate.finish(b"audio", "es", "en", stt)
            self.assertEqual(calls, [(b"audio", "es", "en", "")])

    async def test_mt_failure_is_observable_and_not_retried(self):
        events, attempts = [], []

        async def emit(event):
            events.append(event)

        async def fail(*args):
            attempts.append(args)
            raise RuntimeError("private")

        gate = QualityGate(emit, .7, fail, fluid=True)
        await gate.event(quality("Compartí.", "", .99))
        await gate.finish(b"audio", "es", "en", fail)
        self.assertEqual(len(attempts), 1)
        self.assertTrue(any(e["kind"] == "warning" for e in events))
        self.assertFalse(any(e["kind"] == "speech" for e in events))


    async def test_explicit_integer_mismatch_retranslates_and_checks_recovery(self):
        events, calls = [], []

        async def emit(event):
            events.append(event)

        async def mt(*args):
            calls.append(args)
            return "We have 50 users."

        async def stt(*_):
            self.fail("A reliable source with wrong digits should only need MT")

        gate = QualityGate(emit, .7, mt, fluid=True)
        await gate.event(quality("Tenemos 50 usuarios.", "We have 15 users.", .96))
        await gate.finish(b"audio", "es", "en", stt)
        self.assertEqual(len(calls), 1)
        self.assertEqual([e["text"] for e in events if e["kind"] == "speech"], ["We have 50 users."])
        self.assertIn("explicit numeral mismatch", [e.get("text") for e in events])

        events.clear()
        async def bad_mt(*_):
            return "We have 15 users."
        gate = QualityGate(emit, .7, bad_mt, fluid=True)
        await gate.event(quality("Tenemos 50 usuarios.", "We have 15 users.", .96))
        await gate.finish(b"audio", "es", "en", stt)
        self.assertEqual([e["text"] for e in events if e["kind"] == "transcript"], ["Tenemos 50 usuarios."])
        self.assertFalse(any(e["kind"] == "speech" for e in events))
        self.assertTrue(any(e["kind"] == "warning" for e in events))

    def test_numeric_heuristic_avoids_ambiguous_formats(self):
        from streaming_guard import explicit_numeral_mismatch as mismatch
        self.assertTrue(mismatch("50 usuarios", "15 users"))
        self.assertFalse(mismatch("50 y 15", "15 and 50"))
        self.assertFalse(mismatch("1,5 litros", "1.5 liters"))
        self.assertFalse(mismatch("50 usuarios", "fifty users"))
        self.assertFalse(mismatch("12:30", "12:35"))


class FluidTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_adaptive_closing_and_ordered_overlap(self):
        sockets, calls = [], []
        started, release, second_closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        second_recovered = asyncio.Event()

        class Socket(EmptySocket):
            async def send(self, frame):
                await super().send(frame)
                if frame == "" and self is sockets[-1] and len(sockets) == 2:
                    second_closed.set()

        @asynccontextmanager
        async def factory(*_):
            socket = Socket()
            sockets.append(socket)
            yield socket

        async def fallback(*_):
            calls.append(len(calls) + 1)
            order = calls[-1]
            if order == 1:
                started.set()
                await release.wait()
            else:
                second_recovered.set()
            return f"Frase {order}", f"Turn {order}"

        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback,
                                        quiet_input=True, fluid_turns=True)

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            try:
                writer.write(b'{"source":"es","target":"en"}\n')
                await writer.drain()
                self.assertEqual(json.loads(await reader.readline())["kind"], "ready")
                tone = struct.pack("<h", 3000) * 320
                frames = [tone] * 10 + [bytes(640)] * 30
                packet = b"".join(struct.pack("<I", len(f)) + f for f in frames)
                writer.write(packet)
                await writer.drain()
                await asyncio.wait_for(started.wait(), 2)
                # At exactly 600 ms of normal silence the first recovery has
                # started, but must not block a second finalized audio turn.
                writer.write(packet)
                await writer.drain()
                await asyncio.wait_for(second_closed.wait(), 2)
                await asyncio.wait_for(second_recovered.wait(), 2)
                self.assertEqual(calls, [1, 2])
                release.set()
                writer.write(struct.pack("<I", 0))
                await writer.drain()
                speech = []
                while True:
                    event = json.loads(await asyncio.wait_for(reader.readline(), 2))
                    if event["kind"] == "speech":
                        speech.append((event["turn_id"], event["text"]))
                    if event["kind"] == "finished":
                        break
                self.assertEqual(speech, [(1, "Turn 1"), (2, "Turn 2")])
                self.assertEqual(len(sockets), 2)
            finally:
                release.set()
                writer.close()
                await writer.wait_closed()

    async def test_provider_disconnect_still_recovers_complete_turn(self):
        calls = []

        @asynccontextmanager
        async def factory(*_):
            raise OSError("private provider detail")
            yield  # async context manager

        async def fallback(pcm, source, target, hint=""):
            calls.append((pcm, hint))
            return "Hola.", "Hello."

        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback,
                                        fluid_turns=True)

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            try:
                writer.write(b'{"source":"es","target":"en"}\n')
                await writer.drain()
                ready = json.loads(await reader.readline())
                self.assertTrue(ready["turn_tracking"])
                tone = struct.pack("<h", 3000) * 320
                frames = [tone] * 20 + [bytes(640)] * 30
                writer.write(b"".join(struct.pack("<I", len(f)) + f for f in frames) + struct.pack("<I", 0))
                await writer.drain()
                events = []
                while True:
                    event = json.loads(await asyncio.wait_for(reader.readline(), 2))
                    events.append(event)
                    if event["kind"] == "finished":
                        break
                self.assertEqual(calls, [(b"".join(frames), "")])
                self.assertEqual([e["text"] for e in events if e["kind"] == "speech"], ["Hello."])
                self.assertTrue(any(e["kind"] == "turn_start" for e in events))
                self.assertTrue(any(e["kind"] == "turn_sealed" for e in events))
                self.assertNotIn("private provider detail", json.dumps(events))
            finally:
                writer.close()
                await writer.wait_closed()

    async def test_200_turns_over_one_connection_are_ordered_and_unique(self):
        # This is a mock-provider protocol endurance test, not a WER corpus.
        calls = []
        @asynccontextmanager
        async def factory(*_):
            yield EmptySocket()
        async def fallback(pcm, source, target, hint=""):
            calls.append(len(pcm))
            return f"Frase {len(calls)}", f"Turn {len(calls)}"
        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback, fluid_turns=True)
        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            try:
                writer.write(b'{"source":"es","target":"en"}\n')
                await writer.drain()
                await reader.readline()
                for i in range(1, 201):
                    tone = struct.pack("<h", 2200 + i) * 320
                    frames = [tone] * 5 + [bytes(640)] * 30
                    writer.write(b"".join(struct.pack("<I", len(f)) + f for f in frames))
                    await writer.drain()
                    while True:
                        event = json.loads(await asyncio.wait_for(reader.readline(), 2))
                        if event["kind"] == "speech":
                            self.assertEqual((event["turn_id"], event["text"]), (i, f"Turn {i}"))
                            break
                        self.assertNotEqual(event["kind"], "error")
                writer.write(struct.pack("<I", 0))
                await writer.drain()
                self.assertEqual(json.loads(await asyncio.wait_for(reader.readline(), 2))["kind"], "finished")
                self.assertEqual(len(calls), 200)
            finally:
                writer.close()
                await writer.wait_closed()

    async def test_long_unbroken_voice_rolls_over_without_disconnect(self):
        from unittest.mock import patch
        calls = []
        @asynccontextmanager
        async def factory(*_):
            yield EmptySocket()
        async def fallback(pcm, *_):
            calls.append(len(pcm))
            return "Hola", "Hello"
        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback, fluid_turns=True)
        with patch("streaming_guard.MAX_TURN_BYTES", 16 * 640):
            server = await asyncio.start_server(handler, "127.0.0.1", 0)
            async with server:
                reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
                try:
                    writer.write(b'{"source":"es","target":"en"}\n')
                    await writer.drain()
                    await reader.readline()
                    tone = struct.pack("<h", 3000) * 320
                    # Shortened sample cap for a deterministic rollover test.
                    for expected in (1, 2):
                        writer.write((struct.pack("<I", 640) + tone) * 15)
                        await writer.drain()
                        while True:
                            event = json.loads(await asyncio.wait_for(reader.readline(), 2))
                            self.assertNotEqual(event["kind"], "error")
                            if event["kind"] == "speech":
                                self.assertEqual(event["turn_id"], expected)
                                break
                    writer.write(struct.pack("<I", 0))
                    await writer.drain()
                    self.assertEqual(json.loads(await asyncio.wait_for(reader.readline(), 2))["kind"], "finished")
                    self.assertEqual(calls, [15 * 640, 15 * 640])
                finally:
                    writer.close()
                    await writer.wait_closed()

    async def test_quiet_turn_keeps_longer_silence(self):
        closed = asyncio.Event()
        packets = []

        class Socket(EmptySocket):
            async def send(self, frame):
                await super().send(frame)
                packets.append(frame)
                if frame == "":
                    closed.set()

        @asynccontextmanager
        async def factory(*_):
            yield Socket()

        async def fallback(*_):
            return "Hola", "Hello"

        async def handler(reader, writer):
            await handle_guarded_client(reader, writer, "test", factory, fallback,
                                        quiet_input=True, fluid_turns=True)

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
            try:
                writer.write(b'{"source":"es","target":"en"}\n')
                await writer.drain()
                await reader.readline()
                tone = struct.pack("<h", 40) * 320
                frames = [bytes(640)] * 10 + [tone] * 10 + [bytes(640)] * 30
                writer.write(b"".join(struct.pack("<I", len(f)) + f for f in frames))
                await writer.drain()
                # Wait until the provider has received all the trailing silence.
                async def received_silence():
                    while len(packets) < 35:
                        await asyncio.sleep(.001)
                await asyncio.wait_for(received_silence(), 2)
                self.assertFalse(closed.is_set())
                writer.write((struct.pack("<I", 640) + bytes(640)) * 40)
                await writer.drain()
                await asyncio.wait_for(closed.wait(), 2)
                writer.write(struct.pack("<I", 0))
                await writer.drain()
                while json.loads(await asyncio.wait_for(reader.readline(), 2))["kind"] != "finished":
                    pass
            finally:
                writer.close()
                await writer.wait_closed()
