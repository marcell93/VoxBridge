import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from assemblyai_streaming_gateway import (  # noqa: E402
    AssemblyBridge,
    _speech_chunks,
    connection_url,
    translation_prompt,
)


class PromptTests(unittest.TestCase):
    def test_prompt_includes_voseo_context_for_es_en(self):
        prompt = translation_prompt("es", "en", context="software")
        self.assertIn("{{turn}}", prompt)
        self.assertIn("{{history_3}}", prompt)
        self.assertIn("voseo", prompt.lower())
        self.assertIn("English", prompt)

    def test_url_encodes_llm_gateway(self):
        url = connection_url(
            "en", "es",
            speech_model="assemblyai-stt-3-7-realtime-agent",
            llm_model="gemini-2.5-flash-lite",
            context="general",
            use_llm_gateway=True,
        )
        self.assertIn("llm_gateway=", url)
        self.assertIn("sample_rate=16000", url)


class BridgeTests(unittest.TestCase):
    def test_turn_and_translation_events(self):
        bridge = AssemblyBridge()
        events = bridge.ingest({
            "type": "Turn",
            "end_of_turn": False,
            "transcript": "Hola,",
        })
        self.assertEqual(events, [{"kind": "partial", "text": "Hola,"}])
        events = bridge.ingest({
            "type": "Turn",
            "end_of_turn": True,
            "turn_order": 0,
            "transcript": "Hola, ¿cómo estás?",
        })
        self.assertEqual(events[0]["kind"], "transcript")
        events = bridge.ingest({
            "type": "LLMGatewayResponse",
            "turn_order": 0,
            "data": {"choices": [{"message": {"content": "Hi, how are you?"}}]},
        })
        kinds = [e["kind"] for e in events]
        self.assertIn("speech", kinds)
        self.assertIn("translation", kinds)

    def test_speech_chunks_respect_decimals(self):
        self.assertEqual(_speech_chunks("There are 1.5 users."), ["There are 1.5 users."])



class LiveTranslationTests(unittest.IsolatedAsyncioTestCase):
    async def test_slow_translation_does_not_block_next_transcript_or_duplicate(self):
        import asyncio
        import json
        import httpx
        from assemblyai_streaming_gateway import receive_events

        started, next_transcript, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        events, calls = [], []

        async def http(request):
            calls.append(json.loads(request.content)["messages"][-1]["content"])
            if len(calls) == 1:
                started.set()
                await release.wait()
            return httpx.Response(200, json={"choices": [{"message": {"content": "Translated " + calls[-1]}, "finish_reason": "stop"}]})

        async def socket():
            for i, text in enumerate(("one", "two")):
                message = json.dumps({"type": "Turn", "turn_order": i, "transcript": text, "end_of_turn": True})
                yield message
                if i == 0:
                    await started.wait()
                yield message  # provider may repeat a formatted final
            await next_transcript.wait()
            yield json.dumps({"type": "Termination"})

        async def emit(event):
            events.append(event)
            if event.get("kind") == "transcript" and event.get("text") == "two":
                next_transcript.set()

        async with httpx.AsyncClient(transport=httpx.MockTransport(http)) as client:
            task = asyncio.create_task(receive_events(socket(), emit, mt_mode="groq", groq_client=client))
            try:
                await asyncio.wait_for(next_transcript.wait(), 2)
                self.assertEqual(calls, ["one"])
                release.set()
                await asyncio.wait_for(task, 2)
            finally:
                release.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(calls, ["one", "two"])
        self.assertEqual([e["text"] for e in events if e["kind"] == "speech"],
                         ["Translated one", "Translated two"])
        self.assertEqual(events[-1]["kind"], "finished")

    async def test_rate_limit_cooldown_skips_next_turn_no_retry(self):
        import json
        import httpx
        from assemblyai_streaming_gateway import receive_events, RateLimitCooldown

        calls, events = [], []
        cooldown = RateLimitCooldown()

        async def http(request):
            calls.append(request)
            return httpx.Response(429, headers={"Retry-After": "60"})

        async def socket():
            for i in range(2):
                yield json.dumps({"type": "Turn", "turn_order": i, "transcript": "hello", "end_of_turn": True})
            yield json.dumps({"type": "Termination"})

        async def emit(event):
            events.append(event)

        async with httpx.AsyncClient(transport=httpx.MockTransport(http)) as client:
            await receive_events(socket(), emit, mt_mode="groq", groq_client=client, cooldown=cooldown)
            await receive_events(socket(), emit, mt_mode="groq", groq_client=client, cooldown=cooldown)
        self.assertTrue(cooldown.active())
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(e["kind"] == "transcript" for e in events), 4)
        self.assertFalse(any(e["kind"] == "speech" for e in events))

    def test_bridge_keeps_bounded_recent_turns(self):
        bridge = AssemblyBridge()
        for i in range(100):
            bridge.ingest({"type": "Turn", "turn_order": i, "transcript": "hello", "end_of_turn": True})
            bridge._translation_events(i, "hola")
        self.assertLessEqual(len(bridge.turn_transcripts), 64)
        self.assertLessEqual(len(bridge.turn_translations), 64)
        self.assertEqual(bridge._translation_events(99, "duplicate"), [])
        self.assertEqual(bridge._translation_events(0, "expired"), [])


if __name__ == "__main__":
    unittest.main()
