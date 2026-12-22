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


if __name__ == "__main__":
    unittest.main()