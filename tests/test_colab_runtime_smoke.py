import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import colab_runtime_smoke as colab


class Response(io.BytesIO):
    def __init__(self, data, ctype="application/json"):
        super().__init__(data)
        self.headers = {"Content-Type": ctype}
        self.status = 200


class TestSmoke(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.mcp = Mock()
        self.api.runtimes.return_value = []
        self.api.eligible.return_value = list(colab.SPEC.values())
        self.mcp.tool.return_value = {"tier": colab.FREE}
        self.api.wait.side_effect = lambda op: {"name": self.api.create.call_args.args[0]}
        self.api.get.side_effect = lambda name: {"name": name, "runtimeSpec": self.api.create.call_args.args[1]}

    def test_check_is_read_only(self):
        result = colab.run(self.api, self.mcp, "check", False)
        self.assertTrue(result["t4_eligible"])
        self.assertEqual(result["active_runtime_count"], 0)
        self.api.create.assert_not_called()
        self.api.delete.assert_not_called()

    def test_missing_owner_confirmation(self):
        with self.assertRaises(colab.Refused):
            colab.run(self.api, self.mcp, "t4", False)
        self.mcp.tool.assert_not_called()
        self.api.create.assert_not_called()

    def test_paid_rejected(self):
        self.mcp.tool.return_value = {"tier": "SUBSCRIPTION_TIER_PRO"}
        with self.assertRaises(colab.Refused):
            colab.run(self.api, self.mcp, "t4", True)
        self.api.create.assert_not_called()

    def test_unknown_tier_rejected(self):
        self.mcp.tool.return_value = {}
        with self.assertRaises(colab.Refused):
            colab.run(self.api, self.mcp, "cpu", True)
        self.api.create.assert_not_called()

    def test_active_runtime_never_touched(self):
        self.api.runtimes.return_value = [{"name": "runtimes/user-notebook"}]
        with self.assertRaises(colab.Refused):
            colab.run(self.api, self.mcp, "cpu", True)
        self.api.create.assert_not_called()
        self.api.delete.assert_not_called()

    def test_ineligible_t4_never_falls_back_to_paid(self):
        self.api.eligible.return_value = [colab.SPEC["cpu"]]
        with self.assertRaises(colab.Refused):
            colab.run(self.api, self.mcp, "t4", True)
        self.api.create.assert_not_called()

    def test_successful_smoke_and_cleanup(self):
        with patch.object(colab, "validate_result", return_value={"steps": 8}):
            result = colab.run(self.api, self.mcp, "t4", True)
        name, spec = self.api.create.call_args.args
        self.assertRegex(name, r"^runtimes/voxbridge-smoke-[a-f0-9]{32}$")
        self.assertEqual(spec, colab.SPEC["t4"])
        self.assertEqual(result["cleanup"], "delete-confirmed")
        self.api.delete.assert_called_once_with(name)
        args = self.mcp.tool.call_args.args
        self.assertEqual(args[0], "execute_code")
        self.assertEqual(args[1]["session"], name + "/sessions/voxbridge-smoke")
        self.assertIn("torch.cuda.is_available", args[1]["code"])
        self.assertEqual(self.api.create.call_count, 1)

    def test_execution_failure_still_deletes_only_own(self):
        self.mcp.tool.side_effect = [{"tier": colab.FREE}, colab.Refused("execution refused")]
        with self.assertRaises(colab.Refused):
            colab.run(self.api, self.mcp, "cpu", True)
        self.api.delete.assert_called_once_with(self.api.create.call_args.args[0])

    def test_ambiguous_create_no_retry_or_user_delete(self):
        self.api.create.side_effect = TimeoutError
        self.api.get.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            colab.run(self.api, self.mcp, "cpu", True)
        self.api.create.assert_called_once()
        self.api.delete.assert_not_called()

    def test_ambiguous_create_detects_owned_runtime(self):
        self.api.create.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            colab.run(self.api, self.mcp, "cpu", True)
        self.api.delete.assert_called_once_with(self.api.create.call_args.args[0])

    def test_delete_failure_is_not_success(self):
        self.api.delete.side_effect = TimeoutError
        with patch.object(colab, "validate_result", return_value={"steps": 8}):
            with self.assertRaisesRegex(colab.Refused, "deletion not confirmed"):
                colab.run(self.api, self.mcp, "cpu", True)

    def test_remote_report_verification(self):
        p = dict(nonce="n", device="cuda", hardware="Tesla T4", steps=8,
                 initial_loss=2.0, final_loss=.1, checkpoint_roundtrip=True, seconds=.5)
        result = dict(executionId="e", session="s", stdout="VOXBRIDGE_SMOKE:" + json.dumps(p))
        self.assertEqual(colab.validate_result(result, "t4", "n", "e", "s")["hardware"], "T4")
        with self.assertRaises(colab.Refused):
            colab.validate_result(result, "cpu", "n", "e", "s")
        with self.assertRaises(colab.Refused):
            colab.validate_result(result, "t4", "n", "different", "s")
        with self.assertRaises(colab.Refused):
            colab.validate_result(dict(result, outputTruncated=True), "t4", "n", "e", "s")

    def test_response_formats(self):
        msg = {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
        self.assertEqual(colab.response_message(Response(json.dumps(msg).encode()), 1), msg)
        sse = b'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
        sse += b"data: " + json.dumps(msg).encode() + b"\n\n"
        self.assertEqual(colab.response_message(Response(sse, "text/event-stream"), 1), msg)
        with self.assertRaises(colab.Refused):
            colab.response_message(Response(json.dumps(msg).encode()), 2)

    @patch.object(colab, "fetch")
    def test_refresh_refuses_readonly_or_extra_scope(self, fetch):
        creds = dict(client_id="id", client_secret="s", refresh_token="r")
        for scope in [colab.SCOPE + ".readonly", colab.SCOPE + " https://www.googleapis.com/auth/drive"]:
            fetch.return_value = Response(json.dumps({"scope": scope, "access_token": "tok"}).encode())
            with self.assertRaises(colab.Refused):
                colab.refresh(creds)
        fetch.return_value = Response(json.dumps({"scope": colab.SCOPE, "access_token": "tok"}).encode())
        self.assertEqual(colab.refresh(creds), "tok")

    def test_operations_rejected_and_polled(self):
        api = colab.Api("dummy")
        with self.assertRaises(colab.Refused):
            api.wait({"done": True, "error": {"code": 9}})
        with patch.object(api, "call", return_value={"done": True, "response": {"name": "ok"}}) as call:
            with patch.object(colab.time, "sleep"):
                self.assertEqual(api.wait({"name": "operations/abc"}), {"name": "ok"})
            call.assert_called_once_with("GET", "operations/abc", timeout=15)
        with self.assertRaises(colab.Refused):
            api.wait({"name": "https://untrusted.example/"})

    def test_mcp_tool_allowlist(self):
        m = colab.Mcp("dummy")
        with self.assertRaises(colab.Refused):
            m.tool("delete_runtime", {})
        with patch.object(m, "rpc", return_value={"structuredContent": {"tier": colab.FREE}}):
            self.assertEqual(m.tool("get_subscription", {})["tier"], colab.FREE)


if __name__ == "__main__":
    unittest.main()
