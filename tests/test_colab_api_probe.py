import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from unittest.mock import patch
import colab_api_probe as api


class ColabProbeTest(unittest.TestCase):
    def test_missing_eligibility_is_false(self):
        key = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
        self.assertEqual(api.eligible_specs({"runtimeSpecs": [
            {"key": key}, {"eligible": False, "key": key}, {"eligible": True, "key": key}
        ]}), [key])

    def test_invalid_response_is_rejected(self):
        with self.assertRaises(ValueError):
            api.eligible_specs({})
        with self.assertRaises(ValueError):
            api.eligible_specs({"runtimeSpecs": [{"eligible": True, "key": {}}]})

    @patch.object(api, "request_json")
    def test_readonly_probe(self, request):
        request.side_effect = [{"scope": api.SCOPE, "access_token": "dummy"},
                               {"runtimeSpecs": []}]
        creds = dict(client_id="id", client_secret="secret", refresh_token="refresh")
        self.assertEqual(api.probe(creds), [])
        self.assertEqual(request.call_args_list[1].args, (api.SPECS_URL,))
        self.assertEqual(request.call_args_list[1].kwargs["headers"],
                         {"Authorization": "Bearer dummy"})
        self.assertIn(b"grant_type=refresh_token", request.call_args_list[0].kwargs["data"])

    @patch.object(api, "request_json")
    def test_broad_scope_rejected(self, request):
        request.return_value = {"scope": api.SCOPE.replace(".readonly", ""), "access_token": "dummy"}
        with self.assertRaises(ValueError):
            api.access_token(dict(client_id="id", client_secret="s", refresh_token="r"))

    @patch.object(api, "request_json")
    def test_invalid_credentials_never_sent(self, request):
        with self.assertRaises(ValueError):
            api.access_token({"client_id": "id"})
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
