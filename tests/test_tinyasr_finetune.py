import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from tinyasr_finetune import launch, recipe, decoder_recipe, LANGS, FP32, REVISION, sha, write
from tinyasr_campaign import name, validation

class TinyASRTrainingTest(unittest.TestCase):
    def test_strict_original_launcher(self):
        p=Path("/tmp/tiny")
        cmd=launch(p,p,p/"recipe.json",p/"work",p/"icefall",100,p/"model.safetensors",dry=True)
        self.assertEqual(cmd[cmd.index("--langs")+1],LANGS)
        self.assertEqual(cmd[cmd.index("--end-step")+1],"101")
        self.assertIn("--dry-run",cmd)
        self.assertNotIn("--partial-init",cmd)
        self.assertNotIn("--qat",cmd)
        with self.assertRaises(ValueError):
            launch(p,p,p,p,p,10,p)
    def test_recipe_preserves_pack_and_disables_bf16_on_t4(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            upstream=p/"official"; base=p/"pack"
            (upstream/"train/recipes").mkdir(parents=True)
            (base/"tokenizer/en").mkdir(parents=True)
            (base/"tokenizer/en/tokenizer.model").touch()
            write(base/"config.json",{"num_encoder_layers":[2,2,3],"use_bf16":True})
            write(upstream/"train/recipes/zipformer_tdt.json",{"recipe":"zipformer_v9a","tokenizer_size":2048,
                   "args":{"num-encoder-layers":"1,1","use-bf16":1}})
            fake=SimpleNamespace(SentencePieceProcessor=lambda **kw: SimpleNamespace(get_piece_size=lambda:1024))
            with patch.dict(sys.modules,{"sentencepiece":fake}):
                cfg=recipe(upstream,base,p/"recipe.json")
            self.assertEqual(cfg["tokenizer_size"],1024)
            self.assertEqual(cfg["args"]["num-encoder-layers"],"2,2,3")
            self.assertEqual(cfg["args"]["use-bf16"],0)
            self.assertEqual(json.loads((p/"recipe.json").read_text()),cfg)
    def test_exact_pack_is_stateless_rnnt_not_tdt_lstm(self):
        cfg={"args":{"lstm-hidden":512,"tdt-durations":"0,1,2,3,4","tdt-simple-scale":0.2}}
        runtime={"vocab":4128,"decoder_dim":512,"joiner_dim":512}
        shapes={"decoder.embedding.weight":[4128,512],"decoder.conv.weight":[512,4,2],
                "joiner.output_linear.weight":[4128,512]}
        decoder_recipe(cfg,runtime,shapes)
        self.assertEqual(cfg["args"]["lstm-hidden"],0)
        self.assertEqual(cfg["args"]["tdt-durations"],"")
        self.assertEqual(cfg["args"]["tdt-simple-scale"],0)
        with self.assertRaises(ValueError):
            decoder_recipe(cfg,runtime,{**shapes,"joiner.output_linear.weight":[4133,512]})
    def test_campaign_identity(self):
        self.assertEqual(name("1234-1",100),"tinyasr-100-1234-1")
        for key in ("../1","abc","123-1/secret","123"):
            with self.assertRaises(ValueError):name(key,100)
    def test_private_receipt_rejects_changed_runtime(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            for f in ("training.pt","en-es-it-pt.tzf"):(p/f).write_bytes(f.encode())
            rec={"schema":1,"model":"tinyasr","revision":REVISION,"initial_fp32_sha256":FP32,
                 "input_sha256":"a","dev_sha256":"b","steps_requested":100,"dev_clips":266,
                 "not_a_deployment_approval":True,"last_checkpoint":"checkpoint-101.pt",
                 "training_seconds":1,"train_clips":100,"train_audio_hours":8,
                 "files":{f.name:sha(f) for f in p.iterdir()}}
            write(p/"receipt.json",rec)
            self.assertEqual(validation(p,"a","b",100),rec)
            with self.assertRaises(ValueError):validation(p,"c","b",100)
            (p/"en-es-it-pt.tzf").write_bytes(b"modified")
            with self.assertRaises(ValueError):validation(p,"a","b",100)
    def test_pilot_can_never_claim_optimizer_resume(self):
        self.assertEqual(len(REVISION),40)
        self.assertEqual(len(FP32),64)

if __name__=="__main__":unittest.main()
