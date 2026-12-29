import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from test_small_tuning import MemoryStore
from small_checkpoint_store import persist_adapter, persist_full, recover_full
from local_streaming_asr import tree_hash
from small_v4_research import ARMS, PREVIOUS_RUN, prefix, repeated_gain


class ContinuationTests(unittest.TestCase):
    def test_verified_full_and_compact_recovery(self):
        store=MemoryStore()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            output=root/"output"
            stage=output/"8h"
            adapted=stage/"adapted"
            adapted.mkdir(parents=True)
            (adapted/"config.json").write_text("{}")
            (adapted/"model.safetensors").write_bytes(b"synthetic-weight")
            (output/"base.json").write_text("{}")
            (stage/"adapter.safetensors").write_bytes(b"synthetic-adapter")
            (stage/"complete.json").write_text(json.dumps(
                {"settings":{"stage":"8h"},"checkpoint_files":tree_hash(adapted)}))
            meta={"schema":1,"stage":"8h","model":"small","not_a_deployment_approval":True}
            work=root/"work"
            work.mkdir()
            persist_adapter(lambda:store,output,"8h","synthetic-v4",work,meta)
            persist_full(lambda:store,output,"8h","synthetic-v4",work,meta)
            path,sha,rec=recover_full(lambda:store,"synthetic-v4",root/"read",meta)
            self.assertEqual(tree_hash(path/"8h/adapted"),tree_hash(adapted))
            self.assertEqual(len(sha),64)
            self.assertEqual(rec["stage"],"8h")
            with self.assertRaises(ValueError):
                recover_full(lambda:store,"synthetic-v4",root/"bad-parent",{**meta,"model":"tiny"})
            store.objects["synthetic-v4-adapter.zip"]=b"corrupt"
            with self.assertRaises(Exception):
                recover_full(lambda:store,"synthetic-v4",root/"bad-adapter",meta)

    def test_repeated_gain_clusters_clips(self):
        refs=[{"id":str(i),"text":"hola mundo"} for i in range(8)]
        a={"rows":[{"sample":x,"text":"hola"} for x in refs]}
        b={"rows":[{"sample":x,"text":"hola mundo"} for x in refs]}
        self.assertEqual(repeated_gain([(a,b),(a,b)]),{"point_pp":50.,"low_pp":50.,"high_pp":50.})
        self.assertEqual(repeated_gain([(a,b),(b,a)])["point_pp"],0.)
        with self.assertRaises(ValueError):
            repeated_gain([(a,b),(a,{"rows":list(reversed(b["rows"]))})])

    def test_recipes_lock_parent_and_run_identity(self):
        self.assertEqual(ARMS["h-g-low"][:3],ARMS["i-g-augment"][:3])
        self.assertNotEqual(ARMS["h-g-low"][3],ARMS["i-g-augment"][3])
        self.assertIn(PREVIOUS_RUN,prefix("g-lrhalf","123-1"))
        self.assertNotEqual(prefix("h-g-low","123-1"),prefix("h-g-low","123-2"))
        with self.assertRaises(ValueError):
            prefix("j-f-low","../invalid")


if __name__=="__main__":
    unittest.main()
