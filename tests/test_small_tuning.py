"""Offline synthetic checks: no keys, private speech, or model downloads."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from colab_transfer import digest
from small_checkpoint_store import (
    verified_put, upload_parts, read_index, restore_parts, smoke, validate_index
)
from small_tuning_research import ARMS
from small_latency_research import speed_gate
from train_rioplatense import augment_pcm, training_budget
from local_streaming_asr import replay, Update


class MemoryStore:
    def __init__(self):
        self.objects={}
        self.creates=0
        self.ambiguous=False

    def find(self, name):
        return name in self.objects

    def put(self, name, path):
        if name in self.objects:
            raise ValueError("Duplicate")
        self.creates += 1
        self.objects[name]=path.read_bytes()
        if self.ambiguous:
            self.ambiguous=False
            raise BrokenPipeError()
        return digest(path)

    def get(self, name, target):
        with target.open("xb") as f:
            f.write(self.objects[name])
        return digest(target)


class TuningTests(unittest.TestCase):
    def test_shards_roundtrip_and_corruption(self):
        store=MemoryStore()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            archive=root/"test.zip"
            with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED) as z:
                z.writestr("x",b"abc"*100)
            work=root/"work"
            work.mkdir()
            rebuilt,n=upload_parts(lambda:store,archive,"probe-v3",work,part_bytes=64)
            self.assertGreater(n,1)
            self.assertEqual(digest(archive),digest(rebuilt))
            idx=read_index(work/"index-readback.zip")
            prefix=idx["prefix"]
            existing=root/"existing.zip"
            existing.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                restore_parts(lambda:store,idx,prefix,existing)
            self.assertEqual(existing.read_bytes(),b"keep")
            store.objects[idx["parts"][0]["name"]]=b"bad"
            target=root/"corrupt.zip"
            with self.assertRaises(ValueError):
                restore_parts(lambda:store,idx,prefix,target)
            self.assertFalse(target.exists())

    def test_ambiguous_write_uses_readback_not_duplicate(self):
        s=MemoryStore()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"a.zip"
            p.write_bytes(b"payload")
            s.ambiguous=True
            self.assertEqual(verified_put(lambda:s,"a.zip",p),digest(p))
            self.assertEqual(s.creates,1)
            self.assertEqual(verified_put(lambda:s,"a.zip",p),digest(p))
            self.assertEqual(s.creates,1)
            p.write_bytes(b"different")
            with self.assertRaises(ValueError):
                verified_put(lambda:s,"a.zip",p)
            self.assertEqual(s.creates,1)

    def test_storage_smoke(self):
        store=MemoryStore()
        with tempfile.TemporaryDirectory() as tmp:
            self.assertGreater(smoke(lambda:store,"smoke-v3",Path(tmp)),1)

    def test_reject_bad_index(self):
        with self.assertRaises(ValueError):
            validate_index({"schema":1,"prefix":"bad/.."},"bad/..")

    def test_augmentation_deterministic_bounded(self):
        x=np.arange(-16000,16000,dtype="<i2").tobytes()
        altered=0
        for i in range(30):
            a,changed=augment_pcm(x,i)
            b,again=augment_pcm(x,i)
            self.assertEqual((a,changed),(b,again))
            self.assertEqual(len(a),len(x))
            altered+=changed
            if not changed:
                self.assertEqual(a,x)
        self.assertGreater(altered,0)
        self.assertLess(altered,30)

    def test_arm_controls(self):
        self.assertEqual(len(ARMS),7)
        b=ARMS["b-epochs4"]
        for name, recipe in ARMS.items():
            if name!="b-epochs4":
                self.assertEqual(sum(a!=c for a,c in zip(b,recipe)),1)
            steps, budget, patience=training_budget(5244,8,recipe[0],6000,200)
            self.assertEqual(budget,steps*recipe[0])

    def test_speed_gate_protects_accuracy(self):
        a={"n":100,"errors":0,"nonempty":100,"wer_pct":7.0,"critical_lexical_mismatches":0,
           "final_within_700ms":99,"p95_first_final_ms":500,"p95_all_text_ms":700,"rtf_p95":.4}
        b={**a,"p95_first_final_ms":430}
        self.assertTrue(speed_gate(a,b)["pass"])
        self.assertFalse(speed_gate(a,{**b,"wer_pct":7.2})["pass"])
        self.assertFalse(speed_gate(a,{**b,"final_within_700ms":98})["pass"])
        self.assertFalse(speed_gate(a,{**b,"critical_lexical_mismatches":1})["pass"])

    def test_chunk_sizes_preserve_pcm_and_tail(self):
        class Fake:
            def __init__(self):self.seen=[]
            @contextmanager
            def session(self):
                owner=self
                class Session:
                    def push(self,pcm):
                        owner.seen.append(pcm)
                        return []
                    def finish(self):
                        return [Update(final="hola")],"hola"
                yield Session()
        pcm=b"\x01\x00"*1730
        for n in (50,100,200):
            f=Fake()
            r=replay(f,pcm,chunk_ms=n)
            self.assertEqual(b"".join(f.seen),pcm+bytes(600*32))
            self.assertTrue(all(len(c)<=n*32 for c in f.seen))
            self.assertEqual(r["text"],"hola")
        with self.assertRaises(ValueError):
            replay(Fake(),pcm,chunk_ms=0)


if __name__=="__main__":
    unittest.main()
