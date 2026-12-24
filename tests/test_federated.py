import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import rioplatense_federated as f
import colab_federated_round as c
from colab_remote_worker import make_zip
from colab_transfer import digest


class FederatedTests(unittest.TestCase):
    def test_split_reproducible_disjoint_and_complete(self):
        rows=[{"audio":f"/different/{i:064x}.wav","text":"a"} for i in range(7)]
        shards=f.split(rows)
        self.assertEqual(shards,f.split(list(reversed(rows))))
        self.assertEqual([len(shards[s]) for s in f.SHARDS],[4,3])
        self.assertEqual(len({r["audio"] for s in shards.values() for r in s}),7)
        with self.assertRaises(ValueError):
            f.split(rows+[rows[0]])

    def test_weighted_merge_matches_single_full_batch_sgd(self):
        # One step of mean squared error SGD from the same parent is
        # mathematically exactly the weighted average of independent steps.
        x=np.array([1.,2.,3.]); y=np.array([3.,1.,2.])
        start=.4
        update=lambda a,b: np.array([start-.1*np.mean(2*a*(a*start-b))],dtype="<f4")
        one=update(x[:1],y[:1]); two=update(x[1:],y[1:])
        merged=f.average([{"w":one},{"w":two}],[1,2],{"w":one})
        np.testing.assert_allclose(merged["w"],update(x,y),rtol=1e-6)

    def test_invalid_updates(self):
        a={"w":np.array([1,2],dtype="<f4")}
        for invalid in ({"w":np.array([1,math.inf],dtype="<f4")},
                        {"w":np.array([1],dtype="<f4")}, {"w":np.array([1,2],dtype="f8")}, {"z":a["w"]}):
            with self.assertRaises(ValueError):
                f.average([a,invalid],[1,1],a)
        with self.assertRaises(ValueError):
            f.average([a],[1],a)
        with self.assertRaises(ValueError):
            f.average([a,a],[1,0],a)

    def test_checkpoint_roundtrip_and_wrong_shard_parent(self):
        template={"w":np.array([1,2],dtype="<f4")}
        update={"w":np.array([3,4],dtype="<f4")}
        cfg={"parent_sha256":f.fingerprint(template),"shards":{"a":{"provider":"colab","clips":3},"b":{"provider":"github","clips":3}}}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            folder=root/"payload"; folder.mkdir()
            np.savez(folder/"update.npz",**update)
            metadata={"config":cfg,"shard":"a","provider":"colab","counts":{"clips":2,"excluded_ctc_infeasible":1},
                      "losses":[3.,2.],"started_unix":1.,"finished_unix":3.,"training_seconds":2.,
                      "weights_sha256":f.fingerprint(update),"file_sha256":digest(folder/"update.npz")}
            (folder/"receipt.json").write_text(json.dumps(metadata))
            archive=root/"update.zip"; make_zip(folder,archive)
            weights, rec=f.contribution(archive,root/"ok",cfg,"a",template)
            self.assertEqual(f.fingerprint(weights),f.fingerprint(update))
            self.assertEqual(rec["counts"]["clips"],2)
            with self.assertRaises(ValueError):
                f.contribution(archive,root/"wrong",cfg,"b",template)
            with self.assertRaises(ValueError):
                f.contribution(archive,root/"stale",{**cfg,"parent_sha256":"other"},"a",template)

    def test_real_ctc_training_merge_and_second_round(self):
        import torch
        rng=np.random.default_rng(1)
        parent=f.initial()
        self.assertEqual(f.fingerprint(parent),f.fingerprint(f.initial()))
        examples=[(torch.tensor(rng.normal(size=(20,64)),dtype=torch.float32),
                   torch.tensor([2,3],dtype=torch.long)) for _ in range(4)]
        a,la=f.train_arrays(parent,examples[:2]); b,lb=f.train_arrays(parent,examples[2:])
        merged=f.average([a,b],[2,2],parent)
        self.assertNotEqual(f.fingerprint(merged),f.fingerprint(parent))
        self.assertTrue(all(math.isfinite(x) for x in la+lb))
        second,_=f.train_arrays(merged,examples[:2],epochs=1)
        self.assertNotEqual(f.fingerprint(second),f.fingerprint(merged))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"round.npz"; np.savez(p,**merged)
            self.assertEqual(f.fingerprint(f.read_state(p,parent)),f.fingerprint(merged))

    def test_kaggle_fail_closed(self):
        denied=subprocess.CompletedProcess([],1,"","403 Permission denied")
        with patch.object(c.kaggle,"status",side_effect=RuntimeError("denied")):
            with self.assertRaises(RuntimeError):
                c.kaggle_preflight("owner",{"campaign":"test","round":1},lambda *a:denied)
        with patch.object(c.kaggle,"status",return_value="running"):
            with self.assertRaises(c.Refused):
                c.kaggle_preflight("owner",{"campaign":"test","round":1},lambda *a:denied)
        with patch.object(c.kaggle,"status",return_value="missing"):
            with self.assertRaises(c.Refused):
                c.kaggle_preflight("owner",{"campaign":"test","round":1},lambda *a:denied)
            ref,dataset=c.kaggle_preflight("owner",{"campaign":"test","round":1},
                                           lambda *a:subprocess.CompletedProcess([],0,"ready",""))
            self.assertEqual(ref,"owner/voxbridge-fed-test-001")
            self.assertEqual(dataset,"owner/voxbridge-rioplatense-1h")

    def test_attempt_marker_no_automatic_retry(self):
        class Store:
            def __init__(self, files):
                self.files=set(files)
            def find(self,name):
                return name in self.files
        original="fed-attempt-test-001.zip"
        retry="fed-attempt-reviewed-retry-test-001.zip"
        complete="federated-test-001.zip"
        proof="storage-proof-v1.zip"
        with self.assertRaises(c.Refused):
            c.select_attempt(Store([proof,original]),"test",1,"kaggle",False)
        self.assertEqual(c.select_attempt(Store([proof,original]),"test",1,"kaggle",True),(complete,retry,original))
        for files,mode in (([proof,original,retry],"kaggle"),([proof,original,complete],"kaggle"),
                           ([proof],"kaggle"),([proof,original],"local")):
            with self.assertRaises(c.Refused):
                c.select_attempt(Store(files),"test",1,mode,True)

    def test_retry_matches_original_configuration(self):
        class Store:
            def __init__(self, archive):
                self.archive=archive
            def get(self,name,destination):
                destination.write_bytes(self.archive.read_bytes())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            original={"commit":"a"*40,"round":1,"parent_sha256":"b"*64,"shards":{"a":326,"b":325}}
            store_dir=root/"proof"
            store_dir.mkdir()
            (store_dir/"config.json").write_text(json.dumps(original))
            archive=root/"proof.zip"
            make_zip(store_dir,archive)
            store=Store(archive)
            for i,(new,valid) in enumerate(((dict(original,commit="c"*40),True),
                (original,False),(dict(original,commit="c"*40,round=2),False))):
                case=root/str(i)
                case.mkdir()
                if valid:
                    c.validate_retry_config(store,case,"proof.zip",new)
                else:
                    with self.assertRaises(c.Refused):
                        c.validate_retry_config(store,case,"proof.zip",new)

    def test_private_offline_kernel_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            parent=root/"parent.npz"
            weights=f.initial()
            np.savez(parent,**weights)
            cfg={"round":1,"parent_sha256":f.fingerprint(weights)}
            size=c.build_kernel(root/"kernel",cfg,"owner/round","owner/data",parent)
            print(f"KAGGLE_SOURCE_TEST_BYTES={size}")
            self.assertLess(size,250_000)
            self.assertLess(size,c.KAGGLE_SOURCE_LIMIT)
            meta=json.loads((root/"kernel/kernel-metadata.json").read_text())
            self.assertEqual((meta["is_private"],meta["enable_gpu"],meta["enable_internet"]),("true","false","false"))
            self.assertEqual(meta["dataset_sources"],["owner/data"])
            source=(root/"kernel/kernel.py").read_text()
            self.assertIn("PARENT=None", source)
            self.assertIn("fingerprint(parent)",source)
            compile(source,"kernel.py","exec")
            before=list(sys.path)
            try:
                with patch.object(f,"run_worker") as worker:
                    exec(compile(source,"kernel.py","exec"),{})
                    worker.assert_called_once()
                    self.assertEqual(f.fingerprint(worker.call_args.args[4]),cfg["parent_sha256"])
            finally:
                sys.path[:]=before
            with self.assertRaises(ValueError):
                c.build_kernel(root/"bad",dict(cfg,parent_sha256="0"*64),"owner/round","owner/data",parent)
            changed={k:v.copy() for k,v in weights.items()}
            key=next(iter(changed))
            changed[key].flat[0]+=1.
            np.savez(root/"changed.npz",**changed)
            with self.assertRaises(ValueError):
                c.build_kernel(root/"wrong",dict(cfg,parent_sha256=f.fingerprint(changed)),"owner/round","owner/data",root/"changed.npz")
            with patch.object(c,"KAGGLE_SOURCE_LIMIT",1):
                with self.assertRaises(c.Refused):
                    c.build_kernel(root/"oversized",cfg,"owner/round","owner/data",parent)
            self.assertFalse((root/"oversized").exists())


if __name__ == "__main__":
    unittest.main()
