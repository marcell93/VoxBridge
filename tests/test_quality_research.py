"""Deterministic quality recipe, restart, gating and transport tests."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import torch
import rioplatense_quality as q
import rioplatense_quality_v3 as v3
from rioplatense_scratch import ctc_append
import rioplatense_federated as f
import quality_campaign as campaign
import colab_federated_round as c
import kaggle_stage_publish as kp
from colab_remote_worker import make_zip


def metrics(wer=80., nonempty=10, critical=2):
    return {"n":10,"errors":0,"nonempty":nonempty,"wer_pct":wer,
            "critical_lexical_mismatches":critical}


class QualityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3)

    def examples(self):
        rng=np.random.default_rng(7)
        return [(torch.tensor(rng.normal(size=(16,64)),dtype=torch.float32),
                 torch.tensor([2,3,3,4],dtype=torch.long)) for _ in range(4)]

    def test_causal_downsample_chunk_parity(self):
        # Numeric input, not real speech; checks stream offset and frame phase.
        raw=(np.arange(3201,dtype=np.int16)%127).astype("<i2").tobytes()
        full=q.QualityFramer().push(raw)
        stream=q.QualityFramer()
        pieces=[stream.push(raw[i:i+306]) for i in range(0,len(raw),306)]
        np.testing.assert_allclose(np.concatenate(pieces),full,rtol=1e-5,atol=1e-5)
        self.assertGreater(len(full),0)

    def test_recipe_and_real_ctc_gradient(self):
        old=f.initial()
        new=f.initial(q.RECIPE)
        self.assertNotEqual(f.fingerprint(old),f.fingerprint(new))
        self.assertEqual(float(new["output.bias"][0]),-1.5)
        self.assertEqual(f.fingerprint(new),f.fingerprint(f.initial(q.RECIPE)))
        for epoch in (1,3):
            model=f.model_for(new)
            loss=q.objective(model,self.examples(),"cpu",epoch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        trained,losses=f.train_arrays(new,self.examples(),epochs=3,recipe=q.RECIPE)
        self.assertEqual(len(losses),3)
        self.assertNotEqual(f.fingerprint(new),f.fingerprint(trained))

    def test_resume_exactly_matches_uninterrupted_optimizer(self):
        weights=f.initial(q.RECIPE)
        model=f.model_for(weights)
        opt=torch.optim.AdamW(model.parameters(),lr=q.LR)
        examples=self.examples()
        opts={"recipe":q.RECIPE}
        loss=q.train_epoch(model,opt,examples,2,1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"checkpoint.pt"
            q.save_state(path,model,opt,opts,1,[loss],[],None)
            resumed=f.model_for(weights)
            optimizer=torch.optim.AdamW(resumed.parameters(),lr=q.LR)
            state=q.load_state(path,resumed,optimizer,opts)
            self.assertEqual(state["epoch"],1)
            a=q.train_epoch(model,opt,examples,2,2)
            b=q.train_epoch(resumed,optimizer,examples,2,2)
            self.assertEqual(a,b)
            self.assertEqual(f.fingerprint(f.state(model)),f.fingerprint(f.state(resumed)))
            with self.assertRaises(ValueError):
                q.load_state(path,resumed,optimizer,{"recipe":"other"})

    def test_deadline_and_quality_gates(self):
        model=f.model_for(f.initial(q.RECIPE))
        opt=torch.optim.AdamW(model.parameters(),lr=q.LR)
        self.assertIsNone(q.train_epoch(model,opt,self.examples(),2,1,deadline=0))
        self.assertFalse(q.research_eligible(metrics(100.,0)))
        self.assertFalse(q.research_eligible(metrics(99.,9)))
        self.assertTrue(q.research_eligible(metrics()))
        self.assertTrue(q.better(metrics(79.),metrics(80.)))
        self.assertFalse(q.better(metrics(79.,critical=3),metrics(80.)))
        self.assertFalse(q.better(metrics(81.),metrics(80.)))
        plateau=[{"epoch":e,"dev":metrics()} for e in (4,8,12,16)]
        self.assertEqual(q.stop_reason(plateau,48),"dev-plateau-review")
        improved=plateau[:-1]+[{"epoch":16,"dev":metrics(75.)}]
        self.assertIsNone(q.stop_reason(improved,48))
        self.assertEqual(q.stop_reason([{"epoch":4,"dev":metrics(4.)}],48),"dev-target-review")

    def test_fixed_horizon_and_public_metrics_whitelist(self):
        a=SimpleNamespace(recipe=v3.RECIPE,target_epochs=48,start_epoch=16,stage="1h")
        plateau=[{"epoch":e,"dev":metrics()} for e in (4,8,12,16)]
        self.assertEqual(campaign.campaign_stop_reason(a,plateau),"dev-plateau-review")
        a.fixed_horizon=True
        self.assertIsNone(campaign.campaign_stop_reason(a,plateau))
        self.assertEqual(campaign.campaign_stop_reason(a,[{"epoch":48,"dev":metrics()}]),"epoch-budget")
        self.assertEqual(campaign.campaign_stop_reason(a,[{"epoch":20,"dev":metrics(4.)}]),"dev-target-review")
        m={**metrics(92.),"compute_ms":{"p95_ms":21.5},"final_within_700ms":10,
            "transcript":"private","identity":"private"}
        rows=plateau+[{"epoch":20,"dev":m,"training_seconds":8.,"private":"private"}]
        import time
        with tempfile.TemporaryDirectory() as d:
            a.metrics_output=Path(d)/"report.json"
            campaign.write_public_metrics(a,rows,{"clips":651,"audio_hours":1.01,"private":"private"},
                                          time.monotonic(),8.,"in-progress")
            result=json.loads(a.metrics_output.read_text())
            self.assertEqual([b["epoch"] for b in result["blocks"]],[20])
            self.assertEqual(result["blocks"][0]["p95_compute_ms"],21.5)
            self.assertTrue(result["blocks"][0]["research_eligible"])
            self.assertNotIn("transcript",a.metrics_output.read_text())
            self.assertNotIn('"private"',a.metrics_output.read_text())
            self.assertTrue(result["not_a_deployment_approval"])

    def test_comparison_reference_dev_fail_closed(self):
        class Store:
            def get(self,name,path):
                self.name=name
                path.write_bytes(b"mock")
        a=SimpleNamespace(compare_dev_campaign="reference",compare_dev_epoch=16)
        cfg={"dev_sha256":"a","recipe":v3.RECIPE,"recipe_sha256":"b",
             "acoustic_code_sha256":"c","hidden":128,"batch":16,"lr":v3.LR}
        def extract(src,dest,**kw):
            dest.mkdir()
            (dest/"training.pt").write_bytes(b"test")
            receipt={"settings":{**cfg,"campaign":"reference"},"epoch":16,
                     "not_a_deployment_approval":True,
                     "checkpoint_sha256":campaign.digest(dest/"training.pt")}
            (dest/"summary.json").write_text(json.dumps(receipt))
        with tempfile.TemporaryDirectory() as d,patch.object(campaign,"safe_extract",side_effect=extract):
            st=Store()
            root=Path(d)
            campaign.verify_reference_dev(st,root,a,cfg)
            self.assertEqual(st.name,"quality-reference-016.zip")
            other=root/"other";other.mkdir()
            with self.assertRaises(ValueError):
                campaign.verify_reference_dev(st,other,a,{**cfg,"dev_sha256":"different"})

    def test_compact_exact_round_two_kernel(self):
        weights=f.initial(q.RECIPE)
        parent=f.transport_roundtrip(weights)
        self.assertNotEqual(f.fingerprint(weights),f.fingerprint(parent))
        with self.assertRaises(ValueError):
            f.transport_bytes(weights)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); file=root/"parent.npz"
            file.write_bytes(f.transport_bytes(parent))
            self.assertEqual(f.fingerprint(f.read_transport(file,weights)),f.fingerprint(parent))
            np.savez(file,**parent)
            cfg={"round":2,"recipe":q.RECIPE,"parent_sha256":f.fingerprint(parent)}
            size=c.build_kernel(root/"kernel",cfg,"owner/round","owner/data",file)
            print(f"KAGGLE_COMPACT_ROUND_TWO_BYTES={size}")
            self.assertLess(size,c.KAGGLE_SOURCE_LIMIT)
            code=(root/"kernel/kernel.py").read_text()
            before=list(sys.path)
            try:
                with patch.object(f,"run_worker") as worker:
                    exec(compile(code,"kernel.py","exec"),{})
                    worker.assert_called_once()
                    self.assertEqual(f.fingerprint(worker.call_args.args[4]),cfg["parent_sha256"])
            finally:
                sys.path[:]=before

    def test_kaggle_alignment_wait_and_fail_closed(self):
        with patch.object(c.kaggle,"status",side_effect=["queued","running"]),patch.object(c.time,"sleep"):
            c.wait_kaggle_running("owner/round",seconds=10)
        with patch.object(c.kaggle,"status",return_value="complete"):
            with self.assertRaises(c.Refused):
                c.wait_kaggle_running("owner/round",seconds=10)

    def test_plan_selects_latest_without_launch(self):
        class Store:
            def __init__(self,files): self.files=set(files)
            def find(self,name): return name in self.files
        st=Store(["quality-test-004.zip","quality-test-008.zip","storage-proof-v1.zip","input-1h.zip"])
        self.assertEqual(campaign.choose_latest(st,"test",16),8)
        a=SimpleNamespace(campaign="test",recipe=v3.RECIPE,stage="1h",target_epochs=16,budget_minutes=20)
        plan=campaign.available_plan(st,a)
        self.assertEqual(plan["latest_checkpoint_epoch"],8)
        self.assertFalse(plan["federated_pilot_gate"]["present"])
        self.assertTrue(plan["read_only"])
        self.assertTrue(plan["input_available"])

    def test_federated_pilot_gate_and_verify_quality_pilot(self):
        from colab_transfer import digest
        identity={"stage":"1h","stage_sha256":"a"*64,"dev_sha256":"b"*64}
        settings={"recipe":v3.RECIPE,"recipe_sha256":digest(Path(v3.__file__)),
                  "acoustic_code_sha256":"c"*64,"stage":"1h","stage_sha256":identity["stage_sha256"],
                  "dev_sha256":identity["dev_sha256"],"campaign":"ctc-alignment-v3",
                  "hidden":f.HIDDEN,"batch":f.BATCH,"lr":v3.LR}
        dev_bad={"n":266,"errors":0,"nonempty":266,"wer_pct":99.74,"critical_lexical_mismatches":21,
                 "compute_ms":{"p95_ms":21.2},"final_within_700ms":266}
        dev_ok={**dev_bad,"wer_pct":94.9}
        def receipt(dev, epoch=16):
            return {"settings":settings,"commit":"d"*40,"epoch":epoch,
                    "history":[{"epoch":epoch,"dev":dev,"training_seconds":1.,"loss":1.}],
                    "checkpoint_sha256":None,"best_epoch":epoch,"not_a_deployment_approval":True}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            folder=root/"checkpoint"
            folder.mkdir()
            folder.joinpath("training.pt").write_bytes(b"checkpoint")
            rec=receipt(dev_bad)
            rec["checkpoint_sha256"]=digest(folder/"training.pt")
            folder.joinpath("summary.json").write_text(json.dumps(rec))
            archive=root/"pilot.zip"
            make_zip(folder,archive)
            failures=campaign.federated_pilot_failures(rec,epoch=16,campaign="ctc-alignment-v3",
                recipe=v3.RECIPE,identity=identity,checkpoint_sha256=rec["checkpoint_sha256"])
            self.assertTrue(any("WER" in item for item in failures))
            rec_ok=receipt(dev_ok)
            rec_ok["checkpoint_sha256"]=rec["checkpoint_sha256"]
            self.assertEqual(campaign.federated_pilot_failures(rec_ok,epoch=16,campaign="ctc-alignment-v3",
                recipe=v3.RECIPE,identity=identity,checkpoint_sha256=rec["checkpoint_sha256"]),[])
            class Store:
                def get(self,name,dest):
                    dest.write_bytes(archive.read_bytes())
            args=SimpleNamespace(quality_campaign="ctc-alignment-v3",quality_epoch=16,recipe=v3.RECIPE,stage="1h")
            work=root/"work"; work.mkdir()
            with self.assertRaises(c.Refused) as ctx:
                c.verify_quality_pilot(Store(),work,args,identity)
            self.assertIn("99.74",str(ctx.exception))

    def test_viterbi_alignment_and_gradient(self):
        rng=np.random.default_rng(7)
        path=v3.viterbi_path(rng.normal(size=(20,6)),[2,3,3,4])
        text,_=ctc_append(path)
        self.assertEqual(text,ctc_append([2,3,0,3,4])[0])
        with self.assertRaises(ValueError):
            v3.viterbi_path(np.zeros((3,6)),[2,2,3])
        model=f.model_for(f.initial())
        loss=v3.objective(model,self.examples(),"cpu",3)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertFalse(v3.research_eligible(metrics(99.92)))
        self.assertTrue(v3.research_eligible(metrics(94.9)))

    def test_stage_publish_private_and_idempotent(self):
        calls=[]
        def cli(*args):
            calls.append(args)
            if args[:2]==("datasets","status"):
                if len(calls)==1:
                    return subprocess.CompletedProcess([],1,"","404 Not Found")
                return subprocess.CompletedProcess([],0,"ready","")
            self.assertEqual(args[:3],("datasets","create","-p"))
            self.assertFalse("--public" in args)
            self.assertFalse("version" in args)
            self.assertEqual(set(p.name for p in args[3].iterdir()),
                             {kp.ARCHIVE,kp.RECEIPT,"dataset-metadata.json"})
            return subprocess.CompletedProcess([],0,"created","")
        class Store:
            def get(self,name,destination):
                self.name=name
                destination.write_bytes(b"mock")
        def extract(src,dest):
            dest.mkdir()
            (dest/kp.ARCHIVE).write_bytes(b"zip")
            (dest/kp.RECEIPT).write_text("{}")
        with tempfile.TemporaryDirectory() as d,patch.object(kp,"safe_extract",side_effect=extract),patch.object(kp,"restore_input"):
            r=kp.publish(Store(),Path(d),"owner","4h",cli)
            self.assertTrue(r["private_input_ready"])
            self.assertTrue(r["no_training"])
            self.assertEqual(len(calls),3)
        with tempfile.TemporaryDirectory() as d:
            ready=lambda *a:subprocess.CompletedProcess([],0,"ready","")
            r=kp.publish(Store(),Path(d),"owner","4h",ready)
            self.assertTrue(r["already_ready"])
            denied=lambda *a:subprocess.CompletedProcess([],1,"","403 Forbidden")
            with self.assertRaises(c.Refused):
                kp.publish(Store(),Path(d),"owner","4h",denied)

    def test_durable_block_and_resume(self):
        class Store:
            def __init__(self): self.files={"storage-proof-v1.zip":b"proof"}
            def find(self,name): return name in self.files
            def get(self,name,dest): dest.write_bytes(self.files.get(name,b"input"))
            def put(self,name,source):
                if name in self.files: raise ValueError("duplicate")
                self.files[name]=source.read_bytes()
        store=Store()
        identity={"stage_sha256":"a"*64,"dev_sha256":"b"*64}
        args=SimpleNamespace(commit="c"*40,stage="1h",campaign="test",start_epoch=0,
            target_epochs=4,block_epochs=2,budget_minutes=5)
        examples=self.examples()
        # Exercise actual optimizer, archive, state and immutable handoff,
        # with a simulated private store and synthetic tensors.
        from kaggle_rioplatense_data import safe_extract as unpack
        def extract(src,dest,**kw):
            if src.name=="input.zip":
                dest.mkdir()
            else:
                unpack(src,dest,**kw)
        with tempfile.TemporaryDirectory() as d,patch.dict(campaign.os.environ,
                {"COLAB_FREE_CONFIRMED":"true","COLAB_REAL_TRAINING_CONFIRMED":"true"}), \
             patch.object(campaign,"safe_extract",side_effect=extract), \
             patch.object(campaign,"restore_input",return_value=identity), \
             patch.object(campaign,"verified_rows"),patch.object(campaign,"cv_clips",return_value=[None]), \
             patch.object(q,"prepare_features",return_value=(examples,{"clips":4,"audio_hours":.1})), \
             patch.object(campaign,"score",side_effect=[metrics(90.),metrics(85.),metrics(80.)]):
            root=Path(d)/"one";root.mkdir()
            r=campaign.run(store,args,root)
            self.assertEqual(r["completed_epochs"],4)
            self.assertIn("quality-test-002.zip",store.files)
            self.assertIn("quality-test-004.zip",store.files)
            root=Path(d)/"duplicate";root.mkdir()
            with self.assertRaises(c.Refused):
                campaign.run(store,args,root)
            args.start_epoch=4;args.target_epochs=6
            root=Path(d)/"two";root.mkdir()
            r=campaign.run(store,args,root)
            self.assertEqual(r["completed_epochs"],6)
            self.assertEqual(r["best_epoch"],6)
            self.assertIn("quality-test-006.zip",store.files)


if __name__=="__main__":
    unittest.main()
