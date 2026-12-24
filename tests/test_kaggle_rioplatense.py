import importlib.util
import json
from datetime import date
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kaggle_rioplatense_data import portable, restore_input, safe_extract, ARCHIVE
from kaggle_rioplatense_dispatch import choose, status, build_kernel, validate, dispatch
from train_rioplatense import stage_fingerprint

TODAY = date(2026, 12, 23)
CAMPAIGN = "rioplatense-1h"


def receipt(slot="a", epoch=2, day="2026-12-22", parent=None, progress=None):
    value = "a" if slot == "a" else "b"
    return {"schema": 1, "campaign": CAMPAIGN, "stage": "1h", "slot": slot, "epoch": epoch,
            "best_epoch": epoch, "date": day, "commit": "c"*40, "checkpoint_sha256": value*64,
            "parent_sha256": parent, "data_sha256": "d"*64, "dev_sha256": "e"*64,
            "dev": {"n": 1, "reference_words": 2, "errors": 0, "wer_pct": 100.},
            "progress": (progress or []) + [{"epoch": epoch, "date": day, "wer_pct": 100.}],
            "not_a_deployment_approval": True}


def fixture(root):
    prepared = root / "prepared"
    (prepared / "wav").mkdir(parents=True)
    (prepared / "manifests").mkdir()
    parts = {}
    for i, (name, sentence) in enumerate((("train-1h", "hola"), ("dev", "buen día"), ("test", "reserved text"))):
        import struct
        pcm = b"".join(struct.pack("<h", int(5000*math.sin(j*(0.05+i*0.01)))) for j in range(16000))
        path = prepared / "wav" / (hashlib.sha256(pcm).hexdigest() + ".wav")
        with wave.open(str(path), "wb") as w:
            w.setparams((1,2,16000,0,"NONE","not compressed"))
            w.writeframes(pcm)
        rows = [{"audio": str(path), "text": sentence}]
        (prepared / "manifests" / (name+".jsonl")).write_text(json.dumps(rows[0])+"\n")
        parts[name] = {"sha256": stage_fingerprint(rows), "clips": 1}
    (prepared / "data-report.json").write_text(json.dumps({
        "dataset":"fixture", "license":"CC0-1.0", "seed":1, "benchmark_manifest_sha256":"f"*64,
        "stages":{"1h":parts["train-1h"]}, "splits":{"dev":parts["dev"],"test":parts["test"]}}))
    return prepared


class DatasetTests(unittest.TestCase):
    def test_private_portable_train_dev_only_and_integrity(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            original = fixture(root)
            rec = portable(original, root/"input", "1h", "owner")
            with zipfile.ZipFile(root/"input"/ARCHIVE) as z:
                self.assertEqual(len(z.namelist()), 5)
                self.assertNotIn("test", str(z.namelist()))
                self.assertNotIn(b"reserved text", z.read("data-report.json"))
            restored = restore_input(root/"input", root/"restored", "1h")
            self.assertEqual(restored, rec)
            (root/"input"/ARCHIVE).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                restore_input(root/"input", root/"corrupt", "1h")

    def test_reject_zip_traversal(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with zipfile.ZipFile(root/"bad.zip","w") as z:
                z.writestr("../escape.txt","bad")
            with self.assertRaises(ValueError):
                safe_extract(root/"bad.zip",root/"out")
            self.assertFalse((root/"escape.txt").exists())

    def test_auto_extracted_archive(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            portable(fixture(root), root/"input","1h","owner")
            with zipfile.ZipFile(root/"input"/ARCHIVE) as z:
                z.extractall(root/"input")
            (root/"input"/ARCHIVE).unlink()
            restore_input(root/"input",root/"dest","1h")
            (root/"input"/"data-report.json").write_text("{}")
            with self.assertRaises(ValueError):
                restore_input(root/"input",root/"bad","1h")


class SchedulingTests(unittest.TestCase):
    def test_status_fail_closed(self):
        for s in ("QUEUED","RUNNING","COMPLETE","ERROR"):
            self.assertEqual(status("owner/k", lambda *a: subprocess.CompletedProcess(a,0,'owner/k has status "KernelWorkerStatus.'+s+'"',"")),s.lower())
        self.assertEqual(status("owner/k",lambda *a: subprocess.CompletedProcess(a,1,"","404 Client Error: Not Found")),"missing")
        for result in (subprocess.CompletedProcess([],1,"","401 Unauthorized"),subprocess.CompletedProcess([],0,"unexpected","")):
            with self.assertRaises(RuntimeError):
                status("owner/k",lambda *a: result)

    def test_private_missing_inventory_fallback(self):
        def fake(refs):
            def cli(*a):
                if a[:2] == ("kernels", "status"):
                    if a[2] == "owner/another":
                        return subprocess.CompletedProcess(a,0,'owner/another has status "complete"',"")
                    return subprocess.CompletedProcess(a,1,"","403 Forbidden")
                if a[:2] == ("kernels", "list"):
                    return subprocess.CompletedProcess(a,0,refs,"")
                raise AssertionError(a)
            return cli
        for empty in ("No kernels found", "Kernels not found", "Not found"):
            with self.assertRaises(RuntimeError):
                status("owner/k",fake(empty))
        self.assertEqual(status("owner/k",fake("ref,title\nowner/another,Another")),"missing")
        self.assertEqual(status("owner/k",fake("ref,title\nhttps://www.kaggle.com/code/owner/another,Another")),"missing")
        with self.assertRaises(RuntimeError):
            status("owner/k",fake("ref,title\nowner/k,Existing"))
        with self.assertRaises(RuntimeError):
            status("owner/k",fake("ref,title\nsomeone/other,Wrong owner"))
        def paged(*a):
            if a[:2] == ("kernels","status"):
                if a[2] == "owner/another":
                    return subprocess.CompletedProcess(a,0,'owner/another has status "complete"',"")
                return subprocess.CompletedProcess(a,1,"","403 Forbidden")
            if "--page-token" in a:
                self.assertEqual(a[-1],"opaque-token")
                return subprocess.CompletedProcess(a,0,"Not found","")
            return subprocess.CompletedProcess(a,0,"Next Page Token = opaque-token\nref,title\nowner/another,Another","")
        self.assertEqual(status("owner/k",paged),"missing")
        def denied(*a):
            if a[:2] == ("kernels","status"):
                return subprocess.CompletedProcess(a,1,"","403 Forbidden")
            return subprocess.CompletedProcess(a,0,"ref,title\nowner/another,Another","")
        with self.assertRaises(RuntimeError):
            status("owner/k",denied)

        def owner_filtered(*a):
            if a[:2] == ("kernels","status"):
                if a[2] == "owner/another":
                    return subprocess.CompletedProcess(a,0,'owner/another has status "complete"',"")
                return subprocess.CompletedProcess(a,1,"","403 Forbidden")
            if "--user" in a:
                self.assertEqual(a[a.index("--user")+1],"owner")
                return subprocess.CompletedProcess(a,0,"ref,title\nowner/another,Another","")
            return subprocess.CompletedProcess(a,0,"ref,title\nowner/another,Another\n,Unknown","")
        self.assertEqual(status("owner/k",owner_filtered),"missing")
        def inconsistent(*a):
            if a[:2] == ("kernels","list") and "--user" not in a:
                return subprocess.CompletedProcess(a,0,"ref,title\nowner/k,Existing\n,Unknown","")
            return owner_filtered(*a)
        with self.assertRaises(RuntimeError):
            status("owner/k",inconsistent)

        def typed(*a):
            if a[:2] == ("kernels","status"):
                if a[2] == "owner/another":
                    return subprocess.CompletedProcess(a,0,'owner/another has status "complete"',"")
                return subprocess.CompletedProcess(a,1,"","403 Forbidden")
            if "--kernel-type" in a:
                kind = a[a.index("--kernel-type")+1]
                self.assertIn("--mine",a)
                self.assertEqual(a[a.index("--user")+1],"owner")
                return subprocess.CompletedProcess(a,0,"ref,title\nowner/another,Another" if kind=="notebook" else "Not found","")
            return subprocess.CompletedProcess(a,0,"ref,title\nowner/another,Another\nnull,Unknown","")
        self.assertEqual(status("owner/k",typed),"missing")
        def typed_incomplete(*a):
            if a[:2] == ("kernels","list") and "--kernel-type" in a and "script" in a:
                return subprocess.CompletedProcess(a,0,"ref,title\nnull,Unknown","")
            return typed(*a)
        with self.assertRaises(RuntimeError):
            status("owner/k",typed_incomplete)
        def typed_existing(*a):
            if a[:2] == ("kernels","list") and "--kernel-type" in a and "script" in a:
                return subprocess.CompletedProcess(a,0,"ref,title\nowner/k,Existing","")
            return typed(*a)
        with self.assertRaises(RuntimeError):
            status("owner/k",typed_existing)

    def test_initial_daily_limit_and_busy(self):
        missing={"a":"missing","b":"missing"}
        self.assertEqual(choose(missing,{},TODAY,allow_initialize=False,max_epochs=60)[1],"needs-explicit-initialization")
        self.assertEqual(choose(missing,{},TODAY,allow_initialize=True,max_epochs=60)[0],("a",None))
        ready=receipt()
        self.assertEqual(choose({"a":"complete","b":"missing"},{"a":ready},TODAY,allow_initialize=False,max_epochs=60)[0],("b",ready))
        self.assertEqual(choose({"a":"complete","b":"running"},{"a":ready},TODAY,allow_initialize=False,max_epochs=60)[1],"already-running")
        self.assertEqual(choose({"a":"complete","b":"error"},{"a":ready},TODAY,allow_initialize=False,max_epochs=60)[1],"provider-error-paused")
        self.assertEqual(choose({"a":"complete","b":"missing"},{"a":receipt(day=str(TODAY))},TODAY,allow_initialize=True,max_epochs=60)[1],"daily-limit")
        self.assertEqual(choose({"a":"complete","b":"missing"},{"a":ready},TODAY,allow_initialize=True,max_epochs=2)[1],"epoch-target-reached")

    def test_chain_and_plateau(self):
        a=receipt(epoch=1,day="2026-12-19")
        b=receipt("b",2,"2026-12-20",a["checkpoint_sha256"],a["progress"])
        self.assertEqual(choose({"a":"complete","b":"complete"},{"a":a,"b":b},TODAY,allow_initialize=False,max_epochs=60)[0],("a",b))
        bad=dict(b,parent_sha256="0"*64)
        with self.assertRaises(ValueError):
            choose({"a":"complete","b":"complete"},{"a":a,"b":bad},TODAY,allow_initialize=False,max_epochs=60)
        c=receipt("a",3,"2026-12-21",b["checkpoint_sha256"],b["progress"])
        d=receipt("b",4,"2026-12-22",c["checkpoint_sha256"],c["progress"])
        self.assertEqual(choose({"a":"complete","b":"complete"},{"a":c,"b":d},TODAY,allow_initialize=False,max_epochs=60)[1],"dev-plateau")

    def test_build_private_offline_kernel_and_one_dispatch(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"kernel"
            config={"campaign":CAMPAIGN,"slot":"a"}
            meta=build_kernel(path,config,"owner","owner/d",None)
            self.assertEqual(meta["is_private"],"true")
            self.assertEqual(meta["enable_internet"],"false")
            compile((path/"kernel.py").read_text(),"kernel.py","exec")
        pushes=[]
        def cli(*args):
            if args[:2]==("kernels","status"):
                return subprocess.CompletedProcess(args,1,"","404 Client Error: Not Found")
            if args[:2]==("kernels","push"):
                path=Path(args[3])
                pushes.append(json.loads((path/"kernel-metadata.json").read_text()))
                return subprocess.CompletedProcess(args,0,"","")
            raise AssertionError(args)
        self.assertEqual(dispatch("owner","1h","c"*40,60,initialize=True,cli=cli,today=TODAY),"submitted")
        self.assertEqual(len(pushes),1)
        self.assertEqual(pushes[0]["kernel_sources"],[])
        self.assertEqual(dispatch("owner","1h","c"*40,60,initialize=True,dry_run=True,cli=cli,today=TODAY),"dry-run")
        self.assertEqual(len(pushes),1)

    def test_receipt_mismatch(self):
        validate(receipt(),CAMPAIGN,"a")
        with self.assertRaises(ValueError):
            validate(receipt(),CAMPAIGN,"b")


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch training environment")
class WorkerTests(unittest.TestCase):
    def test_two_real_optimizer_slices_with_checkpoint_handoff(self):
        from kaggle_rioplatense_worker import run
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            portable(fixture(root),root/"input"/"dataset","1h","owner")
            cfg={"campaign":CAMPAIGN,"stage":"1h","slot":"a","commit":"c"*40,
                 "date":"2026-12-22","previous":None,"budget_minutes":2,
                 "max_epochs":1,"batch":2,"hidden":32}
            first=run(cfg,root/"input",root/"input"/"previous",device="cpu")
            validate(first,CAMPAIGN,"a")
            second=run(dict(cfg,slot="b",date="2026-12-23",max_epochs=2,previous=first),
                       root/"input",root/"output",device="cpu")
            self.assertEqual(second["epoch"],2)
            self.assertEqual(second["parent_sha256"],first["checkpoint_sha256"])
            self.assertEqual(second["progress"][:-1],first["progress"])
            self.assertEqual({p.name for p in (root/"output").iterdir()},
                             {"training.pt","training-summary.json","dev.json","handoff.json"})


if __name__ == "__main__":
    unittest.main()

