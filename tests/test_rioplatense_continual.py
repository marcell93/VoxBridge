import csv
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_rioplatense import write_wav
from prepare_rioplatense_continual import prepare, private_rows, aligned_pcm, mix
from rioplatense_drive import resolve_drive_root, verified_copy, sha
from draft_rioplatense_segments import draft_records
from rioplatense_release import propose_version
from train_rioplatense import stage_fingerprint, read_jsonl


class DriveTests(unittest.TestCase):
    def test_shortcut_resolution_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=root/"VoxBridge"; b=root/"VoxBridge (1)"
            for path in (a,b):
                (path/"datasets").mkdir(parents=True)
            (b/"experiments"/"run").mkdir(parents=True)
            (b/"experiments"/"run"/"input-data.json").write_text("{}")
            self.assertEqual(resolve_drive_root(root,experiment="run"),b)
            self.assertEqual(resolve_drive_root(root,"VoxBridge"),a)
            self.assertRaisesRegex(ValueError,"Multiple",resolve_drive_root,root)
            with self.assertRaisesRegex(ValueError,"single folder"):
                resolve_drive_root(root,"../outside")
            src=a/"datasets"/"archive"; src.write_bytes(b"correct")
            dest=root/"cache"; dest.write_bytes(b"preexisting")
            with self.assertRaisesRegex(ValueError,"Checksum"):
                verified_copy(src,dest,hashlib.sha256(b"bad").hexdigest())
            self.assertEqual(dest.read_bytes(),b"preexisting")
            verified_copy(src,dest,sha(src))
            self.assertEqual(dest.read_bytes(),b"correct")
            self.assertEqual(src.read_bytes(),b"correct")


class ContinualDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.base=self.root/"base"
        self.base.mkdir()
        (self.base/"wav").mkdir()
        self.partition={}
        fields=["audio","text","language","speaker","session","split","license","samples"]
        items=[]
        for i,split in enumerate(("train","dev","test"),1):
            pcm=struct.pack("<h",i)*8000
            path=self.base/"wav"/(hashlib.sha256(pcm).hexdigest()+".wav")
            write_wav(path,pcm)
            row={"audio":str(path),"text":f"original {split}","speaker":f"cv-{split}",
                 "session":f"cv-{split}","samples":8000,"split":split,"language":"es","license":"CC0-1.0"}
            items.append(row); self.partition[split]={"sha256":stage_fingerprint([row]),"clips":1,"samples":8000}
        with (self.base/"validated.tsv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields,delimiter="\t");w.writeheader();w.writerows(items)
        (self.base/"data-report.json").write_text(json.dumps({"splits":self.partition,
             "stages":{"full":self.partition["train"]},"benchmark_manifest_sha256":"reserved"}))
        self.manifest=self.root/"sources.jsonl"

    def row(self, i, split):
        media=self.root/f"media-{i}.wav"
        write_wav(media,struct.pack("<h",i+10)*16000)
        return {"audio":media.name,"audio_sha256":sha(media),"source_id":f"src-{i}",
                "speaker":f"spk-{i}","session":f"session-{i}","split":split,
                "start_ms":0,"end_ms":1000,"text":f"conversación {i}","license":"authorized",
                "permission_reference":"private record","rights_confirmed":True,"transcript_verified":True}

    def write(self,rows):
        self.manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))

    def decode(self,path,start,end):
        import wave
        with wave.open(str(path),"rb") as f: return f.readframes(f.getnframes())

    def test_prepare_mixes_replay_and_keeps_holdouts(self):
        a,b,c=[self.row(i,s) for i,s in [(1,"train"),(2,"dev"),(3,"test")]]
        overlap=dict(a,split="train",speaker=b["speaker"],source_id="other",text="overlap")
        duplicate=dict(a,source_id="another",text="different transcript")
        self.write([a,b,c,overlap,duplicate])
        out=self.root/"snapshot"
        with patch("prepare_rioplatense_continual.read_reserved",return_value=(None,"reserved",set(),set())):
            report=prepare(self.base,self.root/"bench",self.manifest,out,self.root/"cache",
                           min_train_seconds=1,min_dev=1,min_test=1,decoder=self.decode)
        self.assertEqual(report["continual"]["selected_train"]["clips"],1)
        self.assertEqual(report["stages"]["full"]["clips"],2)
        self.assertEqual(report["splits"]["dev"]["sha256"],self.partition["dev"]["sha256"])
        self.assertEqual(stage_fingerprint(read_jsonl(out/"manifests/test.jsonl")),self.partition["test"]["sha256"])
        self.assertEqual(len(read_jsonl(out/"manifests/continual-test.jsonl")),1)
        self.assertEqual(report["discarded_continual"]["train:source-speaker-session-overlap"],1)
        self.assertEqual(report["discarded_continual"]["train:overlapping-time-range"],1)
        self.assertNotIn("private record",json.dumps(report))

    def test_unreviewed_or_missing_permissions_fail_before_training(self):
        a=self.row(1,"train"); a["transcript_verified"]=False
        self.write([a])
        with self.assertRaisesRegex(ValueError,"verified transcript"):
            private_rows(self.manifest)
        a["transcript_verified"]=True; a["rights_confirmed"]=False
        self.write([a])
        with self.assertRaisesRegex(ValueError,"rights"):
            private_rows(self.manifest)
        a["rights_confirmed"]=True; a["audio"]="../escape.wav"
        self.write([a])
        with self.assertRaisesRegex(ValueError,"within"):
            private_rows(self.manifest)

    def test_drafts_remain_unreviewed(self):
        a=self.row(1,"train")
        media=self.root/a["audio"]
        good=SimpleNamespace(start=0,end=1,text="hola, ¿todo bien?",avg_logprob=-.1,no_speech_prob=.01,compression_ratio=1.)
        poor=SimpleNamespace(start=1,end=2,text="ruido",avg_logprob=-3,no_speech_prob=.9,compression_ratio=1.)
        records=list(draft_records([good,poor],media,a["audio"],"source","authorized","license","train"))
        self.assertEqual(len(records),1)
        self.assertFalse(records[0]["transcript_verified"])
        self.assertEqual(records[0]["speaker"],"")

    @unittest.skipUnless(shutil.which("ffmpeg"),"ffmpeg unavailable")
    def test_real_ffmpeg_cut(self):
        a=self.row(1,"train")
        pcm=aligned_pcm(self.root/a["audio"],100,900)
        self.assertEqual(len(pcm),int(.8*16000)*2)

    def test_replay_mix_includes_every_record(self):
        old=[{"samples":8000,"id":"old1"},{"samples":12000,"id":"old2"}]
        new=[{"samples":8000,"id":"new1"}]
        self.assertEqual({x["id"] for x in mix(old,new)},{"old1","old2","new1"})


class ReleaseTests(unittest.TestCase):
    def test_version_increments_only_on_full_gate(self):
        passed={"eligible_for_further_testing":True}
        checks={tag:passed for tag in ("dev","cv-test","matched-es","matched-es-paced")}
        p=propose_version(3,"small",{"encoder.ort":"hash"},checks)
        self.assertEqual(p["version"],4)
        self.assertFalse(p["automatic_push"])
        self.assertTrue(p["requires_windows_end_to_end_validation"])
        self.assertIsNone(propose_version(3,"small",{"encoder.ort":"hash"},
                          dict(checks,**{"matched-es-paced":{"eligible_for_further_testing":False}})))
        del checks["cv-test"]
        with self.assertRaisesRegex(ValueError,"Missing independent"):
            propose_version(0,"small",{"encoder.ort":"hash"},checks)


if __name__=="__main__":
    unittest.main()
