import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from colab_transfer import RuntimeFiles, digest, execute
from colab_runtime_smoke import Refused
from colab_private_store import PrivateStore
from colab_remote_worker import pack_checkpoint, unpack_checkpoint
from colab_remote_training import bundle_name, train, scratch_progress_gate


class Response(io.BytesIO):
    status=200
    def __enter__(self): return self
    def __exit__(self,*a): self.close()


class TestTransfer(unittest.TestCase):
    def setUp(self):
        self.mcp=Mock()
        self.mcp.tool.return_value={"name":"runtimes/owned","connectionInfo":{
            "url":"https://test.googleusercontent.com/base","token":"secret"}}
        self.request=Mock(return_value=Response(b""))
        self.fs=RuntimeFiles(self.mcp,"runtimes/owned",request=self.request,chunk=3)

    def test_chunked_upload(self):
        self.request.side_effect=lambda *a:Response(b"")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"a"
            p.write_bytes(b"abcdefgh")
            rec=self.fs.upload(p,"content/voxbridge-remote/a")
        rows=[json.loads(c.args[2]) for c in self.request.call_args_list]
        self.assertEqual([r["chunk"] for r in rows],[1,2,-1])
        self.assertEqual(b"".join(base64.b64decode(r["content"]) for r in rows),b"abcdefgh")
        self.assertEqual(rec["bytes"],8)
        self.assertEqual(self.request.call_args.args[3]["X-Colab-Runtime-Proxy-Token"],"secret")

    def test_download_verified_and_reject_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"a"
            self.request.return_value=Response(b"abc")
            self.fs.download("content/voxbridge-remote/a",p,size=3,sha256=hashlib.sha256(b"abc").hexdigest())
            self.assertEqual(p.read_bytes(),b"abc")
            p.unlink()
            self.request.return_value=Response(b"bad")
            with self.assertRaises(Refused):
                self.fs.download("content/voxbridge-remote/a",p,size=3,sha256=hashlib.sha256(b"abc").hexdigest())
            self.assertFalse(p.exists())
            self.assertFalse(p.with_suffix(".partial").exists())

    def test_colab_production_proxy_origin(self):
        self.mcp.tool.return_value["connectionInfo"]["url"]="https://runtime.us-east1-0.prod.colab.dev"
        fs=RuntimeFiles(self.mcp,"runtimes/owned",request=self.request)
        self.assertEqual(fs.base,"https://runtime.us-east1-0.prod.colab.dev")
        self.mcp.tool.return_value["connectionInfo"]["url"]="https://runtime.prod.r.colab.dev"
        self.assertEqual(RuntimeFiles(self.mcp,"runtimes/owned",request=self.request).base,"https://runtime.prod.r.colab.dev")

    def test_untrusted_origin_path(self):
        for url in ("https://google.com.evil.example","https://prod.colab.dev.evil.example","http://google.com","https://user@google.com","https://google.com/?x=1"):
            self.mcp.tool.return_value["connectionInfo"]["url"]=url
            with self.assertRaises(Refused):
                RuntimeFiles(self.mcp,"runtimes/owned",request=self.request)
        with self.assertRaises(Refused):
            self.fs.mkdir("content/voxbridge-remote/../other")
        self.request.assert_not_called()

    def test_execute_identity(self):
        def reply(method,args,timeout):
            return {"executionId":args["executionId"],"session":args["session"],
                    "stdout":'VOXBRIDGE_REMOTE:{"ok":true}'}
        self.mcp.tool.side_effect=reply
        self.assertEqual(execute(self.mcp,"runtimes/owned","pass"),{"ok":True})
        self.mcp.tool.side_effect=None
        self.mcp.tool.return_value={"executionId":"wrong","session":"wrong"}
        with self.assertRaises(Refused):
            execute(self.mcp,"runtimes/owned","pass")


class TestStoreAndHandoff(unittest.TestCase):
    def test_shared_folder_rejected(self):
        service=Mock()
        service.files().get().execute.return_value={"id":"folder123456","ownedByMe":True,
            "mimeType":"application/vnd.google-apps.folder"}
        service.permissions().list().execute.return_value={"permissions":[{"type":"anyone","role":"reader"}]}
        with self.assertRaises(ValueError): PrivateStore(service,"folder123456")

    def test_private_folder_no_ambiguous_names(self):
        service=Mock()
        service.files().get().execute.return_value={"id":"folder123456","ownedByMe":True,
            "mimeType":"application/vnd.google-apps.folder"}
        service.permissions().list().execute.return_value={"permissions":[{"type":"user","role":"owner"}]}
        store=PrivateStore(service,"folder123456")
        service.files().list().execute.return_value={"files":[{},{}]}
        with self.assertRaises(ValueError): store.find("test.zip")

    def test_resume_lineage_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"source";source.mkdir()
            (source/"training.pt").write_bytes(b"fake checkpoint, no model")
            (source/"training-summary.json").write_text(json.dumps({
                "epoch":1,"checkpoint_sha256":digest(source/"training.pt")}))
            meta={"model":"scratch","stage":"1h","sequence":1,"campaign":"test",
                  "input_sha256":"a"*64,"not_a_deployment_approval":True}
            archive=root/"result.zip"
            pack_checkpoint(source,archive,meta)
            rec=unpack_checkpoint(archive,root/"verified",meta)
            self.assertEqual(rec["sequence"],1)
            with self.assertRaises(ValueError):
                unpack_checkpoint(archive,root/"wrong",{"sequence":2})
            (source/"training.pt").write_bytes(b"changed")
            from colab_remote_worker import make_zip
            make_zip(source,root/"tampered.zip")
            with self.assertRaises(ValueError):
                unpack_checkpoint(root/"tampered.zip",root/"bad",meta)

    def test_no_real_training_without_guards(self):
        store=Mock()
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(Refused): train(store,Mock(),Path("."))
        store.find.assert_not_called()
        args=Mock(device="t4")
        with patch.dict(os.environ,{"COLAB_FREE_CONFIRMED":"true","COLAB_REAL_TRAINING_CONFIRMED":"true"},clear=True):
            with self.assertRaises(Refused): train(store,args,Path("."))
        store.find.assert_not_called()

    def test_scratch_plateau_blocks_new_runtime(self):
        import zipfile
        from types import SimpleNamespace
        args=SimpleNamespace(stage="1h",campaign="v2",sequence=5)
        store=Mock()
        def get(name,path):
            seq=int(name.split("-")[-1].split(".")[0])
            rec={"model":"scratch","stage":"1h","campaign":"v2","sequence":seq,
                 "input_sha256":"i","dev_sha256":"d",
                 "comparison":{"candidate":{"wer_pct":100.0,"errors":0,"n":5,"nonempty":0}}}
            with zipfile.ZipFile(path,"w") as z: z.writestr("summary.json",json.dumps(rec))
        store.get.side_effect=get
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(Refused,"plateau"):
                scratch_progress_gate(store,args,Path(tmp),"i","d")
        self.assertEqual(store.get.call_count,4)

    def test_names_no_overwrite_or_path_traversal(self):
        self.assertEqual(bundle_name("scratch","1h","v2",1),"checkpoint-scratch-1h-v2-001.zip")
        with self.assertRaises(ValueError): bundle_name("scratch","1h","../v2",1)


if __name__=="__main__": unittest.main()
