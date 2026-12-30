import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from tinyasr_native import EventState, TinyAsrNative, word_text
from tinyasr_research import timed_gate
from local_streaming_asr import replay, summarize


def event(kind, **kw):
    return {"type":kind, **kw}


def words(*strings):
    return [{"text":s,"start":0,"end":1} for s in strings]


class TinyAsrTests(unittest.TestCase):
    def test_events_commit_partial_replace(self):
        s=EventState()
        updates=s.consume(json.dumps([
            event("partial",open=words("hola"),tail=words("mundo")),
            event("eou",at=1,p=.9),
            event("commit",words=words("hola","mundo")),
            event("partial",open=words("otro"),tail=[]),
            event("commit",words=words("otro")),
        ]))
        self.assertEqual([u.partial for u in updates if u.partial],["hola mundo","otro"])
        self.assertEqual([u.final for u in updates if u.final],["hola mundo","otro"])
        self.assertEqual(s.text,"hola mundo otro")
        self.assertEqual(s.eou_events,1)
        self.assertEqual(s.consume(json.dumps([event("replace",words=words("Hola","mundo"))])),[])
        self.assertEqual(s.text,"Hola mundo")
        self.assertEqual(word_text([{"text":"hola"},{"text":",","join":True}]),"hola,")

    def test_invalid_events_fail_closed(self):
        for payload in (None, "{}", '[{"type":"unknown"}]', '[{"type":"commit","words":[1]}]'):
            with self.subTest(payload=payload):
                with self.assertRaises((RuntimeError, ValueError)):
                    EventState().consume(payload)

    def test_speed_gate_requires_paired_accuracy_and_coverage(self):
        reference={"id":"a","source":"es","text":"hola mundo"}
        rows=[{"sample":reference,"text":"hola mundo","compute_ms":50,"rtf":.1,
               "first_partial_after_clip_ms":-20,"first_final_after_clip_ms":600,
               "all_text_after_clip_ms":650,"final_events":1,"partial_revisions":0}]
        a={"summary":summarize(rows)}
        b={"summary":summarize([{**rows[0],"first_final_after_clip_ms":400,"all_text_after_clip_ms":500}])}
        self.assertTrue(timed_gate(a,b,{"low_pp":-.1})["pass"])
        self.assertFalse(timed_gate(a,b,{"low_pp":-.3})["pass"])
        self.assertFalse(timed_gate(a,a,{"low_pp":0})["pass"])

    @unittest.skipUnless(shutil.which("cc"),"C compiler unavailable")
    def test_ctypes_stream_lifecycle_with_synthetic_c_abi(self):
        # This controlled test fixture verifies binding mechanics, not ASR accuracy.
        source=r'''
#include <stdint.h>
#include <stddef.h>
uint32_t tinyasr_version(void){return 10;}
void* tinyasr_load_file(const char*a,const char*b,void*e,size_t n){return (void*)1;}
void tinyasr_free(void*m){}
uint32_t tinyasr_lang_count(void*m){return 2;}
const char* tinyasr_lang(void*m,uint32_t i){return i ? "es" : "en";}
uint32_t tinyasr_chunk_ms(void*m){return 160;}
void tinyasr_set_threads(void*m,uint32_t n){}
void* tinyasr_session_new(void*m,const char*l,double(*clock)(void),uint32_t beam,int low,void*err,size_t n){
  return clock && clock()>0 && beam==4 ? (void*)2 : 0;
}
const char* tinyasr_session_push(void*s,const float*p,size_t n){
  if(n && p[0]==0) return "[{\"type\":\"partial\",\"open\":[{\"text\":\"hola\"}],\"tail\":[]}]";
  return "[]";
}
const char* tinyasr_session_finish(void*s){return "[{\"type\":\"commit\",\"words\":[{\"text\":\"hola\"}]}]";}
void tinyasr_session_free(void*s){}
'''
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"fake.c").write_text(source)
            subprocess.run(["cc","-shared","-fPIC",str(root/"fake.c"),"-o",str(root/"libfake.so")],check=True)
            models=root/"models"
            models.mkdir()
            (models/"en-es-it-pt.tzf").write_bytes(b"fake")
            (models/"silero_vad.onnx").write_bytes(b"fake")
            engine=TinyAsrNative(root/"libfake.so",models,"es",2,4)
            try:
                result=replay(engine,bytes(3200))
                self.assertEqual(result["text"],"hola")
                self.assertEqual(result["final_events"],1)
                self.assertIsNotNone(result["first_partial_after_clip_ms"])
                with engine.session():
                    with self.assertRaises(RuntimeError):
                        engine.close()
            finally:
                engine.close()
            engine.close()


if __name__=="__main__":
    unittest.main()
