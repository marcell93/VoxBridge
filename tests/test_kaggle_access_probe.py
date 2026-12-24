import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from kaggle_access_probe import inventory, probe, federation_preflight


class AccessProbeTests(unittest.TestCase):
    def test_inventory_requires_owned_refs(self):
        self.assertEqual(inventory('ref,title\nowner/book,Private\n','csv','owner'),['owner/book'])
        self.assertEqual(inventory('[{"ref":"owner/book"}]','json','owner'),['owner/book'])
        self.assertEqual(inventory('Next Page Token = opaque\nref,title\nowner/book,Private\n','csv','owner'),['owner/book'])
        self.assertEqual(inventory('Next Page Token = opaque\n[{"ref":"owner/book"}]','json','owner'),['owner/book'])
        self.assertIsNone(inventory('ref,title\nother/book,Private\n','csv','owner'))
        self.assertIsNone(inventory('403 Permission denied','csv','owner'))

    def test_probe_only_reads(self):
        calls=[]
        def cli(*args):
            calls.append(args)
            if args[1]=='list':
                if '--csv' in args:
                    return subprocess.CompletedProcess(args,0,'ref,title\nowner/book,Private\n','')
                return subprocess.CompletedProcess(args,0,'[{"ref":"owner/book"}]','')
            return subprocess.CompletedProcess(args,0,'owner/book has status "complete"','')
        result=probe('owner',cli=cli)
        self.assertTrue(result['readable_owned_notebook'])
        self.assertNotIn('owner/book',json.dumps(result))
        self.assertTrue(all(c[1] in ('list','status') for c in calls))

    def test_federated_preflight_read_only(self):
        calls=[]
        def cli(*a):
            calls.append(a)
            if a[:2]==("kernels","list"):
                return subprocess.CompletedProcess(a,0,"ref,title\nowner/book,Private","")
            if a[:2]==("kernels","status"):
                if a[2]=="owner/book":
                    return subprocess.CompletedProcess(a,0,'owner/book has status "complete"',"")
                return subprocess.CompletedProcess(a,1,"","403 Forbidden")
            if a[:2]==("datasets","status"):
                return subprocess.CompletedProcess(a,0,"ready","")
            raise AssertionError(a)
        result=federation_preflight("owner","fedavg-kaggle-v1",1,cli)
        self.assertTrue(result["preflight_ready"])
        self.assertTrue(all(a[1] in ("list","status") for a in calls))

    def test_permission_failure_not_absence(self):
        def cli(*args):
            return subprocess.CompletedProcess(args,1,'',"403 Permission 'kernels.get' was denied")
        result=probe('owner','owner/book',cli=cli)
        self.assertFalse(result['readable_owned_notebook'])
        self.assertTrue(result['notebooks'][0]['kernels_get_denied'])
        self.assertFalse(result['inventory'][0]['inventory_verified'])


if __name__=='__main__':
    unittest.main()
