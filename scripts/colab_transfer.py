"""Documented Colab Jupyter HTTP file transport; no data via MCP text output."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import re
import tempfile
import urllib.parse
import uuid

from colab_runtime_smoke import Refused, fetch

CHUNK = 8 * 1024 * 1024  # documented limit is 50 MB per piece
MAX_FILE = 3 * 1024**3
SHA = re.compile(r"[0-9a-f]{64}")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class RuntimeFiles:
    def __init__(self, mcp, name, *, request=fetch, chunk=CHUNK):
        response = mcp.tool("get_runtime", {"name": name})
        info = response.get("connectionInfo", {})
        if response.get("name") != name or not isinstance(info, dict):
            raise Refused("Runtime proxy identity mismatch")
        url, token = info.get("url"), info.get("token")
        if not isinstance(url, str) or not isinstance(token, str) or not token:
            raise Refused("Missing runtime proxy credentials")
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or ""
        # Never send a proxy credential to an arbitrary origin or redirect.
        if (parsed.scheme != "https" or parsed.username or parsed.password or
                parsed.query or parsed.fragment or parsed.port not in (None, 443) or
                not any(host == h or host.endswith("." + h)
                        for h in ("google.com", "googleapis.com", "googleusercontent.com", "prod.colab.dev", "prod.r.colab.dev"))):
            raise Refused("Unrecognized runtime proxy origin (https=%s, standard-port=%s, userinfo=%s, query=%s, fragment=%s)" % (parsed.scheme == "https", parsed.port in (None, 443), bool(parsed.username or parsed.password), bool(parsed.query), bool(parsed.fragment)))
        if not 1 <= chunk <= CHUNK:
            raise ValueError("Invalid transfer chunk size")
        self.base, self.chunk, self.request = url.rstrip("/"), chunk, request
        self.headers = {"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"}

    def url(self, prefix, path):
        if not re.fullmatch(r"content/voxbridge-remote(?:/[A-Za-z0-9_.-]+)*", path) or any(
                part in (".", "..") for part in path.split("/")):
            raise Refused("Path outside dedicated runtime workspace")
        return self.base + prefix + urllib.parse.quote(path, safe="/")

    def put(self, path, payload):
        data = json.dumps(payload, separators=(",", ":")).encode()
        with self.request("PUT", self.url("/api/contents/", path), data, self.headers, 120) as r:
            if r.status not in (200, 201):
                raise Refused("Remote file upload refused")

    def mkdir(self, path):
        self.put(path, {"type": "directory"})

    def upload(self, source, target):
        source = Path(source)
        size = source.stat().st_size
        if not 0 < size <= MAX_FILE:
            raise Refused("Invalid upload size")
        with source.open("rb") as f:
            offset, number = 0, 1
            while offset < size:
                piece = f.read(self.chunk)
                if not piece:
                    raise Refused("Source file changed during upload")
                offset += len(piece)
                payload = {"type": "file", "format": "base64",
                           "content": base64.b64encode(piece).decode("ascii")}
                if size > self.chunk:
                    payload["chunk"] = -1 if offset == size else number
                self.put(target, payload)
                number += 1
            if f.read(1):
                raise Refused("Source grew during upload")
        return {"bytes": size, "sha256": digest(source)}

    def download(self, source, destination, *, size, sha256):
        destination = Path(destination)
        if not 0 < size <= MAX_FILE or not SHA.fullmatch(sha256) or destination.exists():
            raise Refused("Invalid expected download identity or destination")
        tmp = destination.with_suffix(destination.suffix + ".partial")
        h, total = hashlib.sha256(), 0
        try:
            with self.request("GET", self.url("/files/", source), None, self.headers, 120) as r, tmp.open("xb") as out:
                if r.status != 200:
                    raise Refused("Remote file download refused")
                while True:
                    block = r.read(1024 * 1024)
                    if not block:
                        break
                    total += len(block)
                    if total > size:
                        raise Refused("Remote file exceeds expected size")
                    h.update(block)
                    out.write(block)
            if total != size or h.hexdigest() != sha256:
                raise Refused("Remote file checksum mismatch")
            tmp.rename(destination)
        finally:
            tmp.unlink(missing_ok=True)
        return {"bytes": total, "sha256": sha256}


def execute(mcp, runtime, code, *, session="voxbridge-remote", timeout=90):
    execution = str(uuid.uuid4())
    target = runtime + "/sessions/" + session
    result = mcp.tool("execute_code", {"session": target, "executionId": execution, "code": code}, timeout=timeout)
    if (result.get("executionError") or result.get("outputTruncated") or
            result.get("executionId") != execution or result.get("session") != target):
        raise Refused("Remote execution did not complete cleanly")
    rows = [line.removeprefix("VOXBRIDGE_REMOTE:") for line in result.get("stdout", "").splitlines()
            if line.startswith("VOXBRIDGE_REMOTE:")]
    if len(rows) != 1:
        raise Refused("Expected exactly one remote result")
    report = json.loads(rows[0])
    if not isinstance(report, dict):
        raise Refused("Malformed remote result")
    return report


def transfer_smoke(mcp, runtime, mode):
    """Two distinct kernel sessions, runner-side bytes, synthetic torch checkpoint."""
    if mode != "cpu":
        raise Refused("Transfer smoke is CPU-only")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "fixture.bin"
        # Trigger multiple chunks including last chunk; deterministic non-secret data.
        source.write_bytes(bytes(range(256)) * 8193)
        fs = RuntimeFiles(mcp, runtime, chunk=1024 * 1024)
        remote = "content/voxbridge-remote"
        fs.mkdir(remote)
        info = fs.upload(source, remote + "/fixture.bin")
        code = f"""
import hashlib, json, torch
from pathlib import Path
p = Path('/{remote}')
assert hashlib.sha256((p/'fixture.bin').read_bytes()).hexdigest() == {info['sha256']!r}
torch.manual_seed(17)
m = torch.nn.Linear(2,1)
opt = torch.optim.SGD(m.parameters(),lr=0.03)
x = torch.tensor([[1.,2.],[2.,1.]])
y = torch.tensor([[1.],[2.]])
loss = torch.nn.functional.mse_loss(m(x),y)
opt.zero_grad(); loss.backward(); opt.step()
torch.save({{'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':1}},p/'training.pt')
q=p/'training.pt'
print('VOXBRIDGE_REMOTE:'+json.dumps({{'bytes':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()}}))
"""
        receipt = execute(mcp, runtime, code)
        local = root / "training.pt"
        fs.download(remote + "/training.pt", local, size=receipt["bytes"], sha256=receipt["sha256"])
        back = fs.upload(local, remote + "/recovered.pt")
        check = execute(mcp, runtime, f"""
import hashlib,json,torch
from pathlib import Path
q=Path('/{remote}/recovered.pt')
assert hashlib.sha256(q.read_bytes()).hexdigest() == {back['sha256']!r}
s=torch.load(q,map_location='cpu',weights_only=True)
m=torch.nn.Linear(2,1)
m.load_state_dict(s['model'])
opt=torch.optim.SGD(m.parameters(),lr=0.03)
opt.load_state_dict(s['optimizer'])
assert s['epoch']==1
print('VOXBRIDGE_REMOTE:'+json.dumps({{'resume':True,'epoch':s['epoch']}}))
""", session="voxbridge-reload")
        if check != {"resume": True, "epoch": 1}:
            raise Refused("Checkpoint did not reload")
        return {"input_bytes": info["bytes"], "checkpoint_bytes": receipt["bytes"],
                "chunked_upload": True, "verified_download": True,
                "different_kernel_reload": True, "synthetic_only": True}
