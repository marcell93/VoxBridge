"""Owner-triggered, bounded Colab lifecycle smoke; no private training data."""
import argparse
import json
import math
import os
import re
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

SCOPE = "https://www.googleapis.com/auth/colaboratory"
ROOT = "https://colaboratory.googleapis.com"
BASE = ROOT + "/v1beta/"
MCP = ROOT + "/mcp"
TOKEN = "https://oauth2.googleapis.com/token"
FREE = "SUBSCRIPTION_TIER_FREE"
SPEC = {
    "cpu": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
    "t4": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
}
MAX_BODY = 2 * 1024 * 1024


class Refused(RuntimeError):
    """An expected failure with a fixed, non-secret diagnostic."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect())


def fetch(method, url, body=None, headers=None, timeout=30):
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    return OPENER.open(req, timeout=timeout)


def json_body(response):
    raw = response.read(MAX_BODY + 1)
    if len(raw) > MAX_BODY:
        raise Refused("Oversized API response")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise Refused("Unexpected API response")
    return data


def authorize(client, output):
    from google_auth_oauthlib.flow import InstalledAppFlow
    flow = InstalledAppFlow.from_client_secrets_file(str(client), [SCOPE])
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    if not creds.refresh_token or set(creds.granted_scopes or creds.scopes or []) != {SCOPE}:
        raise Refused("Missing refresh token or unexpected authorization scope")
    data = {"client_id": creds.client_id, "client_secret": creds.client_secret,
            "refresh_token": creds.refresh_token}
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(data, file)
    print("Private execution credential generated. Never commit it.")


def refresh(credentials):
    keys = ("client_id", "client_secret", "refresh_token")
    if not isinstance(credentials, dict) or not all(
        isinstance(credentials.get(k), str) and credentials[k] for k in keys
    ):
        raise Refused("Missing OAuth execution credentials")
    body = urllib.parse.urlencode({**{k: credentials[k] for k in keys},
                                  "grant_type": "refresh_token", "scope": SCOPE}).encode()
    with fetch("POST", TOKEN, body, {"Content-Type": "application/x-www-form-urlencoded"}) as r:
        response = json_body(r)
    if response.get("scope") != SCOPE:
        raise Refused("Token scope was not exactly Colab execution")
    token = response.get("access_token")
    if not isinstance(token, str) or not token:
        raise Refused("Missing access token")
    return token


class Api:
    def __init__(self, token):
        self.headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json",
                        "Accept": "application/json"}

    def call(self, method, relative, payload=None, timeout=30):
        body = json.dumps(payload).encode() if payload is not None else None
        with fetch(method, BASE + relative, body, self.headers, timeout) as r:
            return json_body(r)

    def runtimes(self):
        result = self.call("GET", "runtimes")
        rows = result.get("runtimes", [])
        if not isinstance(rows, list) or result.get("nextPageToken"):
            raise Refused("Runtime inventory incomplete")
        if any(not isinstance(x, dict) or not isinstance(x.get("name"), str) for x in rows):
            raise Refused("Invalid runtime inventory")
        return rows

    def eligible(self):
        result = self.call("GET", "runtimespecs")
        rows = result.get("runtimeSpecs")
        if not isinstance(rows, list):
            raise Refused("Runtime eligibility missing")
        return [r.get("key") for r in rows if r.get("eligible") is True]

    def create(self, name, spec):
        query = urllib.parse.urlencode({"runtimeId": name.removeprefix("runtimes/"),
                                        "requestId": str(uuid.uuid4())})
        return self.call("POST", "runtimes?" + query, {"runtimeSpec": spec})

    def wait(self, op, seconds=180):
        deadline = time.monotonic() + seconds
        while True:
            if op.get("done") is True:
                if op.get("error"):
                    # Avoid leaking server error details; surface status code only.
                    code = op["error"].get("code")
                    raise Refused(f"Runtime creation refused (operation code {code if isinstance(code, int) else 'unknown'})")
                if not isinstance(op.get("response"), dict):
                    raise Refused("Missing completed runtime response")
                return op["response"]
            name = op.get("name", "")
            if not re.fullmatch(r"operations/[A-Za-z0-9._~/-]+", name) or ".." in name:
                raise Refused("Unrecognized operation name")
            if time.monotonic() >= deadline:
                raise Refused("Runtime creation timed out; no replacement requested")
            time.sleep(5)
            op = self.call("GET", name, timeout=15)

    def get(self, name):
        return self.call("GET", name)

    def delete(self, name):
        # Only the caller's generated ID, not arbitrary user runtimes.
        return self.call("DELETE", name + "?allowMissing=true")


def response_message(response, rpc_id):
    """Read a documented JSON or streamable HTTP SSE response without logging it."""
    ctype = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
    if ctype == "application/json":
        message = json_body(response)
        if message.get("id") != rpc_id:
            raise Refused("MCP response ID mismatch")
        return message
    if ctype != "text/event-stream":
        raise Refused("Unsupported MCP response format")
    pieces, total = [], 0
    while True:
        line = response.readline(MAX_BODY + 1)
        if not line:
            raise Refused("MCP stream closed before final response")
        total += len(line)
        if total > MAX_BODY:
            raise Refused("Oversized MCP stream")
        if line.startswith(b"data:"):
            pieces.append(line[5:].lstrip().rstrip(b"\r\n"))
        elif not line.strip() and pieces:
            message = json.loads(b"\n".join(pieces))
            pieces = []
            if isinstance(message, dict) and message.get("id") == rpc_id:
                return message


class Mcp:
    def __init__(self, token):
        self.headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream"}
        self.number = 0

    def rpc(self, method, params, *, notification=False, timeout=30):
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            self.number += 1
            message["id"] = self.number
        with fetch("POST", MCP, json.dumps(message).encode(), self.headers, timeout) as response:
            session = response.headers.get("Mcp-Session-Id")
            if session:
                self.headers["Mcp-Session-Id"] = session
            if notification:
                if response.status not in (200, 202, 204):
                    raise Refused("MCP initialization notification rejected")
                return None
            result = response_message(response, self.number)
        if result.get("error") or not isinstance(result.get("result"), dict):
            raise Refused("MCP request rejected")
        return result["result"]

    def connect(self):
        result = self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                         "clientInfo": {"name": "VoxBridge-colab-smoke", "version": "1.0"}})
        version = result.get("protocolVersion")
        if version not in ("2025-03-26", "2025-06-18", "2025-11-25"):
            raise Refused("Unsupported MCP protocol")
        self.headers["MCP-Protocol-Version"] = version
        self.rpc("notifications/initialized", {}, notification=True)

    def tool(self, name, arguments, timeout=30):
        if name not in ("get_subscription", "execute_code", "get_runtime"):
            raise Refused("Tool not allowlisted")
        result = self.rpc("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        if result.get("isError"):
            raise Refused("Colab MCP tool refused")
        data = result.get("structuredContent", result.get("structured_content"))
        if not isinstance(data, dict):
            # Some MCP servers encode structured responses in a single text block.
            contents = result.get("content", [])
            if len(contents) == 1 and contents[0].get("type") == "text":
                data = json.loads(contents[0]["text"])
        if not isinstance(data, dict):
            raise Refused("Missing structured MCP result")
        return data


def preflight(api, mcp, mode):
    plan = mcp.tool("get_subscription", {})
    tier = plan.get("tier")
    if tier != FREE:
        raise Refused("Free subscription could not be confirmed")
    eligible = api.eligible()
    active = api.runtimes()
    result = {"subscription": FREE, "cpu_eligible": SPEC["cpu"] in eligible,
              "t4_eligible": SPEC["t4"] in eligible, "active_runtime_count": len(active)}
    if mode != "check":
        if active:
            raise Refused("Existing Colab runtime(s) detected; disconnect manually before a smoke")
        if SPEC[mode] not in eligible:
            raise Refused("Requested free-plan candidate not eligible")
    return result


def smoke_code(mode, nonce):
    device = "cuda" if mode == "t4" else "cpu"
    # Fixed, tiny synthetic optimizer+checkpoint roundtrip. No remote private data.
    return f"""import io, json, time
import torch
torch.manual_seed(17)
device = {device!r}
if device == 'cuda':
    assert torch.cuda.is_available()
    assert 'T4' in torch.cuda.get_device_name(0)
started = time.monotonic()
x = torch.tensor([[1.,2.],[2.,1.],[3.,4.],[4.,3.]], device=device)
y = x @ torch.tensor([[0.3],[0.7]], device=device)
model = torch.nn.Linear(2, 1, bias=False).to(device)
opt = torch.optim.SGD(model.parameters(), lr=0.02)
initial = float(torch.nn.functional.mse_loss(model(x), y).item())
for _ in range(8):
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step()
final = float(torch.nn.functional.mse_loss(model(x), y).item())
assert final < initial
buf = io.BytesIO()
torch.save(model.state_dict(), buf)
buf.seek(0)
copy = torch.nn.Linear(2, 1, bias=False).to(device)
copy.load_state_dict(torch.load(buf, weights_only=True, map_location=device))
assert torch.equal(copy(x), model(x))
if device == 'cuda':
    torch.cuda.synchronize()
print('VOXBRIDGE_SMOKE:' + json.dumps({{'nonce': {nonce!r}, 'device': device,
      'hardware': torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU',
      'steps': 8, 'initial_loss': initial, 'final_loss': final,
      'checkpoint_roundtrip': True, 'seconds': time.monotonic() - started}}))
"""


def validate_result(data, mode, nonce, execution, session):
    if (data.get("executionError") or data.get("outputTruncated") or
            data.get("executionId") != execution or data.get("session") != session):
        raise Refused("Remote execution failed or did not match this session")
    lines = [line.removeprefix("VOXBRIDGE_SMOKE:") for line in data.get("stdout", "").splitlines()
             if line.startswith("VOXBRIDGE_SMOKE:")]
    if len(lines) != 1:
        raise Refused("Expected exactly one smoke report")
    p = json.loads(lines[0])
    expected = "cuda" if mode == "t4" else "cpu"
    if (p.get("nonce") != nonce or p.get("device") != expected or
            p.get("steps") != 8 or p.get("checkpoint_roundtrip") is not True or
            (mode == "t4" and "T4" not in p.get("hardware", ""))):
        raise Refused("Training/checkpoint/device proof invalid")
    for key in ("initial_loss", "final_loss", "seconds"):
        value = p.get(key)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise Refused("Invalid numerical result")
    if p["final_loss"] >= p["initial_loss"]:
        raise Refused("Training loss did not improve")
    return {"device": expected, "hardware": "T4" if mode == "t4" else "CPU",
            **{key: p[key] for key in ("steps", "initial_loss", "final_loss", "checkpoint_roundtrip", "seconds")}}


def run(api, mcp, mode, confirmed, *, task=None):
    if mode not in ("check", "cpu", "t4"):
        raise Refused("Unknown mode")
    if mode != "check" and not confirmed:
        raise Refused("Owner must confirm no paid plan, units or project billing")
    report = preflight(api, mcp, mode)
    if mode == "check":
        if task is not None:
            raise Refused("Check mode cannot execute a task")
        return report
    # Fresh unpredictable name prevents collisions with an existing user VM.
    name = "runtimes/voxbridge-smoke-" + uuid.uuid4().hex
    print("Smoke runtime ID (for manual cleanup if interrupted): " + name, flush=True)
    attempted, confirmed_created = False, False
    try:
        attempted = True
        operation = api.create(name, SPEC[mode])
        created = api.wait(operation)
        if created.get("name") != name:
            raise Refused("Created runtime ID mismatch")
        confirmed_created = True
        current = api.get(name)
        if current.get("name") != name or current.get("runtimeSpec") != SPEC[mode]:
            raise Refused("Unexpected runtime specification")
        if task is not None:
            report["task"] = task(mcp, name, mode)
        else:
            nonce, execution = uuid.uuid4().hex, str(uuid.uuid4())
            session = name + "/sessions/voxbridge-smoke"
            data = mcp.tool("execute_code", {"session": session, "executionId": execution,
                                             "code": smoke_code(mode, nonce)}, timeout=90)
            report["smoke"] = validate_result(data, mode, nonce, execution, session)
    finally:
        if attempted:
            # A rejected/ambiguous create may still allocate. Only delete the exact
            # unpredictable name we attempted, never an inventoried user runtime.
            if not confirmed_created:
                try:
                    current = api.get(name)
                    confirmed_created = current.get("name") == name
                except Exception:
                    print("Creation outcome uncertain; check this smoke ID in Colab before trying again.", file=sys.stderr)
            if confirmed_created:
                try:
                    api.delete(name)
                    report["cleanup"] = "delete-confirmed"
                    print("Smoke runtime deletion confirmed.", flush=True)
                except Exception:
                    raise Refused("Runtime deletion not confirmed; disconnect only the printed smoke runtime manually") from None
            else:
                print("No cleanup confirmation; do not automatically retry creation.", file=sys.stderr)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    auth = sub.add_parser("authorize")
    auth.add_argument("--client", type=Path, required=True)
    auth.add_argument("--output", type=Path, required=True)
    live = sub.add_parser("run")
    live.add_argument("--mode", choices=("check", "cpu", "t4"), default="check")
    args = parser.parse_args()
    try:
        if args.command == "authorize":
            authorize(args.client, args.output)
            return 0
        raw = os.environ.get("COLAB_EXEC_OAUTH_JSON")
        if not raw:
            raise Refused("COLAB_EXEC_OAUTH_JSON is not configured")
        confirmed = os.environ.get("COLAB_FREE_CONFIRMED") == "true"
        if args.mode != "check" and not confirmed:
            raise Refused("Owner free-only confirmation is missing")
        token = refresh(json.loads(raw))
        mcp = Mcp(token)
        mcp.connect()
        report = run(Api(token), mcp, args.mode, confirmed)
        print(json.dumps(report, indent=2))
        return 0
    except Refused as exc:
        print(str(exc), file=sys.stderr)
    except urllib.error.HTTPError as exc:
        print(f"Colab API HTTP {exc.code}; no automatic retries. Check quota, authorization and MCP availability.", file=sys.stderr)
    except Exception as exc:
        print(f"Colab smoke failed ({type(exc).__name__}); no automatic retries.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    # Give finally a chance on CI cancellation; a hard kill can still interrupt cleanup.
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())

