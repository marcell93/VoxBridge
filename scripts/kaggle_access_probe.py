"""Read-only Kaggle credential/owned notebook discovery. No notebook mutations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re

from kaggle_rioplatense_dispatch import command, owned_inventory, typed_owned_inventory, status

REF = re.compile(r"[a-z0-9][a-z0-9_-]{1,63}/[a-z0-9][a-z0-9_-]{0,127}", re.I)


def normalize(value):
    if not isinstance(value, str):
        return None
    value = re.sub(r"^https://(?:www\.)?kaggle\.com/code/", "", value.strip()).rstrip("/")
    return value if REF.fullmatch(value) else None


def strip_pagination(output):
    """Kaggle CLI prints a pagination token before CSV/JSON. Never log it."""
    lines = output.splitlines()
    if lines and lines[0].startswith("Next Page Token = "):
        token = lines.pop(0).split(" = ", 1)[1].strip()
        if not token or len(token) > 4096 or any(c.isspace() for c in token):
            raise ValueError("Malformed page token")
        return "\n".join(lines).strip(), token
    return output.strip(), None


def inventory(output, fmt, owner):
    """Find only exact owned refs; don't trust a successful exit as full inventory."""
    try:
        output, _ = strip_pagination(output)
    except ValueError:
        return None
    if output.lower() == "not found":
        return []
    if fmt == "json":
        try:
            rows = json.loads(output)
        except ValueError:
            return None
        if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
            return None
        values = [r.get("ref") or r.get("kernelRef") for r in rows]
    else:
        rows = list(csv.reader(io.StringIO(output)))
        if not rows or not rows[0] or rows[0][0].strip().lower() != "ref":
            return None
        values = [r[0] for r in rows[1:] if r]
    refs = [normalize(v) for v in values]
    if any(not r or not r.lower().startswith(owner.lower()+"/") for r in refs):
        return None
    return sorted(set(refs))


def classify(result):
    raw = result.stdout+"\n"+result.stderr
    return {"exit":result.returncode,
            "http_codes":sorted(set(re.findall(r"\b(?:400|401|403|404|409|429|500|502|503)\b",raw))),
            "permission_denied":bool(re.search(r"permission.{0,120}denied|forbidden",raw,re.I)),
            "kernels_get_denied":bool(re.search(r"kernels\.get.{0,80}denied",raw,re.I)),
            "argument_error":bool(re.search(r"unrecognized arguments|invalid choice|usage:",raw,re.I)),
            "stdout_lines":len(result.stdout.splitlines()),"stderr_lines":len(result.stderr.splitlines())}


def probe(owner, target=None, cli=command):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}",owner):
        raise ValueError("Invalid Kaggle owner")
    if target and (not normalize(target) or not target.startswith(owner+"/")):
        raise ValueError("Expected owner-only notebook handle")
    owned=set()
    reports=[]
    # Try read-only supported CSV and JSON representations. Do not infer absence
    # from failed/malformed responses. No notebook names/content in public logs.
    for fmt, flags in (("csv",["--csv"]),("json",["--format","json"])):
        result=cli("kernels","list","--mine","--page-size",100,"-p",1,*flags)
        refs=inventory(result.stdout,fmt,owner) if result.returncode==0 else None
        # Read-only diagnostic can check candidate handles found in a successful
        # response, but never treats the result as complete inventory or absence.
        # Report only schema markers and counts; no notebook names, IDs or titles.
        raw = result.stdout if result.returncode == 0 else ""
        candidates=set(re.findall(r"(?<![a-zA-Z0-9_-])"+re.escape(owner)+r"/[a-zA-Z0-9][a-zA-Z0-9_-]*",raw))
        lines=raw.splitlines()
        schema={"pagination_line":any("Next Page Token" in line for line in lines),
                "ref_header_line":any(line.lower().lstrip("\ufeff ").startswith("ref,") for line in lines),
                "owner_handle_candidates":len(candidates),
                "line_shapes":[{"length":len(line),"json":line.lstrip().startswith(("[","{")),
                                "contains_owner":owner.lower() in line.lower(),
                                "commas":line.count(",")} for line in lines[:3]]}
        reports.append({"format":fmt,"inventory_verified":refs is not None,
                        "owned_count":len(refs) if refs is not None else None,"schema":schema,**classify(result)})
        if refs is not None:
            owned.update(refs)
        owned.update(candidates)
    refs=sorted(owned)
    if target:
        refs=[target] if target in owned else [target]+refs
    statuses=[]
    for ref in refs[:10]:
        result=cli("kernels","status",ref)
        matches=re.search(r"(?i)has status\s*[\"']?(?:KernelWorkerStatus\.)?([a-z_]+)",result.stdout)
        status=matches.group(1).lower() if result.returncode==0 and matches else None
        statuses.append({"ref_sha256":hashlib.sha256(ref.encode()).hexdigest(),
                         "readable":status is not None,"status":status,**classify(result)})
    return {"inventory":reports,"notebooks":statuses,
            "readable_owned_notebook":any(r["readable"] for r in statuses),
            "no_mutations":True}


def federation_preflight(owner, campaign, sequence, cli=command):
    """Repeat only read checks for the exact planned CPU round; no mutation."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", campaign) or not 1 <= sequence <= 999:
        raise ValueError("Invalid campaign or sequence")
    # Compare provider filters without revealing private refs or titles.
    profile_counts, owner_counts = {}, {}
    unfiltered = owned_inventory(owner, cli, counts=profile_counts)
    filtered = owned_inventory(owner, cli, explicit_owner=True, counts=owner_counts)
    typed = typed_owned_inventory(owner, cli)
    inventory_report = {"profile_complete":unfiltered is not None,
                        "typed_code_inventory_complete":typed is not None,
                        "typed_code_inventory_nonempty":bool(typed),
                        "owner_filtered_complete":filtered is not None,
                        "owner_filtered_nonempty":bool(filtered),
                        "profile_row_types":profile_counts,
                        "owner_filter_row_types":owner_counts}
    states = []
    # Missing states must be established by exact status and a complete
    # inventory, not by the candidate extraction in probe().
    for slug in ("voxbridge-scratch-rioplatense-1h-a", "voxbridge-scratch-rioplatense-1h-b",
                 f"voxbridge-fed-{campaign}-{sequence:03}"):
        try:
            state = status(f"{owner}/{slug}", cli)
        except RuntimeError:
            state = "unverified"
        states.append(state)
    data = cli("datasets","status",f"{owner}/voxbridge-rioplatense-1h")
    ready = not data.returncode and bool(re.search(r"\bready\b",data.stdout,re.I))
    return {"inventory":inventory_report, "slot_states":states,
            "dataset_ready":ready, "preflight_ready":all(s=="missing" for s in states) and ready,
            "no_mutations":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner",required=True)
    p.add_argument("--campaign",default="fedavg-kaggle-v1")
    p.add_argument("--sequence",type=int,default=1)
    a=p.parse_args()
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise SystemExit("Missing KAGGLE_API_TOKEN")
    result=probe(a.owner,os.environ.get("KAGGLE_PROBE_NOTEBOOK") or None)
    print("VOXBRIDGE_KAGGLE_ACCESS:"+json.dumps(result))
    if result["readable_owned_notebook"]:
        check = federation_preflight(a.owner, a.campaign, a.sequence)
        print("VOXBRIDGE_KAGGLE_PREFLIGHT:"+json.dumps(check))
        raise SystemExit(0 if check["preflight_ready"] else 1)
    raise SystemExit(1)
