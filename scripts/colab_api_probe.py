"""Read-only Colab beta API eligibility probe. Never provisions a runtime."""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCOPE = "https://www.googleapis.com/auth/colaboratory.readonly"
TOKEN_URL = "https://oauth2.googleapis.com/token"
SPECS_URL = "https://colaboratory.googleapis.com/v1beta/runtimespecs"
FIELDS = ("variant", "accelerator", "shape")


def authorize(client_path, output_path):
    # Interactive local authorization only; never invoked by CI.
    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(str(client_path), [SCOPE])
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    if not creds.refresh_token:
        raise ValueError("Google did not issue a refresh token")
    data = {"client_id": creds.client_id, "client_secret": creds.client_secret,
            "refresh_token": creds.refresh_token}
    fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(data, file)
    print("Private credential file created. Store it in GitHub Actions Secrets; do not commit it.")


def request_json(url, *, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    # Never log HTTP response bodies or authorization headers.
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)


def access_token(credentials):
    keys = ("client_id", "client_secret", "refresh_token")
    if not isinstance(credentials, dict) or not all(
        isinstance(credentials.get(k), str) and credentials[k] for k in keys
    ):
        raise ValueError("Missing OAuth credential fields")
    body = urllib.parse.urlencode({**{k: credentials[k] for k in keys},
                                  "grant_type": "refresh_token",
                                  "scope": SCOPE}).encode()
    response = request_json(TOKEN_URL, data=body,
                            headers={"Content-Type": "application/x-www-form-urlencoded"})
    # Refuse to use broader privileges in this read-only workflow.
    if response.get("scope") != SCOPE:
        raise ValueError("Token scope could not be verified as read-only")
    token = response.get("access_token")
    if not isinstance(token, str) or not token:
        raise ValueError("Missing access token")
    return token


def eligible_specs(payload):
    rows = payload.get("runtimeSpecs")
    if not isinstance(rows, list):
        raise ValueError("Missing runtimeSpecs")
    result = []
    for row in rows:
        if row.get("eligible") is not True:
            continue
        key = row.get("key", {})
        if not all(isinstance(key.get(field), str) for field in FIELDS):
            raise ValueError("Invalid runtime spec")
        result.append({field: key[field] for field in FIELDS})
    return result


def probe(credentials):
    token = access_token(credentials)
    payload = request_json(SPECS_URL, headers={"Authorization": "Bearer " + token})
    return eligible_specs(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    auth = sub.add_parser("authorize")
    auth.add_argument("--client", type=Path, required=True)
    auth.add_argument("--output", type=Path, required=True)
    sub.add_parser("probe")
    args = parser.parse_args()
    try:
        if args.command == "authorize":
            authorize(args.client, args.output)
        else:
            raw = os.environ.get("COLAB_OAUTH_JSON")
            if not raw:
                print("COLAB_OAUTH_JSON is not configured; skipping live probe.")
                return 0
            print(json.dumps({"eligible_runtime_specs": probe(json.loads(raw))}, indent=2))
    except urllib.error.HTTPError as exc:
        print(f"Colab OAuth/API HTTP {exc.code}. Check API enablement, account and consent.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Colab probe failed ({type(exc).__name__}); check credentials and configuration.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
