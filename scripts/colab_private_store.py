"""Owner-created Drive folder via drive.file; immutable private bundles.

The credential never reaches a Colab runtime. No public links or shared drives,
no list outside the dedicated folder, no overwrite, no deletion.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile

from colab_transfer import digest, MAX_FILE

SCOPE = "https://www.googleapis.com/auth/drive.file"
FOLDER_MIME = "application/vnd.google-apps.folder"
FILE_FIELDS = "id,name,size,appProperties,ownedByMe,trashed,driveId,mimeType,parents"
NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,99}")
FILE_ID = re.compile(r"[A-Za-z0-9_-]{10,200}")


class PrivateStore:
    def __init__(self, service, folder):
        if not FILE_ID.fullmatch(folder):
            raise ValueError("Invalid dedicated Drive folder ID")
        self.service, self.folder = service, folder
        info = self.service.files().get(fileId=folder, fields=FILE_FIELDS).execute()
        if info.get("mimeType") != FOLDER_MIME:
            raise ValueError("Storage root is not a folder")
        self.require_private(info)

    def require_private(self, info):
        if not info.get("ownedByMe") or info.get("trashed") or info.get("driveId"):
            raise ValueError("Storage must be owned, private My Drive")
        p = self.service.permissions().list(fileId=info["id"], fields="nextPageToken,permissions(role,type)").execute()
        permissions = p.get("permissions", [])
        if p.get("nextPageToken") or permissions != [{"type": "user", "role": "owner"}]:
            raise ValueError("Storage is shared or ownership is not confirmed")

    def find(self, name):
        if not NAME.fullmatch(name):
            raise ValueError("Invalid bundle name")
        query = f"'{self.folder}' in parents and name = '{name}' and trashed = false"
        rows = self.service.files().list(q=query, fields="nextPageToken,files("+FILE_FIELDS+")",
                                          spaces="drive", pageSize=10).execute()
        files = rows.get("files", [])
        if rows.get("nextPageToken") or len(files) > 1:
            raise ValueError("Ambiguous immutable bundle")
        if not files:
            return None
        info=files[0]
        self.require_private(info)
        if info.get("parents") != [self.folder] or info.get("mimeType") != "application/zip":
            raise ValueError("Unexpected stored bundle kind")
        return info

    def get(self, name, destination):
        from googleapiclient.http import MediaIoBaseDownload
        info = self.find(name)
        destination = Path(destination)
        if not info or destination.exists():
            raise ValueError("Missing bundle or existing local destination")
        size = int(info["size"])
        sha = info.get("appProperties", {}).get("sha256", "")
        if not 0 < size <= MAX_FILE or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("Invalid stored bundle identity")
        partial = destination.with_suffix(destination.suffix + ".partial")
        try:
            with partial.open("xb") as f:
                d = MediaIoBaseDownload(f, self.service.files().get_media(fileId=info["id"]),
                                        chunksize=8*1024*1024)
                done = False
                while not done:
                    _, done = d.next_chunk(num_retries=3)
                    if f.tell() > size:
                        raise ValueError("Stored bundle exceeded length")
            if partial.stat().st_size != size or digest(partial) != sha:
                raise ValueError("Stored bundle checksum mismatch")
            partial.rename(destination)
        finally:
            partial.unlink(missing_ok=True)
        return sha

    def put(self, name, source):
        from googleapiclient.http import MediaFileUpload
        source = Path(source)
        if self.find(name) or not 0 < source.stat().st_size <= MAX_FILE:
            raise ValueError("Immutable bundle already exists or invalid length")
        sha = digest(source)
        body = {"name":name,"mimeType":"application/zip","parents":[self.folder],
                "appProperties":{"sha256":sha}}
        media = MediaFileUpload(str(source), mimetype="application/zip", chunksize=8*1024*1024, resumable=True)
        request = self.service.files().create(body=body, media_body=media, fields=FILE_FIELDS)
        result = None
        try:
            while result is None:
                _, result = request.next_chunk(num_retries=3)
        except Exception:
            # A disconnected final response can hide a successful upload.
            # Never issue a second create or overwrite an ambiguous name.
            result = self.find(name)
            if result is None:
                raise
        self.require_private(result)
        if (result.get("name") != name or result.get("parents") != [self.folder]
                or int(result["size"]) != source.stat().st_size
                or result.get("appProperties",{}).get("sha256") != sha):
            raise ValueError("Upload identity not confirmed")
        # Verify durable byte-identical readback, not just server metadata.
        with tempfile.TemporaryDirectory() as tmp:
            if self.get(name, Path(tmp)/"verify.zip") != sha:
                raise ValueError("Upload readback identity changed")
        return sha


def credentials_service(raw):
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    data = json.loads(raw)
    if data.get("scope") != SCOPE:
        raise ValueError("Dedicated drive.file-only credential required")
    creds = Credentials(None, refresh_token=data["refresh_token"], token_uri="https://oauth2.googleapis.com/token",
                        client_id=data["client_id"], client_secret=data["client_secret"], scopes=[SCOPE])
    creds.refresh(Request())
    if set(creds.granted_scopes or []) != {SCOPE}:
        raise ValueError("Unexpected granted storage scope")
    return PrivateStore(build("drive", "v3", credentials=creds, cache_discovery=False), data["folder_id"])


def authorize(client, output, existing_folder=None):
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    if output.exists():
        raise ValueError("Refusing to replace an existing credential")
    flow = InstalledAppFlow.from_client_secrets_file(str(client), [SCOPE])
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    if not creds.refresh_token or set(creds.granted_scopes or creds.scopes or []) != {SCOPE}:
        raise ValueError("Dedicated Drive scope required")
    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    if existing_folder:
        # Renew the same desktop client and same owner-only folder. Never create
        # or migrate storage implicitly during a credential refresh.
        folder = existing_folder
        store = PrivateStore(service, folder)
        if not store.find("input-8h.zip"):
            raise ValueError("Existing private 8h dataset was not found; no new credential written")
    else:
        folder = service.files().create(body={"name":"VoxBridge remote lab", "mimeType": FOLDER_MIME},
                                        fields="id").execute()["id"]
        PrivateStore(service, folder)
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"client_id":creds.client_id,"client_secret":creds.client_secret,
                   "refresh_token":creds.refresh_token,"scope":SCOPE,"folder_id":folder}, f)
    print("Dedicated private storage credential generated. Add it as a GitHub secret; never commit it.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--existing-folder",help="Renew the same private Drive folder; no creation or migration")
    args=parser.parse_args()
    authorize(args.client,args.output,args.existing_folder)

