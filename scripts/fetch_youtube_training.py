#!/usr/bin/env python3
"""Fetch YouTube videos with subtitles and import them as STT training clips.

IMPORTANT
---------
- Best for *domain vocabulary* (tech Spanish, meeting phrases), NOT for cloning
  YOUR voice. Other speakers help Whisper phrases/lexicon weakly; your mic
  calibration + your own subtitled audio matter far more for accuracy.
- Prefer videos with *manual* Spanish subs. Auto-captions are often wrong and
  can teach the model bad text.
- Keep volume small (default max 3 videos). Respect YouTube ToS / copyright for
  personal offline training only — do not redistribute.

Usage:
  set PYTHONPATH=D:\\Dev\\voxbridge-yt-pkgs
  python scripts/fetch_youtube_training.py "español deploy pull request slack"
  python scripts/fetch_youtube_training.py --url "https://www.youtube.com/watch?v=..."
  python scripts/fetch_youtube_training.py "reunión remota español" --max 2 --max-min 8

Requires: yt-dlp (+ PYTHONPATH if installed to D:\\Dev\\voxbridge-yt-pkgs), ffmpeg,
and scripts/import_subtitled_audio.py.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("VOXBRIDGE_YT_CACHE", r"D:\Dev\voxbridge-yt-cache"))
IMPORT = ROOT / "scripts" / "import_subtitled_audio.py"
# Prefer D: site-packages if present (keeps C: free).
_EXTRA = Path(r"D:\Dev\voxbridge-yt-pkgs")
if _EXTRA.is_dir():
    sys.path.insert(0, str(_EXTRA))

FFMPEG = os.environ.get("VOXBRIDGE_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"


def ensure_yt_dlp():
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        print(
            "ERROR: yt-dlp missing. Run:\n"
            "  python -m pip install --target D:\\Dev\\voxbridge-yt-pkgs yt-dlp\n"
            "  set PYTHONPATH=D:\\Dev\\voxbridge-yt-pkgs",
            file=sys.stderr,
        )
        raise SystemExit(2)


def download_query(query: str, max_videos: int, max_min: float) -> list[Path]:
    ensure_yt_dlp()
    import yt_dlp

    CACHE.mkdir(parents=True, exist_ok=True)
    outtmpl = str(CACHE / "%(id)s.%(ext)s")
    # ytsearchN:query
    url = f"ytsearch{max_videos}:{query}"
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "ffmpeg_location": str(Path(FFMPEG).parent) if Path(FFMPEG).parent != Path(".") else None,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["es", "es-419", "es-ES", "en"],
        "subtitlesformat": "vtt/srt/best",
        "skip_download": False,
        "quiet": False,
        "noplaylist": True,
        "match_filter": yt_dlp.utils.match_filter_func(f"duration <= {int(max_min * 60)}"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "0",
            }
        ],
        "postprocessor_args": {"ffmpeg": ["-ac", "1", "-ar", "16000"]},
    }
    # Clean None ffmpeg_location
    if not ydl_opts["ffmpeg_location"]:
        del ydl_opts["ffmpeg_location"]

    print(f"[yt] search={query!r} max={max_videos} max_min={max_min} → {CACHE}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    return list_downloaded_pairs()


def download_urls(urls: list[str], max_min: float) -> list[Path]:
    ensure_yt_dlp()
    import yt_dlp

    CACHE.mkdir(parents=True, exist_ok=True)
    outtmpl = str(CACHE / "%(id)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["es", "es-419", "es-ES", "en"],
        "subtitlesformat": "vtt/srt/best",
        "quiet": False,
        "noplaylist": True,
        "match_filter": yt_dlp.utils.match_filter_func(f"duration <= {int(max_min * 60)}"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "0",
            }
        ],
        "postprocessor_args": {"ffmpeg": ["-ac", "1", "-ar", "16000"]},
    }
    print(f"[yt] urls={len(urls)} max_min={max_min} → {CACHE}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download(urls)
    return list_downloaded_pairs()


def _subtitle_base_and_lang(path: Path) -> tuple[str, str]:
    """Map `VIDEOID.es-419.vtt` → (VIDEOID, es)."""
    name = path.name
    suf = path.suffix.lower()
    core = name[: -len(suf)] if name.lower().endswith(suf) else path.stem
    lang = ""
    for marker in ("es-419", "es-ES", "es", "en-US", "en-GB", "en"):
        if core.lower().endswith("." + marker.lower()):
            lang = marker.lower()
            core = core[: -(len(marker) + 1)]
            break
    return core, lang


def list_downloaded_pairs() -> list[tuple[Path, Path]]:
    """Return (wav_or_media, sub_file) pairs in cache."""
    pairs: list[tuple[Path, Path]] = []
    media_exts = {".wav", ".m4a", ".webm", ".mp3", ".opus", ".mp4", ".mkv"}
    sub_exts = {".vtt", ".srt"}
    media_by_id: dict[str, Path] = {}
    subs_by_id: dict[str, list[tuple[str, Path]]] = {}

    if not CACHE.is_dir():
        return pairs

    for path in CACHE.iterdir():
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in media_exts:
            media_by_id[path.stem] = path
        elif ext in sub_exts:
            base, lang = _subtitle_base_and_lang(path)
            subs_by_id.setdefault(base, []).append((lang, path))

    def sub_rank(lang: str) -> int:
        if lang.startswith("es"):
            return 0
        if lang.startswith("en"):
            return 1
        return 2

    for vid, media in sorted(media_by_id.items()):
        subs = subs_by_id.get(vid) or []
        if not subs:
            continue
        subs.sort(key=lambda x: sub_rank(x[0]))
        pairs.append((media, subs[0][1]))
    return pairs


def import_pair(media: Path, subs: Path, max_cues: int) -> int:
    py = sys.executable
    cmd = [py, str(IMPORT), str(media), str(subs), "--max", str(max_cues)]
    print(f"[yt] import {media.name} + {subs.name}")
    r = subprocess.run(cmd, cwd=str(ROOT))
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="YouTube → subtitled clips for VoxBridge STT")
    ap.add_argument("query", nargs="?", default="", help="YouTube search query (Spanish recommended)")
    ap.add_argument("--url", action="append", default=[], help="Direct YouTube URL (repeatable)")
    ap.add_argument("--max", type=int, default=3, help="Max videos from search (default 3)")
    ap.add_argument("--max-min", type=float, default=12.0, help="Skip videos longer than N minutes")
    ap.add_argument("--max-cues", type=int, default=120, help="Max subtitle cues imported per video")
    ap.add_argument("--download-only", action="store_true", help="Do not call import_subtitled_audio")
    args = ap.parse_args()

    if not args.query and not args.url:
        ap.print_help()
        print(
            "\nExample:\n  python scripts/fetch_youtube_training.py "
            "\"español reunión slack deploy\" --max 2",
            file=sys.stderr,
        )
        return 2

    print(
        "NOTE: YouTube speakers ≠ your voice. Great for phrase coverage; "
        "keep using calibration + your own audio for personal accuracy / clone."
    )

    if args.url:
        download_urls(args.url, args.max_min)
    if args.query:
        download_query(args.query, args.max, args.max_min)

    pairs = list_downloaded_pairs()
    if not pairs:
        print("ERROR: no audio+subtitle pairs found in cache. Try another query or --url.", file=sys.stderr)
        return 1
    print(f"[yt] found {len(pairs)} media+sub pairs")

    if args.download_only:
        for m, s in pairs:
            print(f"  {m.name} + {s.name}")
        return 0

    if not IMPORT.is_file():
        print(f"ERROR: missing {IMPORT}", file=sys.stderr)
        return 2

    failed = 0
    # Only import the newest N pairs matching this run roughly — import all pairs in cache capped.
    for media, subs in pairs[- max(1, args.max) :]:
        code = import_pair(media, subs, args.max_cues)
        if code != 0:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
