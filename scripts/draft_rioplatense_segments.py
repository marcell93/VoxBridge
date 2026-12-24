#!/usr/bin/env python3
"""Optional free-CPU transcription drafts from locally authorized media.

Faster-Whisper is a separate optional teacher, not a source of ground truth.
No internet video scraping, no paid API, no unreviewed labels admitted to train.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import os
import tempfile

from rioplatense_drive import sha


def draft_records(segments, media, relative_path, source_id, permission, license_name, split):
    checksum=sha(media)
    for index,seg in enumerate(segments):
        start,end=round(seg.start*1000),round(seg.end*1000)
        confidence=(seg.avg_logprob,seg.no_speech_prob,seg.compression_ratio)
        if (not 500<=end-start<=25000 or start<0 or not seg.text.strip() or
                not all(math.isfinite(x) for x in confidence) or
                seg.avg_logprob < -0.8 or seg.no_speech_prob > .5 or seg.compression_ratio > 2.4):
            continue
        yield {"audio":relative_path,"audio_sha256":checksum,"source_id":source_id,
               "session":source_id,"speaker":"","split":split,"start_ms":start,"end_ms":end,
               "text":seg.text.strip(),"license":license_name,"permission_reference":permission,
               "rights_confirmed":True,"transcript_verified":False,
               "draft_teacher":"faster-whisper","draft_segment":index,
               "draft_avg_logprob":seg.avg_logprob,"draft_no_speech_prob":seg.no_speech_prob}


def main(args):
    from faster_whisper import WhisperModel
    # Require explicit attestation and local file under the private source root.
    root=args.out.parent.resolve()
    media=args.media.resolve()
    if not media.is_file() or not media.is_relative_to(root):
        raise ValueError("Authorized media must be contained in the private manifest folder")
    if args.out.exists():
        raise FileExistsError("Choose a new draft file; never overwrite reviewed labels")
    model=WhisperModel(args.teacher, device="cpu", compute_type="int8", cpu_threads=args.threads)
    segs,_=model.transcribe(str(media),language="es",beam_size=5,vad_filter=True,
                             condition_on_previous_text=False)
    tmp=None
    count=0
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=root,delete=False) as f:
            tmp=Path(f.name)
            for record in draft_records(segs,media,media.relative_to(root).as_posix(),
                                        args.source_id,args.permission_reference,args.license,args.split):
                f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                count+=1
        if not count:
            raise ValueError("No reasonable draft segments; review source quality")
        if args.out.exists():
            raise FileExistsError("Draft destination appeared; preserving it")
        os.replace(tmp,args.out)
        print(f"Wrote {count} draft clips. Verify against audio, assign stable speaker IDs, then set transcript_verified=true. Do not train on unreviewed drafts.")
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--media",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True,help="Private draft JSONL beside authorized media")
    p.add_argument("--source-id",required=True)
    p.add_argument("--permission-reference",required=True)
    p.add_argument("--license",required=True)
    p.add_argument("--split",choices=("train","dev","test"),required=True)
    p.add_argument("--teacher",choices=("small","medium"),default="small")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--authorized-source",action="store_true",required=True)
    a=p.parse_args()
    if not(1<=a.threads<=16 and a.source_id.strip() and a.permission_reference.strip() and a.license.strip()):
        p.error("Invalid rights/provenance or thread parameters")
    main(a)
