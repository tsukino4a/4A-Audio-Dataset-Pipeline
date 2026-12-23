#!/usr/bin/env python3
"""Transcribe local WAV clips with Qwen3-ASR.

Outputs:
  - .json  -> {"clip_stem": "transcribed text", ...} (directly consumable by match_singing_lyrics.py prescreen-asr)
  - .jsonl -> {"id": "clip_stem", "asr": "..."} (standalone transcription)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clips", nargs="*", type=Path)
    ap.add_argument("--clips-dir", type=Path)
    ap.add_argument("--list-file", type=Path)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--language", default="auto", help="auto (detect per clip) or a Qwen3-ASR language name")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    wavs: list[Path] = list(args.clips)
    if args.list_file:
        wavs.extend(Path(l.strip()) for l in args.list_file.read_text(encoding="utf-8-sig").splitlines() if l.strip())
    if args.clips_dir:
        wavs.extend(sorted(args.clips_dir.glob("*.wav")))
    if not wavs:
        ap.error("Provide positional clips, --clips-dir, or --list-file")

    if not args.model_dir.is_dir():
        ap.error(f"Missing local model directory: {args.model_dir}")
    if len({w.stem for w in wavs}) != len(wavs):
        ap.error("Duplicate clip IDs; process each source separately")
    language = args.language.strip()
    if not language or language.lower() == "auto":
        language = None

    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from converge_tags import eligible_wavs
    try:
        wavs = eligible_wavs(wavs)
    except ValueError as exc:
        ap.error(str(exc))

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ASRModel

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85, 0)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        dev_map = {"": args.device}
    else:
        dtype = torch.float32
        dev_map = {"": "cpu"}

    t_load = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        str(args.model_dir),
        dtype=dtype,
        device_map=dev_map,
        local_files_only=True,
        max_inference_batch_size=1,
        max_new_tokens=512,
    )
    print(f"[asr] Loaded Qwen3-ASR on {dev_map['']} in {time.perf_counter()-t_load:.2f}s", flush=True)

    results: dict[str, str] = {}
    t0 = time.perf_counter()
    for i, w in enumerate(wavs, 1):
        audio, sr = sf.read(str(w), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        out = model.transcribe((audio, int(sr)), language=language, return_time_stamps=False)
        txt = out[0].text.strip() if out else ""
        results[w.stem] = txt
        if i % 50 == 0 or i == len(wavs):
            print(f"[asr] {i}/{len(wavs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".jsonl":
        lines = [json.dumps({"id": k, "asr": v}, ensure_ascii=False) for k, v in results.items()]
        args.output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    else:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote {len(results)} transcripts -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
