#!/usr/bin/env python3
"""Separate vocals, extract lead or remove reverb with local Pymss weights.

Accepts audio files or a preprocess_manifest.json. Requires CUDA and FFmpeg.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from pymss import MSSeparator


PRESETS = {
    "vocal": {
        "model_type": "mel_band_roformer",
        "ckpt": Path("vocal") / "vocal_extraction" / "Kim_MelBandRoformer.ckpt",
        "cfg": Path("vocal") / "vocal_extraction" / "Kim_MelBandRoformer.yaml",
        "stem_key": "vocals",
        "suffix": "_vocal.wav",
    },
    "karaoke": {
        "model_type": "bs_roformer",
        "ckpt": Path("karaoke") / "bs_roformer_karaoke_frazer_becruily.ckpt",
        "cfg": Path("karaoke") / "bs_roformer_karaoke_frazer_becruily.yaml",
        "stem_key": "vocals",
        "suffix": "_lead.wav",
    },
    "dereverb": {
        "model_type": "mel_band_roformer",
        "ckpt": Path("reverb_echo_control") / "dereverb" / "dereverb_mel_band_roformer_mono_anvuew.ckpt",
        "cfg": Path("reverb_echo_control") / "dereverb" / "dereverb_mel_band_roformer_mono_anvuew.yaml",
        "stem_key": "noreverb",
        "suffix": "_dereverb.wav",
    },
}

SR = 44100


def decode_stereo_44k(path: Path) -> np.ndarray:
    import numpy as np

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(path), "-map", "0:a:0", "-vn",
            "-ac", "2", "-ar", str(SR), "-f", "f32le", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).T.copy()


def _extract_target_stem(res, preferred_key: str) -> np.ndarray:
    import numpy as np

    if isinstance(res, dict):
        for k in (preferred_key, "vocals", "lead", "noreverb", "dry"):
            if k in res:
                arr = res[k]
                break
        else:
            arr = next(iter(res.values()))
    else:
        arr = res
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0 if arr.shape[0] <= 2 else 1)
    return arr


def separate_file(sep: MSSeparator, src: Path, dst: Path, preferred_key: str, block_sec: int, ctx_sec: int) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    t0 = time.perf_counter()
    audio = decode_stereo_44k(src)
    total_n = audio.shape[1]
    out_mono = np.zeros(total_n, dtype=np.float32)
    block_n = block_sec * SR
    ctx_n = ctx_sec * SR

    pos = 0
    blk = 0
    while pos < total_n:
        end = min(total_n, pos + block_n)
        ext_s = max(0, pos - ctx_n)
        ext_e = min(total_n, end + ctx_n)
        chunk = audio[:, ext_s:ext_e]
        res = sep.separate(chunk)
        voc = _extract_target_stem(res, preferred_key)
        left = pos - ext_s
        right = left + (end - pos)
        out_mono[pos:end] = voc[left:right]
        blk += 1
        torch.cuda.empty_cache()
        print(f"[{src.stem}] block {blk}: {end/SR/60:.1f}/{total_n/SR/60:.1f} min", flush=True)
        pos = end

    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), out_mono, SR, subtype="FLOAT")
    print(f"[DONE] {src.name} -> {dst} ({time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="Audio/video files or preprocess_manifest.json")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--models-dir", type=Path, required=True, help="Root containing vocal/, karaoke/ and reverb_echo_control/")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="vocal")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--block-seconds", type=int, default=600)
    ap.add_argument("--context-seconds", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.block_seconds <= 0 or args.context_seconds < 0 or args.batch_size <= 0:
        ap.error("Block size and batch size must be positive; context must be non-negative")
    preset = PRESETS[args.preset]
    checkpoint = args.models_dir / preset["ckpt"]
    config = args.models_dir / preset["cfg"]
    if not checkpoint.is_file():
        ap.error(f"Missing checkpoint: {checkpoint}")

    jobs: list[tuple[Path, Path]] = []
    for item in args.inputs:
        if item.suffix.lower() == ".json":
            manifest = json.loads(item.read_text(encoding="utf-8-sig"))
            for stem, row in manifest.get("files", {}).items():
                if Path(stem).name != stem or "/" in stem or "\\" in stem or ":" in stem:
                    ap.error(f"Invalid source stem: {stem!r}")
                jobs.append((Path(row["audio"]), args.output_dir / f"{stem}{preset['suffix']}"))
        else:
            jobs.append((item, args.output_dir / f"{item.stem}{preset['suffix']}"))

    if len({dst for _, dst in jobs}) != len(jobs):
        ap.error("Duplicate output filenames; split the inputs by source")

    import torch
    from pymss import MSSeparator

    if not torch.cuda.is_available():
        ap.error("This Pymss adapter requires CUDA")
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    sep = MSSeparator(
        model_type=preset["model_type"],
        model_path=str(checkpoint),
        config_path=str(config) if config.is_file() else None,
        device="cuda",
        device_ids=[0],
        use_tta=False,
        inference_params={
            "batch_size": args.batch_size,
            "chunk_size": 352800,
            "overlap_size": 308700,
            "standardize": False,
            "normalize": False,
        },
    )

    for src, dst in jobs:
        if dst.is_file() and not args.overwrite:
            print(f"[SKIP] {dst} exists", flush=True)
            continue
        separate_file(sep, src, dst, preset["stem_key"], args.block_seconds, args.context_seconds)


if __name__ == "__main__":
    main()
