#!/usr/bin/env python3
"""Run local Nemotron-3-Diarization via Transformers and emit paired JSON and RTTM."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def decode_mono_16k(path: Path) -> np.ndarray:
    import numpy as np

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(path), "-map", "0:a:0", "-vn",
            "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def compute_overlaps(segments: list[dict]) -> tuple[list[dict], float]:
    events: dict[float, list[tuple[str, int]]] = {}
    for seg in segments:
        events.setdefault(seg["start"], []).append((seg["speaker"], 1))
        events.setdefault(seg["end"], []).append((seg["speaker"], -1))
    active: dict[str, int] = {}
    overlaps: list[dict] = []
    prev = None
    for t in sorted(events):
        spks = sorted(k for k, v in active.items() if v > 0)
        if prev is not None and t > prev and len(spks) >= 2:
            if overlaps and overlaps[-1]["end"] == prev and overlaps[-1]["speakers"] == spks:
                overlaps[-1]["end"] = t
            else:
                overlaps.append({"start": prev, "end": t, "speakers": spks})
        for spk, delta in events[t]:
            active[spk] = active.get(spk, 0) + delta
        prev = t
    total = round(sum(o["end"] - o["start"] for o in overlaps), 3)
    return overlaps, total


def write_rttm(path: Path, file_id: str, segments: list[dict]) -> None:
    lines = []
    file_id = "_".join(file_id.split())
    for seg in segments:
        dur = max(0.0, seg["end"] - seg["start"])
        if dur <= 0:
            continue
        lines.append(
            f"SPEAKER {file_id} 1 {seg['start']:.3f} {dur:.3f} <NA> <NA> {seg['speaker']} <NA> <NA>"
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", nargs="+", type=Path, help="Input audio/video file(s)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    if not args.model_dir.is_dir():
        ap.error(f"Missing local model directory: {args.model_dir}")
    if len({path.stem for path in args.audio}) != len(args.audio):
        ap.error("Duplicate audio stems; run each source in its own output directory")

    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85, 0)

    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        str(args.model_dir),
        local_files_only=True,
        dtype=torch.float32,
    ).to(device)
    model.eval()
    print(f"[diarize] Loaded Nemotron-3-Diarization on {device} in {time.perf_counter() - t_load:.2f}s", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sr = int(processor.feature_extractor.sampling_rate)

    for audio_path in args.audio:
        t0 = time.perf_counter()
        wav = decode_mono_16k(audio_path)
        dur_sec = len(wav) / float(sr)

        inputs = processor(wav, sampling_rate=sr, return_tensors="pt")
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.inference_mode():
            logits = model(**inputs).logits

        raw_segs = processor.extract_speaker_dict(
            logits.cpu(), inputs["attention_mask"].cpu(), threshold=args.threshold
        )[0]

        segments = [
            {
                "start": float(s["Start"]),
                "end": float(s["End"]),
                "speaker": f"speaker_{s['Speaker']}",
            }
            for s in raw_segs
            if float(s["End"]) > float(s["Start"])
        ]
        overlaps, overlap_sec = compute_overlaps(segments)
        speakers = sorted({s["speaker"] for s in segments})

        out_json = args.output_dir / f"{audio_path.stem}.json"
        out_rttm = args.output_dir / f"{audio_path.stem}.rttm"
        payload = {
            "audio": audio_path.name,
            "duration_seconds": round(dur_sec, 3),
            "model_id": "nvidia/Nemotron-3-Diarization",
            "backend": "transformers",
            "threshold": args.threshold,
            "speaker_count": len(speakers),
            "overlap_duration_seconds": overlap_sec,
            "overlaps": overlaps,
            "segments": segments,
        }
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        write_rttm(out_rttm, audio_path.stem, segments)

        if device == "cuda":
            torch.cuda.empty_cache()

        print(
            json.dumps(
                {
                    "audio": audio_path.name,
                    "duration_s": round(dur_sec, 2),
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "speaker_count": len(speakers),
                    "segments": len(segments),
                    "overlap_seconds": overlap_sec,
                    "json": str(out_json.resolve()),
                    "rttm": str(out_rttm.resolve()),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
