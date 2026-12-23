#!/usr/bin/env python3
"""Pre-separation screening helpers for singing-voice datasets.

Subcommands:
  summarize-diarization  Summarize speaker overlap metrics from standard .rttm or diarization JSON
                         to flag tracks whose backing music contains original vocals or duets.
  make-probes            Extract lightweight 16 kHz mono WAV audition snippets (prioritizing
                         overlap hotspots when available) for fast early-stop multimodal review.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_preparation import parse_diarization_file  # noqa: E402

MEDIA_EXTS = {".m4a", ".wav", ".flac", ".mp3", ".ogg", ".opus", ".aac", ".mp4", ".mkv", ".mov", ".webm"}


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def compute_overlap_intervals(speaker_segments: list[dict]) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[str]]:
    """Return (active_union, overlap_union, speakers) from speaker_segments."""
    by_speaker: dict[str, list[tuple[float, float]]] = {}
    for seg in speaker_segments:
        spk = str(seg.get("speaker", "unknown"))
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        if end > start:
            by_speaker.setdefault(spk, []).append((start, end))

    speakers = sorted(by_speaker)
    merged_per_speaker = {spk: merge_intervals(segs) for spk, segs in by_speaker.items()}
    all_segments = [iv for segs in merged_per_speaker.values() for iv in segs]
    active = merge_intervals(all_segments)

    # Sweep line across merged per-speaker intervals: count >= 2 means simultaneous speakers.
    events: list[tuple[float, int]] = []
    for segs in merged_per_speaker.values():
        for start, end in segs:
            events.append((start, 1))
            events.append((end, -1))
    events.sort(key=lambda item: (item[0], item[1]))

    overlaps: list[tuple[float, float]] = []
    count = 0
    overlap_start: float | None = None
    for t, delta in events:
        prev = count
        count += delta
        if prev < 2 and count >= 2:
            overlap_start = t
        elif prev >= 2 and count < 2 and overlap_start is not None:
            if t > overlap_start:
                overlaps.append((overlap_start, t))
            overlap_start = None
    return active, merge_intervals(overlaps), speakers


def summarize_one_diarization(path: Path, overlap_seconds_limit: float, overlap_ratio_limit: float) -> dict:
    raw_segments, data = parse_diarization_file(path)
    active, overlaps, speakers = compute_overlap_intervals(raw_segments)
    active_sec = sum(b - a for a, b in active)
    overlap_sec = sum(b - a for a, b in overlaps)
    ratio = (overlap_sec / active_sec) if active_sec > 0 else 0.0
    top_overlaps = sorted(
        [{"start": round(a, 2), "end": round(b, 2), "duration": round(b - a, 2)} for a, b in overlaps],
        key=lambda item: item["duration"],
        reverse=True,
    )[:5]

    if overlap_sec >= overlap_seconds_limit or ratio >= overlap_ratio_limit:
        hint = "likely_overlap_or_original_vocal"
    elif len(speakers) >= 2:
        hint = "check_multi_speaker"
    elif active_sec <= 0:
        hint = "no_speech_detected_check"
    else:
        hint = "likely_clean_solo"

    audio_name = str(data.get("audio") or path.stem)
    # Tool-generated IDs and RTTM file IDs may themselves contain dots.
    stem = Path(audio_name).name
    if data.get("format") != "rttm" and stem != path.stem and Path(stem).suffix.lower() in MEDIA_EXTS:
        stem = Path(stem).stem
    stem = stem.removesuffix("_vocal").removesuffix("_diarize")
    return {
        "stem": stem,
        "audio": audio_name,
        "diarization_file": str(path.resolve()),
        "speaker_count": len(speakers),
        "speakers": speakers,
        "active_seconds": round(active_sec, 2),
        "overlap_seconds": round(overlap_sec, 2),
        "overlap_ratio": round(ratio, 4),
        "top_overlaps": top_overlaps,
        "auto_hint": hint,
        "decision": None,
        "note": "",
    }


def cmd_summarize(args: argparse.Namespace) -> None:
    # A single inference can emit both formats. Keep different source folders distinct.
    logs: dict[Path, Path] = {}
    output = args.output.resolve()
    for path in sorted(args.input.rglob("*")):
        suffix = path.suffix.lower()
        if suffix not in {".json", ".rttm"} or not path.is_file() or path.resolve() == output:
            continue
        key = path.with_suffix("")
        if key not in logs or suffix == ".json":
            logs[key] = path
    files = list(logs.values())
    if not files:
        raise SystemExit(f"No diarization JSON or RTTM files found under: {args.input}")
    rows = [summarize_one_diarization(p, args.overlap_seconds, args.overlap_ratio) for p in files]
    rows.sort(key=lambda r: (-r["overlap_ratio"], -r["overlap_seconds"], r["stem"]))
    payload = {
        "stage": "singing_pre_separation_screen",
        "thresholds": {
            "overlap_seconds": args.overlap_seconds,
            "overlap_ratio": args.overlap_ratio,
        },
        "tracks": rows,
    }
    save_json(args.output, payload)
    for row in rows:
        print(
            f"{row['stem']}: speakers={row['speaker_count']} active={row['active_seconds']}s "
            f"overlap={row['overlap_seconds']}s ({row['overlap_ratio']*100:.1f}%) -> {row['auto_hint']}",
            flush=True,
        )
    print(f"WROTE {args.output} ({len(rows)} tracks)", flush=True)


def probe_duration(path: Path) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return float(res.stdout.strip())


def discover_raw_tracks(input_dir: Path) -> list[Path]:
    catalogs = [p for p in [input_dir / "source.json", *(d / "source.json" for d in input_dir.iterdir() if d.is_dir())] if p.is_file()]
    if catalogs:
        tracks: list[Path] = []
        for cat in catalogs:
            data = json.loads(cat.read_text(encoding="utf-8-sig"))
            for group in data.get("groups", []):
                for entry in group.get("files", []):
                    audio = entry.get("audio")
                    rel = audio["path"] if isinstance(audio, dict) and audio.get("path") else entry["path"]
                    cand = (cat.parent / rel).resolve()
                    if cand.is_file():
                        tracks.append(cand)
        return sorted(tracks)
    return sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTS)


def pick_probe_windows(duration: float, probe_seconds: float, count: int, top_overlaps: list[dict]) -> list[tuple[float, float, str]]:
    if duration <= probe_seconds:
        return [(0.0, round(duration, 2), "full_short")]
    windows: list[tuple[float, float, str]] = []
    # Prioritize top Nemotron overlap windows so early-stop review catches original vocals immediately.
    for idx, ov in enumerate(top_overlaps[:count], start=1):
        center = 0.5 * (float(ov["start"]) + float(ov["end"]))
        start = max(0.0, min(duration - probe_seconds, center - probe_seconds / 2.0))
        if all(abs(start - prev[0]) >= probe_seconds * 0.6 for prev in windows):
            windows.append((round(start, 2), round(min(duration, start + probe_seconds), 2), f"overlap_{idx}"))
    # Fill remaining probe slots across song body (25%, 50%, 75%).
    anchors = [0.25, 0.50, 0.75, 0.35, 0.65]
    for frac in anchors:
        if len(windows) >= count:
            break
        start = max(0.0, min(duration - probe_seconds, duration * frac - probe_seconds / 2.0))
        if all(abs(start - prev[0]) >= probe_seconds * 0.6 for prev in windows):
            windows.append((round(start, 2), round(min(duration, start + probe_seconds), 2), f"pos_{int(frac*100)}pct"))
    return windows[:count]


def cmd_make_probes(args: argparse.Namespace) -> None:
    tracks = discover_raw_tracks(args.input)
    if not tracks:
        raise SystemExit(f"No media files found under: {args.input}")
    if len({track.stem for track in tracks}) != len(tracks):
        raise SystemExit("Duplicate audio stems: use separate input and output folders for each source group.")
    overlaps_by_stem: dict[str, list[dict]] = {}
    if args.diarization_summary and args.diarization_summary.is_file():
        summary = json.loads(args.diarization_summary.read_text(encoding="utf-8-sig"))
        for row in summary.get("tracks", []):
            if row["stem"] in overlaps_by_stem:
                raise SystemExit(f"Ambiguous diarization stem {row['stem']!r}: summarize each source group separately.")
            overlaps_by_stem[row["stem"]] = row.get("top_overlaps", [])

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_tracks = []
    for track in tracks:
        duration = probe_duration(track)
        windows = pick_probe_windows(duration, args.probe_seconds, args.count, overlaps_by_stem.get(track.stem, []))
        probes = []
        for idx, (start, end, reason) in enumerate(windows, start=1):
            out_wav = args.output / f"{track.stem}__probe{idx:02d}_{reason}.wav"
            if not out_wav.exists():
                subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                        "-ss", f"{start:.3f}", "-t", f"{max(0.5, end - start):.3f}",
                        "-i", str(track), "-map", "0:a:0", "-vn",
                        "-map_metadata", "-1", "-fflags", "+bitexact",
                        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_wav),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
            probes.append({"file": out_wav.name, "start": start, "end": end, "reason": reason})
        manifest_tracks.append({"stem": track.stem, "source": str(track.resolve()), "duration": round(duration, 2), "probes": probes})
        print(f"PROBES {track.stem}: {len(probes)} clips ({', '.join(p['reason'] for p in probes)})", flush=True)

    manifest_path = args.output / "probes_manifest.json"
    save_json(manifest_path, {"probe_seconds": args.probe_seconds, "tracks": manifest_tracks})
    print(f"WROTE {manifest_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_sum = sub.add_parser("summarize-diarization", help="Summarize speaker overlap metrics per song from .rttm/JSON")
    p_sum.add_argument("--input", type=Path, required=True, help="Directory containing .rttm or diarization JSON files")
    p_sum.add_argument("--output", type=Path, required=True, help="Output singing_screen.json path")
    p_sum.add_argument("--overlap-seconds", type=float, default=5.0, help="Overlap seconds threshold to flag")
    p_sum.add_argument("--overlap-ratio", type=float, default=0.08, help="Overlap / active ratio threshold to flag")
    p_sum.set_defaults(func=cmd_summarize)

    p_probe = sub.add_parser("make-probes", help="Extract lightweight 16 kHz audition probes for early-stop review")
    p_probe.add_argument("--input", type=Path, required=True, help="RAW directory containing extracted song tracks")
    p_probe.add_argument("--output", type=Path, required=True, help="Isolated directory to write 16 kHz probes")
    p_probe.add_argument("--diarization-summary", type=Path, help="Optional singing_screen.json to prioritize overlaps")
    p_probe.add_argument("--probe-seconds", type=float, default=20.0, help="Length of each audition probe in seconds")
    p_probe.add_argument("--count", type=int, default=3, help="Max audition probes per song")
    p_probe.set_defaults(func=cmd_make_probes)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
