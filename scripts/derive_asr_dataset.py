#!/usr/bin/env python3
"""Lightweight Agent-driven ASR dataset derivation primitives.

Subcommands:
  extract-bg  Compute (raw_track - vocal_master) to salvage free in-domain background
              noise (BGM, ambient SFX, room noise) at 16 kHz mono PCM16.
  build       Materialize an Agent-authored plan.jsonl into 16 kHz mono PCM16 WAVs,
              optional .lab sidecars, train.jsonl, eval.jsonl, and summary.json.
              Supports single clips, master-timeline multi-sentence spans, multi-clip
              concatenation, active-speech local-SNR noise mixing, 320-6200 Hz phone
              bandpass filtering, pure_bg empty-text negatives, and source_id leakage guard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_preparation import save_json, sha256_file  # noqa: E402
from segment_singing import prepare_mono_waveform  # noqa: E402

_INLINE_TAG_RE = re.compile(r"\[[^\[\]\r\n]*\]")


def strip_inline_tags(text: str) -> str:
    """Remove TTS [tag] brackets while preserving natural punctuation and ASCII word spacing."""
    s = _INLINE_TAG_RE.sub(" ", text or "")
    s = re.sub(r"\s+", " ", s).strip()
    # Remove stray spaces inserted next to CJK characters/punctuation when tags are stripped.
    s = re.sub(r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+", "", s)
    s = re.sub(r"\s+(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])", "", s)
    return s.strip()


def resolve_plan_text(row: dict, kind: str) -> str:
    if kind == "pure_bg":
        text = strip_inline_tags(str(row.get("text", "")))
        if text:
            raise ValueError(f"{row.get('id')}: pure_bg item must have empty text, got {text!r}")
        return ""
    if "text" in row and row["text"] is not None:
        text = strip_inline_tags(str(row["text"]))
    elif row.get("lab"):
        text = strip_inline_tags(Path(row["lab"]).read_text(encoding="utf-8-sig"))
    elif row.get("labs"):
        parts = [strip_inline_tags(Path(p).read_text(encoding="utf-8-sig")) for p in row["labs"]]
        text = " ".join(p for p in parts if p)
        text = re.sub(r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+(?=[\u4e00-\u9fff])", "", text)
    else:
        raise ValueError(f"{row.get('id')}: missing text, lab, or labs")
    if not text:
        raise ValueError(f"{row.get('id')}: resolved empty transcript for non-pure_bg item")
    return text


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    g = math.gcd(orig_sr, target_sr)
    out = signal.resample_poly(audio.astype(np.float64, copy=False), target_sr // g, orig_sr // g)
    return np.ascontiguousarray(out, dtype=np.float32)


def _load_mono(path: Path, target_sr: int) -> np.ndarray:
    try:
        raw, sr = sf.read(str(path), always_2d=True, dtype="float32")
        mono, _ = prepare_mono_waveform(raw, sr, stereo_mode="auto")
        return _resample_audio(mono, sr, target_sr)
    except Exception:
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1",
                "-ar", str(target_sr), "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=600,
        )
        return np.frombuffer(proc.stdout, dtype="<f4").copy()


def _active_rms(audio: np.ndarray, sr: int) -> float:
    if len(audio) == 0:
        return 0.0
    win = max(1, round(sr * 0.02))
    n_frames = len(audio) // win
    if n_frames <= 0:
        return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    frames = audio[: n_frames * win].reshape(n_frames, win)
    frms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    p95 = float(np.percentile(frms, 95))
    thresh = max(10.0 ** (-45.0 / 20.0), p95 * (10.0 ** (-25.0 / 20.0)))
    active = frames[frms >= thresh]
    if active.size == 0:
        return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return float(np.sqrt(np.mean(np.square(active, dtype=np.float64))))


def _pick_noise_window(noise: np.ndarray, length: int, sr: int, rng: random.Random, offset_sec: float | None) -> np.ndarray:
    if len(noise) == 0:
        raise ValueError("Background noise file is empty")
    if len(noise) < length:
        reps = (length + len(noise) - 1) // len(noise)
        noise = np.tile(noise, reps)
    max_start = len(noise) - length
    if offset_sec is not None:
        start = max(0, min(max_start, round(float(offset_sec) * sr)))
        return noise[start : start + length].copy()
    best_seg = noise[:length]
    best_rms = -1.0
    for _ in range(6):
        start = rng.randint(0, max_start) if max_start > 0 else 0
        cand = noise[start : start + length]
        r = _active_rms(cand, sr)
        if r > best_rms:
            best_rms = r
            best_seg = cand
    return best_seg.copy()


def _apply_phone_bandpass(audio: np.ndarray, sr: int) -> np.ndarray:
    low = 320.0
    high = min(6200.0, 0.45 * sr)
    if high <= low:
        return audio
    sos = signal.butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    return np.ascontiguousarray(signal.sosfilt(sos, audio.astype(np.float64)), dtype=np.float32)


def _mix_at_snr(speech: np.ndarray, noise: np.ndarray, sr: int, snr_db: float, bg_pad_ms: int, phone_bp: bool) -> np.ndarray:
    pad = round(max(0, bg_pad_ms) * sr / 1000.0)
    padded_speech = np.pad(speech, (pad, pad), mode="constant") if pad > 0 else speech
    n_seg = noise[: len(padded_speech)]
    if phone_bp:
        n_seg = _apply_phone_bandpass(n_seg, sr)
    s_rms = _active_rms(speech, sr)
    n_rms = _active_rms(n_seg, sr)
    if s_rms <= 1e-8 or n_rms <= 1e-8:
        mixed = padded_speech
    else:
        target_n_rms = s_rms * (10.0 ** (-float(snr_db) / 20.0))
        mixed = padded_speech + n_seg * (target_n_rms / n_rms)
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
    limit = 10.0 ** (-0.5 / 20.0)
    if peak > limit:
        mixed = mixed * (limit / peak)
    return np.ascontiguousarray(mixed, dtype=np.float32)


def _write_pcm16(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    limit = 10.0 ** (-0.5 / 20.0)
    out = (audio * (limit / peak)) if peak > limit else audio
    tmp = path.with_suffix(".partial.wav")
    sf.write(str(tmp), np.ascontiguousarray(out, dtype=np.float32), sr, subtype="PCM_16")
    tmp.replace(path)


def cmd_extract_bg(args: argparse.Namespace) -> None:
    vocal_info = sf.info(str(args.vocal))
    work_sr = vocal_info.samplerate
    raw_audio = _load_mono(args.raw.resolve(), work_sr)
    vocal_audio = _load_mono(args.vocal.resolve(), work_sr)
    diff_sec = abs(len(raw_audio) - len(vocal_audio)) / float(work_sr)
    if diff_sec > 0.1:
        raise SystemExit(f"Duration mismatch between raw and vocal master: {diff_sec:.3f}s (>0.1s)")
    n = min(len(raw_audio), len(vocal_audio))
    residual = raw_audio[:n] - vocal_audio[:n]
    out_audio = _resample_audio(residual, work_sr, args.sample_rate)
    out_path = args.output.resolve()
    _write_pcm16(out_path, out_audio, args.sample_rate)
    rms = float(np.sqrt(np.mean(np.square(out_audio, dtype=np.float64)))) if len(out_audio) else 0.0
    report = {
        "output": str(out_path),
        "sample_rate": args.sample_rate,
        "duration_seconds": round(len(out_audio) / float(args.sample_rate), 2),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_build(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in args.plan.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not rows:
        raise SystemExit(f"Plan file is empty: {args.plan}")

    seen_ids: set[str] = set()
    train_sources: set[str] = set()
    eval_sources: set[str] = set()
    split_wav_hashes: dict[str, set[str]] = {"train": set(), "eval": set()}
    split_spans: dict[str, dict[str, list[tuple[int, int]]]] = {"train": {}, "eval": {}}
    file_hash_cache: dict[Path, str] = {}

    def cached_sha256(p: Path) -> str:
        rp = p.resolve()
        if rp not in file_hash_cache:
            file_hash_cache[rp] = sha256_file(rp)
        return file_hash_cache[rp]

    for row in rows:
        cid = str(row["id"]).strip()
        if not cid or cid in seen_ids:
            raise SystemExit(f"Missing or duplicate id in plan: {cid!r}")
        seen_ids.add(cid)
        split = row.get("split", "train")
        if split not in {"train", "eval"}:
            raise SystemExit(f"{cid}: split must be 'train' or 'eval', got {split!r}")
        kind = row.get("kind", "clip")
        src_id = str(row.get("source_id") or "").strip()
        if kind != "pure_bg":
            if not src_id:
                raise SystemExit(f"{cid}: non-pure_bg item requires non-empty 'source_id' to prevent split leakage")
            (train_sources if split == "train" else eval_sources).add(src_id)
            if kind == "clip":
                split_wav_hashes[split].add(cached_sha256(Path(row["wav"])))
            elif kind == "concat":
                for wp in row["wavs"]:
                    split_wav_hashes[split].add(cached_sha256(Path(wp)))
            elif kind == "span":
                m_path = Path(row["master_wav"]).resolve()
                m_info = sf.info(str(m_path))
                b_f = int(row["begin_frame"]) if "begin_frame" in row else round(float(row["start_sec"]) * m_info.samplerate)
                e_f = int(row["end_frame"]) if "end_frame" in row else round(float(row["end_sec"]) * m_info.samplerate)
                split_spans[split].setdefault(cached_sha256(m_path), []).append((b_f, e_f))

    leaked = sorted(train_sources & eval_sources)
    if leaked and not args.allow_shared_source:
        raise SystemExit(f"Source leakage between train and eval splits: {leaked} (pass --allow-shared-source to override)")

    leaked_wavs = sorted(split_wav_hashes["train"] & split_wav_hashes["eval"])
    if leaked_wavs and not args.allow_shared_source:
        raise SystemExit(
            f"Duplicate audio content across train and eval splits ({len(leaked_wavs)} file(s)); "
            "pass --allow-shared-source to override"
        )
    if not args.allow_shared_source:
        for m_hash, train_intervals in split_spans["train"].items():
            eval_intervals = split_spans["eval"].get(m_hash)
            if not eval_intervals:
                continue
            for tb, te in train_intervals:
                for eb, ee in eval_intervals:
                    if tb < ee and eb < te:
                        raise SystemExit(
                            f"Overlapping span audio across train and eval splits on master {m_hash[:12]} "
                            "(pass --allow-shared-source to override)"
                        )

    out_dir = args.output_dir.resolve()
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    sr = args.sample_rate
    noise_cache: dict[str, np.ndarray] = {}

    def get_noise(p_str: str) -> np.ndarray:
        key = str(Path(p_str).resolve())
        if key not in noise_cache:
            noise_cache[key] = _load_mono(Path(key), sr)
        return noise_cache[key]

    manifests: dict[str, list[dict]] = {"train": [], "eval": []}
    stats = {"train": {"clips": 0, "seconds": 0.0, "noisy": 0, "pure_bg": 0}, "eval": {"clips": 0, "seconds": 0.0, "noisy": 0, "pure_bg": 0}}
    rendered_hashes: dict[str, set[str]] = {"train": set(), "eval": set()}
    written_files: list[Path] = []

    for row in rows:
        cid = str(row["id"]).strip()
        split = row.get("split", "train")
        kind = row.get("kind", "clip")
        text = resolve_plan_text(row, kind)

        if kind == "clip":
            audio = _load_mono(Path(row["wav"]), sr)
        elif kind == "span":
            m_path = Path(row["master_wav"])
            info = sf.info(str(m_path))
            b_frame = int(row["begin_frame"]) if "begin_frame" in row else round(float(row["start_sec"]) * info.samplerate)
            e_frame = int(row["end_frame"]) if "end_frame" in row else round(float(row["end_sec"]) * info.samplerate)
            if not (0 <= b_frame < e_frame <= info.frames):
                raise SystemExit(f"{cid}: invalid span [{b_frame}, {e_frame}) for {m_path} ({info.frames} frames)")
            with sf.SoundFile(str(m_path)) as handle:
                handle.seek(b_frame)
                seg = handle.read(e_frame - b_frame, always_2d=True, dtype="float32")
            mono, _ = prepare_mono_waveform(seg, info.samplerate, stereo_mode="auto")
            audio = _resample_audio(mono, info.samplerate, sr)
        elif kind == "concat":
            gap = np.zeros(round(int(row.get("gap_ms", 450)) * sr / 1000.0), dtype=np.float32)
            fade = max(1, round(0.010 * sr))
            parts = []
            wav_list = list(row["wavs"])
            for idx, wp in enumerate(wav_list):
                seg = _load_mono(Path(wp), sr)
                f = min(fade, len(seg) // 4)
                if f > 1:
                    t = np.linspace(0.0, np.pi, f, dtype=np.float32)
                    if idx > 0:
                        seg[:f] *= 0.5 * (1.0 - np.cos(t))
                    if idx + 1 < len(wav_list):
                        seg[-f:] *= 0.5 * (1.0 + np.cos(t))
                parts.append(seg)
                if idx + 1 < len(wav_list) and len(gap) > 0:
                    parts.append(gap)
            audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        elif kind == "pure_bg":
            n_audio = get_noise(row["noise_wav"])
            dur_frames = max(1, round(float(row.get("duration_sec", 5.0)) * sr))
            audio = _pick_noise_window(n_audio, dur_frames, sr, rng, row.get("noise_offset_sec"))
            if row.get("phone_bandpass"):
                audio = _apply_phone_bandpass(audio, sr)
        else:
            raise SystemExit(f"{cid}: unsupported kind {kind!r}")

        snr_db = row.get("snr_db")
        if kind != "pure_bg" and row.get("noise_wav") and snr_db is not None:
            bg_pad_ms = int(row.get("bg_pad_ms", 0))
            need_len = len(audio) + 2 * round(max(0, bg_pad_ms) * sr / 1000.0)
            n_win = _pick_noise_window(get_noise(row["noise_wav"]), need_len, sr, rng, row.get("noise_offset_sec"))
            audio = _mix_at_snr(audio, n_win, sr, float(snr_db), bg_pad_ms, bool(row.get("phone_bandpass")))
            stats[split]["noisy"] += 1
        elif kind == "pure_bg":
            stats[split]["pure_bg"] += 1

        out_wav = wavs_dir / f"{cid}.wav"
        _write_pcm16(out_wav, audio, sr)
        written_files.append(out_wav)
        if kind != "pure_bg":
            out_hash = sha256_file(out_wav)
            other_split = "eval" if split == "train" else "train"
            if out_hash in rendered_hashes[other_split] and not args.allow_shared_source:
                for p in written_files:
                    p.unlink(missing_ok=True)
                raise SystemExit(
                    f"Duplicate rendered audio across train and eval splits at {cid!r} "
                    "(pass --allow-shared-source to override)"
                )
            rendered_hashes[split].add(out_hash)
        if args.write_labs:
            lab_path = out_wav.with_suffix(".lab")
            tmp_lab = out_wav.with_suffix(".partial.lab")
            tmp_lab.write_text((text + "\n") if text else "", encoding="utf-8")
            tmp_lab.replace(lab_path)
            written_files.append(lab_path)

        dur_sec = round(len(audio) / float(sr), 3)
        stats[split]["clips"] += 1
        stats[split]["seconds"] += dur_sec
        item = {
            "id": cid,
            "audio": f"wavs/{cid}.wav",
            "text": text,
            "duration": dur_sec,
            "kind": kind,
            "source_id": row.get("source_id"),
            "snr_db": None if (kind == "pure_bg" or snr_db is None) else float(snr_db),
            "phone_bandpass": bool(row.get("phone_bandpass", False)),
        }
        for passthrough in ("hotword_context", "sample_weight", "note"):
            if passthrough in row:
                item[passthrough] = row[passthrough]
        manifests[split].append(item)

    for split in ("train", "eval"):
        p = out_dir / f"{split}.jsonl"
        tmp = p.with_suffix(".jsonl.partial")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in manifests[split]) + ("\n" if manifests[split] else ""), encoding="utf-8")
        tmp.replace(p)

    summary = {
        "sample_rate": sr,
        "subtype": "PCM_16",
        "train": {**stats["train"], "minutes": round(stats["train"]["seconds"] / 60.0, 2)},
        "eval": {**stats["eval"], "minutes": round(stats["eval"]["seconds"] / 60.0, 2)},
        "train_sources": len(train_sources),
        "eval_sources": len(eval_sources),
    }
    save_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_bg = sub.add_parser("extract-bg", help="Extract (raw - vocal_master) residual background noise as 16 kHz PCM16 WAV")
    p_bg.add_argument("--raw", type=Path, required=True, help="Original raw audio/video track")
    p_bg.add_argument("--vocal", type=Path, required=True, help="Aligned full-timeline vocal master WAV")
    p_bg.add_argument("--output", type=Path, required=True, help="Output 16 kHz background residual WAV")
    p_bg.add_argument("--sample-rate", type=int, default=16000)
    p_bg.set_defaults(func=cmd_extract_bg)

    p_build = sub.add_parser("build", help="Materialize an Agent-authored plan.jsonl into a 16 kHz ASR dataset")
    p_build.add_argument("--plan", type=Path, required=True, help="Input plan.jsonl authored by the Agent")
    p_build.add_argument("--output-dir", type=Path, required=True, help="Independent output directory")
    p_build.add_argument("--sample-rate", type=int, default=16000)
    p_build.add_argument("--write-labs", action="store_true", help="Also write same-basename .lab files under wavs/")
    p_build.add_argument("--allow-shared-source", action="store_true", help="Allow same source_id in train and eval")
    p_build.add_argument("--seed", type=int, default=42)
    p_build.set_defaults(func=cmd_build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
