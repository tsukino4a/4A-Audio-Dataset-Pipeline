#!/usr/bin/env python3
"""Acoustic-stratified candidate selector and local web UI for picking emotion/subsplit audio prototypes.

Avoids dumping hundreds/thousands of clips into manual review by pre-selecting 16-24 high-value
representative candidates per tag bucket (medium band + strong band + acoustic diversity FPS)
plus Top-12 closest-to-median neutral candidates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import mimetypes
import re
import shutil
import socket
import sys
import threading
import time
import webbrowser
from collections import Counter, defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
HTML_TEMPLATE = SKILL_ROOT / "assets" / "prototype_picker.html"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import converge_tags as ct  # noqa: E402
import review_server as rs  # noqa: E402

TAG_RE = re.compile(r"\[([^\[\]\r\n]+)\]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_16k_pcm16(src: Path, dst: Path) -> None:
    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if int(sr) != 16000:
        g = math.gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), mono, 16000, subtype="PCM_16")


def fast_acoustic_features(wav_path: Path) -> dict[str, float]:
    """Fast pure-NumPy acoustic features (~1-2 ms/clip): active RMS mean/p95/std, spectral centroid, ZCR."""
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    sr = int(sr)
    if len(y) < 512:
        return {"rms_mean": -60.0, "rms_p95": -60.0, "rms_std": 0.0, "centroid_hz": 0.0, "zcr": 0.0}

    # Decimate roughly to ~16kHz for fast consistent spectral stats
    step = max(1, sr // 16000)
    y_ds = y[::step]
    sr_eff = sr / step

    frame_len = 512
    hop = 256
    n_frames = max(1, (len(y_ds) - frame_len) // hop + 1)
    if len(y_ds) < frame_len:
        y_ds = np.pad(y_ds, (0, frame_len - len(y_ds)))
        n_frames = 1

    # Strided frame matrix (n_frames, frame_len)
    stride = y_ds.strides[0]
    frames = np.lib.stride_tricks.as_strided(y_ds, shape=(n_frames, frame_len), strides=(hop * stride, stride))
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    thresh = max(float(np.percentile(rms_db, 95)) - 24.0, -52.0)
    active_mask = rms_db > thresh
    if int(active_mask.sum()) < 3:
        active_mask = np.ones_like(rms_db, dtype=bool)

    act_db = rms_db[active_mask]
    act_frames = frames[active_mask]

    # Spectral centroid on active frames
    window = np.hanning(frame_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(act_frames * window[None, :], axis=1)) + 1e-9
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr_eff)
    centroid = np.sum(spec * freqs[None, :], axis=1) / np.sum(spec, axis=1)

    # Zero-crossing rate (sensitive to breathy/noisy laughter vs clean voiced speech)
    zcr = np.mean(np.abs(np.diff(np.signbit(act_frames), axis=1)), axis=1)

    return {
        "rms_mean": round(float(np.mean(act_db)), 2),
        "rms_p95": round(float(np.percentile(act_db, 95)), 2),
        "rms_std": round(float(np.std(act_db)), 2),
        "centroid_hz": round(float(np.mean(centroid)), 1),
        "zcr": round(float(np.mean(zcr)), 4),
    }


def _fps_indices(z: np.ndarray, already: set[int], k: int) -> list[int]:
    """Farthest-point sampling in standardized acoustic space for style/laughter diversity."""
    n = len(z)
    picked = list(already)
    chosen: list[int] = []
    if n == 0 or k <= 0:
        return chosen
    if not picked:
        # Start from point farthest from median
        med = np.median(z, axis=0)
        first = int(np.argmax(np.linalg.norm(z - med, axis=1)))
        picked.append(first)
        chosen.append(first)
    while len(chosen) < k and len(picked) < n:
        pts = z[picked]
        # Min squared distance from each candidate to any already-picked point
        dists = np.min(np.sum((z[:, None, :] - pts[None, :, :]) ** 2, axis=2), axis=1)
        for idx in picked:
            dists[idx] = -1.0
        nxt = int(np.argmax(dists))
        if dists[nxt] < 0:
            break
        picked.append(nxt)
        chosen.append(nxt)
    return chosen


def load_metadata_map(input_path: Path) -> dict[str, dict]:
    """Load optional summary.jsonl or results.jsonl to leverage status/intensity/confidence."""
    meta: dict[str, dict] = {}
    for cand in [input_path / "summary.jsonl", input_path / "results.jsonl", input_path.parent / "summary.jsonl"]:
        if cand.is_file():
            for line in cand.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    cid = obj.get("id")
                    if cid:
                        meta[cid] = obj
                except Exception:
                    continue
            break
    return meta


def _build_wav_index(audio_dir: Path | None, start: Path) -> dict[str, Path]:
    root = audio_dir.resolve() if audio_dir is not None else next(
        (p / "preprocessed" for p in (start, *start.parents) if (p / "preprocessed").is_dir()), None
    )
    if root is None or not root.is_dir():
        return {}
    index: dict[str, Path] = {}
    for w in root.rglob("*.wav"):
        if w.name.endswith(("_vocal.wav", "_singing_clean.wav")):
            continue
        if w.stem not in index or w.parent.name == "clips":
            index[w.stem] = w
    return index


def _read_raw_records(path: Path) -> list[dict]:
    suf = path.suffix.lower()
    if suf == ".html":
        m = rs.DATA_SCRIPT_RE.search(path.read_text(encoding="utf-8", errors="replace"))
        payload = json.loads(m.group(2)) if m else []
        return payload.get("items", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    if suf == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if suf == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        return payload.get("items", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    return [json.loads(l) for l in path.read_text(encoding="utf-8-sig", errors="replace").splitlines() if l.strip()]


def _load_decisions_overlay(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(saved, dict):
        return {}
    out = {str(e["id"]): dict(e) for e in (saved.get("items") or []) if isinstance(e, dict) and e.get("id")}
    for e in (saved.get("changed") or []):
        if isinstance(e, dict) and e.get("id"):
            out.setdefault(str(e["id"]), {}).update(e)
    for cid in (saved.get("starred_ids") or []):
        if cid:
            out.setdefault(str(cid), {"id": str(cid)}).update(starred=True, status="keep")
    return out


def _unquote_csv(val) -> str:
    s = str(val or "").strip()
    return s[1:] if len(s) > 1 and s[0] == "'" and s[1] in ("=", "+", "-", "@") else s


def _iter_source_items(
    input_path: Path, recursive: bool, decisions: Path | None, audio_dir: Path | None
):
    """Yield unified (cid, wav_path, text, status, starred, seconds, meta) from WAV+LAB or review pool."""
    # 1. Classic WAV+LAB directory mode (e.g. datasets/tts)
    if input_path.is_dir():
        wav_root = input_path / "wavs" if (input_path / "wavs").is_dir() else input_path
        wavs = [w for w in sorted(wav_root.rglob("*.wav") if recursive else wav_root.glob("*.wav")) if w.with_suffix(".lab").is_file()]
        if wavs:
            meta_map = load_metadata_map(input_path)
            for w in wavs:
                m = meta_map.get(w.stem, {})
                text = w.with_suffix(".lab").read_text(encoding="utf-8-sig", errors="replace").strip()
                yield w.stem, w, text, str(m.get("status", "keep")), bool(m.get("starred", False)), None, m
            return

    # 2. Zero-copy review-pool mode (review.html / summary.csv / results.jsonl / decisions.json)
    base_dir = input_path.parent if input_path.is_file() else input_path
    src_file = input_path if input_path.is_file() else next(
        (base_dir / n for n in ("review.html", "summary.csv", "results.jsonl", "summary.jsonl") if (base_dir / n).is_file()),
        None,
    )
    if src_file is None:
        return
    meta_map = load_metadata_map(base_dir)
    dec_overlay = _load_decisions_overlay(decisions.resolve() if decisions else base_dir / "decisions.json")
    wav_index: dict[str, Path] | None = None

    for raw in _read_raw_records(src_file):
        if not isinstance(raw, dict):
            continue
        cid = _unquote_csv(raw.get("id"))
        if not cid:
            continue
        ex = meta_map.get(cid, {})
        ov = dec_overlay.get(cid, {})
        status = str(ov.get("status") or raw.get("status") or ex.get("status") or "keep").strip()
        starred = bool(ov["starred"]) if "starred" in ov else str(raw.get("starred", ex.get("starred", ""))).strip().lower() in ("true", "1", "yes")
        if starred and status != "keep":
            status = "keep"
        text = (ov.get("text") if isinstance(ov.get("text"), str) and ov["text"].strip() else None) or _unquote_csv(
            raw.get("text") or raw.get("annotated_text") or ex.get("annotated_text") or raw.get("asr")
        )
        raw_url = str(raw.get("url") or raw.get("audio") or ex.get("audio") or "").strip()
        w = Path(raw_url) if raw_url and Path(raw_url).is_absolute() and Path(raw_url).is_file() else rs._resolve_audio_url(raw_url, base_dir)
        if w is None:
            if wav_index is None:
                wav_index = _build_wav_index(audio_dir, base_dir)
            w = wav_index.get(cid)
        if w is None or not w.is_file():
            continue
        meta = {k: str(raw.get(k) or ex.get(k) or "").strip() for k in ("intensity", "confidence", "description")}
        yield cid, w, text.strip(), status, starred, raw.get("seconds"), meta


def scan_clips(
    input_path: Path,
    recursive: bool,
    *,
    decisions: Path | None = None,
    audio_dir: Path | None = None,
    include_review: bool = False,
) -> tuple[list[dict], Counter]:
    all_clips: list[dict] = []
    total_tag_counts = Counter()
    seen_ids = set()

    for cid, w, text, status, starred, hint_sec, m in _iter_source_items(input_path, recursive, decisions, audio_dir):
        if not text or status in ("drop", "singing") or (status == "review" and not include_review):
            continue
        if cid in seen_ids:
            cid = f"{w.parent.name}__{cid}"
        seen_ids.add(cid)

        dur = None
        if hint_sec not in (None, ""):
            try:
                dur = float(hint_sec)
            except Exception:
                dur = None
        if dur is None:
            try:
                info = sf.info(str(w))
                dur = info.frames / float(info.samplerate)
            except Exception:
                continue
        if dur < 1.5:
            continue

        unique_tags = list(dict.fromkeys(t.strip().lower() for t in TAG_RE.findall(text) if t.strip()))
        for t in unique_tags:
            total_tag_counts[t] += 1
        if not unique_tags:
            total_tag_counts["__neutral__"] += 1

        all_clips.append({
            "id": cid,
            "stem": w.stem,
            "wav": str(w.resolve()),
            "filename": w.name,
            "seconds": round(dur, 2),
            "text": text,
            "tags": unique_tags,
            "num_tags": len(unique_tags),
            "starred": starred and status == "keep",
            "intensity": m.get("intensity", ""),
            "confidence": m.get("confidence", ""),
            "description": m.get("description", ""),
        })

    return all_clips, total_tag_counts


def select_candidates(
    all_clips: list[dict],
    total_tag_counts: Counter,
    *,
    requested_tags: list[str] | None,
    per_bucket: int,
    neutral_count: int,
    min_sec: float,
    max_sec: float,
    min_bucket_size: int,
) -> dict:
    """Stratified pre-selection: filter golden duration window, compute fast acoustics, pick representative subset."""
    total_clips = len(all_clips)
    by_tag: dict[str, list[dict]] = defaultdict(list)
    neutral_pool: list[dict] = []

    for c in all_clips:
        if not c["tags"]:
            neutral_pool.append(c)
        else:
            for t in c["tags"]:
                by_tag[t].append(c)

    if requested_tags:
        target_tags = [t.strip().lower() for t in requested_tags if t.strip().lower() in by_tag]
    else:
        target_tags = [
            t for t, cnt in total_tag_counts.most_common()
            if t != "__neutral__" and cnt >= min_bucket_size
        ]

    # Helper: filter to golden duration window (fallback to full pool if too few clips match)
    def golden_filter(pool: list[dict], *, prefer_single_tag: bool, is_neutral: bool = False) -> list[dict]:
        win = [c for c in pool if min_sec <= c["seconds"] <= max_sec]
        if len(win) < min(len(pool), 8):
            win = [c for c in pool if 2.0 <= c["seconds"] <= 9.0] or list(pool)
        if is_neutral:
            none_only = [c for c in win if c["intensity"] in ("", "none")]
            if len(none_only) >= min(len(win), neutral_count):
                win = none_only
            return win
        if prefer_single_tag:
            single = [c for c in win if c["num_tags"] == 1]
            if len(single) >= min(len(win), max(10, per_bucket)):
                win = single
        high_conf = [c for c in win if c["confidence"] in ("", "high") and c["intensity"] not in ("none", "mild")]
        if len(high_conf) >= min(len(win), per_bucket):
            win = high_conf
        return win

    # Compute fast features only for clips that actually enter any candidate pool (keeps runtime ~1-2s!)
    feat_cache: dict[str, dict[str, float]] = {}

    def get_feats(clip: dict) -> dict[str, float]:
        cid = clip["id"]
        if cid not in feat_cache:
            feat_cache[cid] = fast_acoustic_features(Path(clip["wav"]))
        return feat_cache[cid]

    def to_vec(f: dict[str, float]) -> np.ndarray:
        return np.array([f["rms_mean"], f["rms_p95"], f["rms_std"], f["centroid_hz"], f["zcr"] * 1000.0], dtype=np.float64)

    buckets_out = []

    # 1. Neutral baseline bucket (closest to speaker median acoustics)
    if neutral_pool:
        n_pool = golden_filter(neutral_pool, prefer_single_tag=False, is_neutral=True)
        # Cap feature scan to at most 400 random neutral clips if huge dataset
        if len(n_pool) > 400:
            step = len(n_pool) / 400.0
            n_pool = [n_pool[int(i * step)] for i in range(400)]
        vecs = np.stack([to_vec(get_feats(c)) for c in n_pool])
        med = np.median(vecs, axis=0)
        sd = np.std(vecs, axis=0) + 1e-6
        z = (vecs - med) / sd
        dists = np.linalg.norm(z, axis=1)
        order = np.argsort(dists)[:neutral_count]
        n_cands = []
        for rank, idx in enumerate(order, 1):
            c = dict(n_pool[int(idx)])
            c["acoustics"] = get_feats(c)
            c["stratum"] = "平淡中位"
            c["stratum_code"] = "neutral_median"
            c["rank_note"] = f"距常态中位 #{rank}"
            n_cands.append(c)
        buckets_out.append({
            "tag": "__neutral__",
            "display_name": "普通说话基准 (Neutral)",
            "kind": "neutral",
            "total_count": total_tag_counts["__neutral__"],
            "ratio": round(total_tag_counts["__neutral__"] / max(total_clips, 1), 4),
            "pool_size": len(n_pool),
            "candidates": n_cands,
        })

    # 2. Emotion / delivery / vocalization buckets
    for tag in target_tags:
        raw_pool = by_tag[tag]
        pool = golden_filter(raw_pool, prefer_single_tag=(tag not in ct.CORE_VOCALIZATION_SET))
        if len(pool) > 500:
            step = len(pool) / 500.0
            pool = [pool[int(i * step)] for i in range(500)]

        vecs = np.stack([to_vec(get_feats(c)) for c in pool])
        med = np.median(vecs, axis=0)
        sd = np.std(vecs, axis=0) + 1e-6
        z = (vecs - med) / sd

        # Energy-based intensity proxy (RMS mean + 0.5 * RMS p95)
        energy_score = vecs[:, 0] + 0.5 * vecs[:, 1]
        n = len(pool)
        selected_indices: list[tuple[int, str, str]] = []
        used: set[int] = set()

        if n <= per_bucket:
            order = np.argsort(energy_score)
            for idx in order:
                i = int(idx)
                pct = float(np.mean(energy_score <= energy_score[i]))
                if pct < 0.35:
                    st, sc = "偏温和", "mild_band"
                elif pct <= 0.70:
                    st, sc = "标准中度", "medium_band"
                else:
                    st, sc = "清晰较强", "strong_band"
                selected_indices.append((i, st, sc))
        else:
            q_med = max(4, round(per_bucket * 0.35))
            q_str = max(4, round(per_bucket * 0.35))

            p35, p65, p92 = np.percentile(energy_score, [35, 65, 92])
            # Band 1: Medium typical band (P35-P65), closest to bucket median first
            med_cands = [i for i in range(n) if p35 <= energy_score[i] <= p65]
            med_cands.sort(key=lambda i: float(np.linalg.norm(z[i])))
            for i in med_cands[:q_med]:
                used.add(i)
                selected_indices.append((i, "标准中度", "medium_band"))

            # Band 2: Clear strong band (P65-P92), evenly spaced across the upper band (avoids only extreme clipping)
            str_cands = [i for i in range(n) if p65 < energy_score[i] <= p92 and i not in used]
            str_cands.sort(key=lambda i: float(energy_score[i]))
            if str_cands:
                take_pos = np.linspace(0, len(str_cands) - 1, min(q_str, len(str_cands))).astype(int)
                for p in dict.fromkeys(take_pos.tolist()):
                    i = str_cands[p]
                    if i not in used:
                        used.add(i)
                        selected_indices.append((i, "清晰较强", "strong_band"))

            # Band 3: Acoustic diversity FPS (ideal for discovering distinct laughter/prosody subtypes)
            fps_picked = _fps_indices(z, used, per_bucket - len(selected_indices))
            for i in fps_picked:
                used.add(i)
                selected_indices.append((i, "声学多样代表", "diverse_fps"))

        cands_out = []
        for i, st_label, st_code in selected_indices:
            c = dict(pool[i])
            c["acoustics"] = get_feats(c)
            c["stratum"] = st_label
            c["stratum_code"] = st_code
            c["rank_note"] = f"RMS {c['acoustics']['rms_mean']:.1f}dB · 质心 {int(c['acoustics']['centroid_hz'])}Hz"
            cands_out.append(c)

        kind = (
            "emotion" if tag in ct.CORE_EMOTION_SET
            else "delivery" if tag in ct.CORE_DELIVERY_SET
            else "vocalization" if tag in ct.CORE_VOCALIZATION_SET
            else "custom"
        )
        buckets_out.append({
            "tag": tag,
            "display_name": f"[{tag}]",
            "kind": kind,
            "total_count": total_tag_counts[tag],
            "ratio": round(total_tag_counts[tag] / max(total_clips, 1), 4),
            "pool_size": len(pool),
            "candidates": cands_out,
        })

    return {
        "total_clips": total_clips,
        "min_sec": min_sec,
        "max_sec": max_sec,
        "per_bucket": per_bucket,
        "buckets": buckets_out,
    }


def _normalize_excluded(raw) -> dict[str, str]:
    """Normalize excluded_buckets into {tag: 'review'|'drop'}."""
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            tag = str(k).strip().lower()
            action = str(v).strip().lower()
            if tag and tag != "__neutral__" and action in ("review", "drop"):
                out[tag] = action
    return dict(sorted(out.items()))


def _safe_slug(text: str, fallback: str) -> str:
    """Keep Unicode/Chinese letters & ASCII alphanumerics for readable Windows-safe anchor filenames."""
    s = re.sub(r'[\\/:*?"<>|\[\]\s]+', "_", (text or "").strip()).strip("._")
    return s[:48] or fallback


def export_prototypes(
    out_dir: Path,
    candidates_doc: dict,
    selections: dict,
    excluded_buckets: dict[str, str] | list[str] | None = None,
    edited_texts: dict[str, str] | None = None,
) -> dict:
    """Persist structured prototypes.json and materialize 16 kHz mono PCM16 WAV anchors."""
    anchors_dir = out_dir / "anchors_16k"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    excl_map = _normalize_excluded(excluded_buckets)
    edits_in = {str(k): str(v).strip() for k, v in (edited_texts or {}).items() if str(v).strip()}

    clip_lookup: dict[str, dict] = {}
    for b in candidates_doc["buckets"]:
        for c in b["candidates"]:
            clip_lookup[c["id"]] = c

    neutral_anchors = []
    audit_anchors: dict[str, list[dict]] = defaultdict(list)
    audit_negative_anchors: dict[str, list[dict]] = defaultdict(list)
    subsplit_anchors: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))

    # selections format: { bucket_tag: { clip_id: { role: "neutral"|"medium"|"strong"|"negative"|"subsplit", sublabel: "..." } } }
    for btag, cmap in selections.items():
        if btag in excl_map:
            continue
        for cid, sel in cmap.items():
            c = clip_lookup.get(cid)
            if not c:
                continue
            role = sel.get("role", "")
            raw_sub = (sel.get("sublabel") or "").strip().strip("[]").strip()
            sublabel = raw_sub.lower() if re.fullmatch(r"[a-zA-Z0-9 _-]+", raw_sub) else raw_sub
            src = Path(c["wav"])
            safe_b = _safe_slug(btag, "tag")
            safe_sub = _safe_slug(sublabel or role, "proto")
            out_name = f"{safe_b}__{safe_sub}__{cid}.wav"
            dst16 = anchors_dir / out_name
            if not dst16.is_file():
                to_16k_pcm16(src, dst16)

            entry = {
                "id": cid,
                "role": role,
                "sublabel": sublabel,
                "note": (sel.get("note") or "").strip(),
                "seconds": c["seconds"],
                "original_text": c["text"],
                "text": edits_in.get(cid, c["text"]),
                "source_wav": str(src),
                "anchor_16k": f"anchors_16k/{out_name}",
                "sha256_16k": sha256_file(dst16),
                "acoustics": c.get("acoustics", {}),
            }
            if role == "neutral" or btag == "__neutral__":
                neutral_anchors.append(entry)
            elif role in ("medium", "strong"):
                audit_anchors[btag].append(entry)
            elif role == "negative":
                audit_negative_anchors[btag].append(entry)
            elif role == "subsplit" and sublabel:
                subsplit_anchors[btag][sublabel].append(entry)

    edited_labs = []
    for cid, new_text in sorted(edits_in.items()):
        c = clip_lookup.get(cid)
        if not c or new_text == (c.get("text") or "").strip():
            continue
        src = Path(c["wav"])
        cand_lab = src.with_suffix(".lab")
        edited_labs.append({
            "id": cid,
            "original_text": c.get("text", ""),
            "new_text": new_text,
            "source_wav": str(src),
            "source_lab": str(cand_lab) if cand_lab.is_file() else "",
        })

    doc = {
        "schema_version": 1,
        "neutral_anchors": neutral_anchors,
        "audit_anchors": dict(audit_anchors),
        "audit_negative_anchors": dict(audit_negative_anchors),
        "subsplit_anchors": {k: dict(v) for k, v in subsplit_anchors.items()},
        "excluded_buckets": excl_map,
        "edited_labs": edited_labs,
        "raw_selections": selections,
    }
    proto_path = out_dir / "prototypes.json"
    tmp = proto_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(proto_path)
    return doc


def serve_picker(
    out_dir: Path,
    candidates_doc: dict,
    port: int,
    open_browser: bool,
    auto_exit: bool = True,
    bye_grace_sec: float = 6.0,
) -> None:
    lock = threading.Lock()
    sel_path = out_dir / "selections_state.json"
    clip_paths: dict[str, Path] = {}
    for b in candidates_doc["buckets"]:
        for c in b["candidates"]:
            clip_paths[c["id"]] = Path(c["wav"])

    lifecycle = {
        "seen_client": False,
        "last_heartbeat": 0.0,
        "bye_at": 0.0,
        "shutdown_requested": False,
    }
    server_holder: dict[str, ThreadingHTTPServer] = {}

    def trigger_shutdown(reason: str) -> None:
        srv = server_holder.get("server")
        if srv is not None:
            print(f"Prototype Picker stopping ({reason}). Exported: {out_dir / 'prototypes.json'}", flush=True)
            threading.Thread(target=srv.shutdown, daemon=True).start()

    def load_state() -> tuple[dict, dict[str, str], dict[str, str]]:
        if sel_path.is_file():
            raw = json.loads(sel_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return (
                    raw.get("selections") or {},
                    _normalize_excluded(raw.get("excluded_buckets")),
                    dict(raw.get("edited_texts") or {}),
                )
        return {}, {}, {}

    def save_state(sel: dict, excluded: dict[str, str] | list[str], edited: dict[str, str] | None = None) -> dict:
        excl_map = _normalize_excluded(excluded)
        edits_map = dict(edited or {})
        tmp = sel_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"selections": sel, "excluded_buckets": excl_map, "edited_texts": edits_map}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(sel_path)
        return export_prototypes(out_dir, candidates_doc, sel, excluded_buckets=excl_map, edited_texts=edits_map)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            pass

        def send_json(self, payload, status=HTTPStatus.OK) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                with lock:
                    lifecycle["seen_client"] = True
                    lifecycle["last_heartbeat"] = time.monotonic()
                    lifecycle["bye_at"] = 0.0
                body = HTML_TEMPLATE.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/state":
                with lock:
                    lifecycle["seen_client"] = True
                    lifecycle["last_heartbeat"] = time.monotonic()
                    lifecycle["bye_at"] = 0.0
                    sel, excl, edits = load_state()
                self.send_json({
                    "candidates": candidates_doc,
                    "selections": sel,
                    "excluded_buckets": excl,
                    "edited_texts": edits,
                    "output_dir": str(out_dir),
                })
                return

            if path.startswith("/audio/"):
                cid = unquote(path[len("/audio/"):])
                fpath = clip_paths.get(cid)
                if not fpath or not fpath.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                size = fpath.stat().st_size
                ctype = mimetypes.guess_type(str(fpath))[0] or "audio/wav"
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    spec = rng[6:].split(",")[0].strip()
                    s_str, _, e_str = spec.partition("-")
                    start = int(s_str) if s_str else 0
                    end = min(int(e_str) if e_str else size - 1, size - 1)
                    if start > end or start < 0:
                        self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        return
                    with fpath.open("rb") as f:
                        f.seek(start)
                        chunk = f.read(end - start + 1)
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                data = fpath.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""

            if path == "/api/heartbeat":
                with lock:
                    lifecycle["seen_client"] = True
                    lifecycle["last_heartbeat"] = time.monotonic()
                    lifecycle["bye_at"] = 0.0
                self.send_json({"ok": True})
                return

            if path == "/api/bye":
                with lock:
                    if lifecycle["seen_client"]:
                        lifecycle["bye_at"] = time.monotonic()
                self.send_json({"ok": True})
                return

            if path == "/api/shutdown":
                if raw:
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except Exception as exc:
                        self.send_json(
                            {"ok": False, "saved": False, "error": f"invalid json: {exc}"},
                            HTTPStatus.BAD_REQUEST,
                        )
                        return
                    if "selections" in body or "excluded_buckets" in body or "edited_texts" in body:
                        try:
                            with lock:
                                cur_sel, cur_excl, cur_edits = load_state()
                                save_state(
                                    body.get("selections", cur_sel),
                                    body.get("excluded_buckets", cur_excl),
                                    body.get("edited_texts", cur_edits),
                                )
                        except Exception as exc:
                            self.send_json(
                                {"ok": False, "saved": False, "error": str(exc)},
                                HTTPStatus.INTERNAL_SERVER_ERROR,
                            )
                            return
                with lock:
                    lifecycle["shutdown_requested"] = True
                self.send_json({"ok": True, "saved": True, "prototypes_path": str(out_dir / "prototypes.json")})
                threading.Timer(0.25, lambda: trigger_shutdown("user clicked finish")).start()
                return

            if path != "/api/selections":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                body = json.loads(raw.decode("utf-8"))
                selections = body["selections"]
                excluded = _normalize_excluded(body.get("excluded_buckets"))
                edited = dict(body.get("edited_texts") or {})
            except Exception:
                self.send_json({"error": "invalid payload"}, HTTPStatus.BAD_REQUEST)
                return
            with lock:
                lifecycle["seen_client"] = True
                lifecycle["last_heartbeat"] = time.monotonic()
                lifecycle["bye_at"] = 0.0
                proto_doc = save_state(selections, excluded, edited)
            self.send_json({
                "ok": True,
                "neutral": len(proto_doc["neutral_anchors"]),
                "audit_buckets": {k: len(v) for k, v in proto_doc["audit_anchors"].items()},
                "audit_negative_buckets": {k: len(v) for k, v in proto_doc["audit_negative_anchors"].items()},
                "subsplit_buckets": {k: {sk: len(sv) for sk, sv in v.items()} for k, v in proto_doc["subsplit_anchors"].items()},
                "excluded_buckets": proto_doc["excluded_buckets"],
                "edited_labs_count": len(proto_doc["edited_labs"]),
                "prototypes_path": str(out_dir / "prototypes.json"),
            })

    chosen_port = port
    for p in (port, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", p))
                chosen_port = s.getsockname()[1]
                break
        except OSError:
            continue

    server = ThreadingHTTPServer(("127.0.0.1", chosen_port), Handler)
    server_holder["server"] = server

    stop_watch = threading.Event()
    if auto_exit:
        def watchdog() -> None:
            while not stop_watch.wait(1.0):
                with lock:
                    if lifecycle["shutdown_requested"]:
                        return
                    now = time.monotonic()
                    if lifecycle["seen_client"] and lifecycle["bye_at"] > 0 and (now - lifecycle["bye_at"]) >= bye_grace_sec:
                        lifecycle["shutdown_requested"] = True
                        trigger_shutdown("browser tab closed")
                        return
                    if lifecycle["seen_client"] and lifecycle["last_heartbeat"] > 0 and (now - lifecycle["last_heartbeat"]) >= 25.0:
                        lifecycle["shutdown_requested"] = True
                        trigger_shutdown("client heartbeat timeout")
                        return
        threading.Thread(target=watchdog, daemon=True).start()

    url = f"http://127.0.0.1:{chosen_port}/"
    print(f"Prototype Picker running at {url}", flush=True)
    print(f"Export target: {out_dir / 'prototypes.json'}", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        stop_watch.set()
        server.server_close()


def export_standalone_html(out_html: Path, candidates_doc: dict, base_dir: Path | None = None) -> None:
    """Write a self-contained static HTML picker that links directly to local WAV files."""
    doc_copy = json.loads(json.dumps(candidates_doc, ensure_ascii=False))
    ref_dir = base_dir.resolve() if base_dir else out_html.resolve().parent
    for b in doc_copy["buckets"]:
        for c in b["candidates"]:
            wp = Path(c["wav"]).resolve()
            try:
                rel = wp.relative_to(ref_dir).as_posix()
                c["audio_url"] = "/".join(quote(part) for part in rel.split("/"))
            except ValueError:
                c["audio_url"] = wp.as_uri()
    tpl = HTML_TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(doc_copy, ensure_ascii=False).replace("<", "\\u003c")
    inject = f"<script>\nwindow.__STANDALONE_DATA__ = {payload};\n</script>\n<script>"
    html = tpl.replace("<script>", inject, 1)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def _bat_path_expr(target: Path, bat_dir: Path) -> str:
    try:
        rel = target.resolve().relative_to(bat_dir.resolve())
        return "%~dp0" + str(rel).replace("/", "\\")
    except ValueError:
        return str(target.resolve())


def write_launcher_bat(
    launcher_path: Path,
    input_dir: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> Path:
    """Write a UTF-8 Windows .bat launcher (typically placed at <PROJECT> root)."""
    launcher_path = launcher_path.resolve()
    launcher_path.parent.mkdir(parents=True, exist_ok=True)
    bat_dir = launcher_path.parent
    script_path = Path(__file__).resolve()
    py_exe = Path(sys.executable).resolve()
    in_expr = _bat_path_expr(input_dir, bat_dir)
    out_expr = _bat_path_expr(out_dir, bat_dir)
    cmd_parts = [
        '"%PY%" -B -u -X utf8 "%SCRIPT%"',
        f'--input "{in_expr}"',
        f'--output "{out_expr}"',
        f"--per-bucket {args.per_bucket}",
        f"--neutral-count {args.neutral_count}",
        f"--min-sec {args.min_sec}",
        f"--max-sec {args.max_sec}",
        f"--min-bucket-size {args.min_bucket_size}",
        f"--port {args.port}",
    ]
    if args.tags:
        cmd_parts.append(f'--tags "{args.tags}"')
    if getattr(args, "decisions", None):
        cmd_parts.append(f'--decisions "{_bat_path_expr(args.decisions.resolve(), bat_dir)}"')
    if getattr(args, "audio_dir", None):
        cmd_parts.append(f'--audio-dir "{_bat_path_expr(args.audio_dir.resolve(), bat_dir)}"')
    if getattr(args, "include_review", False):
        cmd_parts.append("--include-review")
    if args.recursive:
        cmd_parts.append("--recursive")
    if args.no_auto_exit:
        cmd_parts.append("--no-auto-exit")
    lines = [
        "@echo off",
        "chcp 65001 >nul",
        "setlocal",
        "set PYTHONUTF8=1",
        f'set "PY={py_exe}"',
        f'set "SCRIPT={script_path}"',
        "echo 正在启动原型挑选工作台（关闭浏览器标签页或点右上角「完成并关闭」后本窗口自动退出）...",
        " ".join(cmd_parts),
        "if errorlevel 1 (",
        "  echo.",
        "  echo 启动失败，请查看上方报错信息。",
        "  pause",
        ")",
        "",
    ]
    launcher_path.write_bytes("\r\n".join(lines).encode("utf-8"))
    return launcher_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, help="Review pool dir/manifest (review.html, summary.csv, results.jsonl — zero WAV copy) or datasets/tts dir of WAV+LAB pairs")
    ap.add_argument("--decisions", type=Path, default=None, help="Optional speech review decisions.json to overlay onto a review pool (auto-loaded if present alongside --input)")
    ap.add_argument("--audio-dir", type=Path, default=None, help="Optional preprocessed audio root when manifest rows omit audio URLs (auto-detected from ancestor preprocessed/ dir)")
    ap.add_argument("--include-review", action="store_true", help="Also include status=review clips from a review pool (default: keep only)")
    ap.add_argument("--output", type=Path, required=True, help="Output directory for candidates.json, prototypes.json, and anchors_16k/")
    ap.add_argument("--tags", type=str, default="", help="Comma-separated tags to include (empty = auto all tags with >= min-bucket-size)")
    ap.add_argument("--per-bucket", type=int, default=20, help="Pre-selected candidate count per tag bucket (default: 20)")
    ap.add_argument("--neutral-count", type=int, default=12, help="Pre-selected closest-to-median neutral candidates (default: 12)")
    ap.add_argument("--min-sec", type=float, default=2.5, help="Golden prototype minimum duration in seconds (default: 2.5)")
    ap.add_argument("--max-sec", type=float, default=6.5, help="Golden prototype maximum duration in seconds (default: 6.5)")
    ap.add_argument("--min-bucket-size", type=int, default=1, help="Minimum raw clip count for a tag to appear in auto list (default: 1 so tiny mislabeled buckets can be excluded)")
    ap.add_argument("--recursive", action="store_true", help="Recursively scan subdirectories for WAV+LAB pairs")
    ap.add_argument("--prepare-only", action="store_true", help="Generate candidates.json and print strategy summary without starting web server")
    ap.add_argument("--export-html", type=Path, default=None, help="Also export a standalone static HTML picker linking directly to local WAVs")
    ap.add_argument("--apply-selections", type=Path, default=None, help="Convert a downloaded prototype_selections.json + candidates.json into prototypes.json & anchors_16k/")
    ap.add_argument("--apply-edits", action="store_true", help="Write edited_labs recorded in <output>/prototypes.json back to their source .lab files atomically (checks original_text and syncs summary.jsonl)")
    ap.add_argument("--force", action="store_true", help="With --apply-edits, bypass original_text mismatch guard")
    ap.add_argument("--output-dataset", type=Path, default=None, help="With --apply-edits, stage edits into a new dataset directory copy instead of modifying in place")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-auto-exit", action="store_true", help="Keep server running after browser tab closes")
    ap.add_argument("--write-launcher", type=Path, default=None, help="Write a double-clickable Windows .bat launcher (recommended at <PROJECT> root)")
    ap.add_argument("--only-launcher", action="store_true", help="Only write the .bat launcher without starting the server now")
    args = ap.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.apply_edits:
        proto_path = out_dir / "prototypes.json"
        if not proto_path.is_file():
            raise SystemExit(f"prototypes.json not found in {out_dir}")
        proto = json.loads(proto_path.read_text(encoding="utf-8"))
        raw_edits = proto.get("edited_labs") or []
        plan: list[tuple[str, Path, str, str]] = []
        conflicts: list[str] = []
        for item in raw_edits:
            cid = str(item.get("id") or "")
            lab_path = Path(item["source_lab"]).resolve()
            new_text = (item.get("new_text") or "").strip()
            orig_text = (item.get("original_text") or "").strip()
            if not new_text:
                conflicts.append(f"{cid}: empty new_text")
                continue
            if not lab_path.is_file():
                conflicts.append(f"{cid}: missing source lab {lab_path}")
                continue
            current_text = lab_path.read_text(encoding="utf-8-sig").strip()
            if not args.force and current_text != orig_text and current_text != new_text:
                conflicts.append(
                    f"{cid}: source .lab changed since prototype selection "
                    f"(expected {orig_text!r}, found {current_text!r})"
                )
                continue
            plan.append((cid, lab_path, orig_text, new_text))
        if conflicts:
            raise SystemExit("Refusing to apply stale edits:\n- " + "\n- ".join(conflicts))

        def _strip_tags(txt: str) -> str:
            return re.sub(r"\[[^\[\]\r\n]+\]", "", txt).strip()

        def _find_dataset_root(lab_p: Path) -> Path | None:
            for cand in (lab_p.parent, lab_p.parent.parent):
                if (cand / "summary.jsonl").is_file():
                    return cand
            return None

        target_map: dict[Path, Path] = {}
        staged_root: Path | None = None
        if args.output_dataset is not None:
            dst_dataset = args.output_dataset.resolve()
            if dst_dataset.exists():
                raise SystemExit(f"Target --output-dataset already exists: {dst_dataset}")
            roots = {r for _, lp, _, _ in plan if (r := _find_dataset_root(lp)) is not None}
            if len(roots) != 1:
                raise SystemExit("--output-dataset requires all edited_labs to belong to one dataset with summary.jsonl")
            src_root = next(iter(roots))
            dst_dataset.parent.mkdir(parents=True, exist_ok=True)
            tmp_dir = dst_dataset.parent / (dst_dataset.name + ".staging")
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            shutil.copytree(src_root, tmp_dir)
            staged_root = tmp_dir
            for _, lp, _, _ in plan:
                target_map[lp] = tmp_dir / lp.relative_to(src_root)

        applied = 0
        edits_by_summary: dict[Path, dict[str, str]] = {}
        try:
            for cid, lp, _, new_text in plan:
                write_lab = target_map.get(lp, lp)
                tmp = write_lab.with_suffix(".lab.tmp")
                tmp.write_text(new_text, encoding="utf-8")
                tmp.replace(write_lab)
                applied += 1
                ds_root = _find_dataset_root(write_lab)
                if ds_root is not None:
                    edits_by_summary.setdefault(ds_root / "summary.jsonl", {})[cid] = new_text

            manifests_updated = 0
            for summary_path, by_id in edits_by_summary.items():
                ds_root = summary_path.parent
                rows_out = []
                for raw_line in summary_path.read_text(encoding="utf-8-sig").splitlines():
                    if not raw_line.strip():
                        continue
                    row = json.loads(raw_line)
                    rid = str(row.get("id") or "")
                    if rid in by_id:
                        nt = by_id[rid]
                        if "annotated_text" in row:
                            row["annotated_text"] = nt
                        row["asr"] = _strip_tags(nt)
                    for key in ("audio", "lab"):
                        rel = row.get(key)
                        if rel and not (ds_root / rel).is_file():
                            raise SystemExit(f"Manifest integrity check failed: missing {rel} under {ds_root}")
                    rows_out.append(json.dumps(row, ensure_ascii=False))
                tmp_s = summary_path.with_suffix(".jsonl.tmp")
                tmp_s.write_text("\n".join(rows_out) + ("\n" if rows_out else ""), encoding="utf-8")
                tmp_s.replace(summary_path)
                manifests_updated += 1

            if staged_root is not None and args.output_dataset is not None:
                staged_root.replace(args.output_dataset.resolve())
                staged_root = None
        finally:
            if staged_root is not None and staged_root.exists():
                shutil.rmtree(staged_root, ignore_errors=True)

        print(f"Applied {applied} inline label edits (manifests updated: {manifests_updated}).")
        return

    if args.apply_selections:
        cand_path = out_dir / "candidates.json"
        if not cand_path.is_file():
            raise SystemExit(f"candidates.json not found in {out_dir}")
        doc = json.loads(cand_path.read_text(encoding="utf-8"))
        raw = json.loads(args.apply_selections.resolve().read_text(encoding="utf-8"))
        sels = raw.get("selections", raw)
        excl = _normalize_excluded(raw.get("excluded_buckets"))
        edits = dict(raw.get("edited_texts") or {})
        proto = export_prototypes(out_dir, doc, sels, excluded_buckets=excl, edited_texts=edits)
        print(
            f"Exported {out_dir / 'prototypes.json'} "
            f"(neutral={len(proto['neutral_anchors'])}, "
            f"audit_buckets={len(proto['audit_anchors'])}, "
            f"excluded_buckets={len(proto['excluded_buckets'])}, "
            f"edited_labs={len(proto['edited_labs'])}, "
            f"subsplit_buckets={len(proto['subsplit_anchors'])})"
        )
        return

    if not args.input:
        raise SystemExit("--input is required unless --apply-selections is used")

    clips, counts = scan_clips(
        args.input.resolve(),
        recursive=args.recursive,
        decisions=args.decisions,
        audio_dir=args.audio_dir,
        include_review=args.include_review,
    )
    if not clips:
        raise SystemExit(f"No valid WAV+LAB pairs or review manifest clips found in {args.input}")

    req_tags = [t.strip() for t in args.tags.split(",") if t.strip()] or None
    doc = select_candidates(
        clips,
        counts,
        requested_tags=req_tags,
        per_bucket=args.per_bucket,
        neutral_count=args.neutral_count,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        min_bucket_size=args.min_bucket_size,
    )
    doc["dataset_name"] = args.input.resolve().name

    (out_dir / "candidates.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Scanned {doc['total_clips']} clips -> pre-selected {len(doc['buckets'])} buckets into {out_dir / 'candidates.json'}")
    for b in doc["buckets"]:
        pct = b["ratio"] * 100
        strata = Counter(c["stratum"] for c in b["candidates"])
        print(f"  {b['display_name']:<26} total={b['total_count']:4d} ({pct:4.1f}%) | pool={b['pool_size']:3d} -> cands={len(b['candidates']):2d} | {dict(strata)}")

    if args.export_html:
        export_standalone_html(args.export_html.resolve(), doc)
        print(f"Exported standalone HTML picker -> {args.export_html.resolve()}")

    if args.write_launcher:
        bat = write_launcher_bat(args.write_launcher, args.input.resolve(), out_dir, args)
        print(f"Launcher written: {bat}")
        if args.only_launcher:
            return

    if args.prepare_only:
        return
    serve_picker(out_dir, doc, port=args.port, open_browser=not args.no_browser, auto_exit=not args.no_auto_exit)


if __name__ == "__main__":
    main()
