#!/usr/bin/env python3
"""Slice dereverberated *_singing_clean.wav masters at natural phrase boundaries.

Uses the bundled silence_slicer module and built-in ITU-R BS.1770-4 loudness
metering (with optional pyloudnorm acceleration). Outputs clean continuous
phrases plus clips_index.json for SVC/SVS training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_preparation import safe_stem, trim_long_silence  # noqa: E402
from silence_slicer import Slicer  # noqa: E402

try:
    import pyloudnorm as _pyln
except ImportError:
    _pyln = None


DEFAULTS = {
    "mode": "singing",
    "sample_rate": 44100,
    "threshold_dbfs": -38.0,
    "min_length_ms": 3000,
    "first_pause_ms": 300,
    "second_pause_ms": 150,
    "hop_ms": 10,
    "max_silence_kept_ms": 450,
    "extra_leading_ms": 150,
    "extra_trailing_ms": 300,
    "edge_silence_ms": 300,
    "min_seconds": 2.0,
    "ready_min_seconds": 3.0,
    "soft_max_seconds": 15.0,
    "hard_max_seconds": 18.0,
    "target_seconds": 11.0,
    "target_lufs": -18.0,
    "target_peak_db": -1.0,
    "quiet_lufs": -42.0,
    "block_size": 0.400,
    "subtype": "PCM_16",
    "planner": "dp",
    "stereo_mode": "auto",
    "cancellation_db": 12.0,
    "export_markers": True,
    "merge_short": False,
    "hard_cut": False,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _k_weighting_filters(sr: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Exact ITU-R BS.1770-4 K-weighting stage 1 (high-shelf) and stage 2 (RLB high-pass)."""
    # Stage 1: pre-filter high-shelf
    db_gain = 3.999843853973347
    f0 = 1681.974450955533
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (db_gain / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

    # Stage 2: RLB high-pass
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / sr)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2.0 * (k_hp * k_hp - 1.0) / a0_hp, (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp])
    return (b1, a1), (b2, a2)


def measure_lufs(audio: np.ndarray, sr: int, block_size: float = 0.400) -> float:
    """Measure ITU-R BS.1770-4 integrated loudness in LUFS for mono float audio."""
    if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-8:
        return float("-inf")
    samples = np.asarray(audio, dtype=np.float64)
    if _pyln is not None:
        try:
            return float(_pyln.Meter(sr, block_size=block_size).integrated_loudness(samples))
        except Exception:
            return float("-inf")

    block_samples = int(round(block_size * sr))
    step_samples = max(1, int(round(block_samples * 0.25)))
    if len(samples) < block_samples:
        return float("-inf")

    (b1, a1), (b2, a2) = _k_weighting_filters(sr)
    filtered = signal.lfilter(b1, a1, samples)
    filtered = signal.lfilter(b2, a2, filtered)

    n_blocks = 1 + (len(filtered) - block_samples) // step_samples
    if n_blocks <= 0:
        return float("-inf")
    csum = np.concatenate(([0.0], np.cumsum(filtered * filtered, dtype=np.float64)))
    starts = np.arange(n_blocks) * step_samples
    z = (csum[starts + block_samples] - csum[starts]) / block_samples
    with np.errstate(divide="ignore"):
        l_blocks = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-30))

    above_abs = z[l_blocks > -70.0]
    if above_abs.size == 0:
        return float("-inf")
    l_kg = -0.691 + 10.0 * math.log10(max(float(np.mean(above_abs)), 1e-30))
    above_rel = z[(l_blocks > -70.0) & (l_blocks > l_kg - 10.0)]
    if above_rel.size == 0:
        return float("-inf")
    return -0.691 + 10.0 * math.log10(max(float(np.mean(above_rel)), 1e-30))


def normalize_song_loudness(
    audio: np.ndarray, sr: int, target_lufs: float = -18.0, target_peak_db: float = -1.0, block_size: float = 0.400
) -> tuple[np.ndarray, float, float]:
    """Normalize an entire song uniformly to target LUFS with a peak ceiling (never per-clip)."""
    samples = np.asarray(audio, dtype=np.float64)
    src_lufs = measure_lufs(samples, sr, block_size=block_size)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak < 1e-8 or not math.isfinite(src_lufs):
        return samples.astype(np.float32), src_lufs, src_lufs

    limit = 10.0 ** (target_peak_db / 20.0)
    # Match FAP/Navigator order: peak-limit first, then LUFS shift, then peak clamp.
    scaled = samples * (limit / peak)
    mid_lufs = measure_lufs(scaled, sr, block_size=block_size)
    if math.isfinite(mid_lufs):
        gain = 10.0 ** ((target_lufs - mid_lufs) / 20.0)
        scaled = scaled * gain
        post_peak = float(np.max(np.abs(scaled)))
        if post_peak > limit:
            scaled = scaled * (limit / post_peak)
    dst_lufs = measure_lufs(scaled, sr, block_size=block_size)
    return scaled.astype(np.float32), src_lufs, dst_lufs


def _different_stereo_content(frame: np.ndarray, sr: int) -> bool:
    """Detect genuinely distinct L/R vocal content over a short stereo frame."""
    taper = np.hanning(len(frame) + 2)[1:-1, None]
    centered = (frame.astype(np.float64) - frame.mean(axis=0, dtype=np.float64)) * taper
    energy = float(np.linalg.norm(centered, axis=0).prod())
    if energy <= 1e-18 or abs(float(centered[:, 0] @ centered[:, 1])) >= 0.55 * energy:
        return False
    spectrum = np.fft.rfft(centered, n=2 * len(frame), axis=0)
    magnitude = np.abs(spectrum)
    mag_norm = float(np.linalg.norm(magnitude, axis=0).prod())
    if mag_norm <= 1e-18 or float(magnitude[:, 0] @ magnitude[:, 1]) >= 0.80 * mag_norm:
        return False
    correlation = np.fft.irfft(spectrum[:, 0].conj() * spectrum[:, 1])
    lag = min(len(frame) - 1, round(sr * 0.02))
    nearby_peak = float(np.abs(correlation[: lag + 1]).max())
    if lag:
        nearby_peak = max(nearby_peak, float(np.abs(correlation[-lag:]).max()))
    return nearby_peak < 0.55 * energy


def prepare_mono_waveform(
    raw: np.ndarray, sr: int, stereo_mode: str = "auto", cancellation_db: float = 12.0
) -> tuple[np.ndarray, dict]:
    """Convert raw audio to mono with phase-cancellation guard and distinct-channel warning."""
    if raw.ndim != 2 or raw.shape[0] == 0:
        raise ValueError("Expected nonempty 2D audio array (frames, channels)")
    if not math.isfinite(cancellation_db) or cancellation_db <= 0:
        raise ValueError("cancellation_db must be positive and finite")

    channels = int(raw.shape[1])
    if channels == 1:
        return np.ascontiguousarray(raw[:, 0], dtype=np.float32), {
            "channels": 1,
            "method": "mono",
            "worst_mix_loss_db": 0.0,
            "distinct_stereo_seconds": 0.0,
        }

    if channels > 2:
        if stereo_mode == "left":
            return np.ascontiguousarray(raw[:, 0], dtype=np.float32), {
                "channels": channels,
                "method": "left",
                "worst_mix_loss_db": None,
                "distinct_stereo_seconds": 0.0,
            }
        if stereo_mode == "right":
            return np.ascontiguousarray(raw[:, 1], dtype=np.float32), {
                "channels": channels,
                "method": "right",
                "worst_mix_loss_db": None,
                "distinct_stereo_seconds": 0.0,
            }
        if stereo_mode == "average":
            return np.ascontiguousarray(np.mean(raw, axis=1, dtype=np.float32), dtype=np.float32), {
                "channels": channels,
                "method": "average",
                "worst_mix_loss_db": None,
                "distinct_stereo_seconds": 0.0,
            }
        raise ValueError(
            f"Expected 1 or 2 channels, got {channels}; specify --stereo-mode left, right, or average explicitly"
        )

    left = raw[:, 0].astype(np.float64, copy=False)
    right = raw[:, 1].astype(np.float64, copy=False)
    average = 0.5 * (left + right)
    win = max(1, round(sr * 0.1))
    n_frames = len(raw)

    # Check if one channel is completely silent across the entire recording.
    l_energy = float(np.dot(left, left))
    r_energy = float(np.dot(right, right))
    max_ch_energy = max(l_energy, r_energy)
    if stereo_mode == "auto" and max_ch_energy > 0.0:
        if r_energy <= max_ch_energy * 1e-8:
            return np.ascontiguousarray(raw[:, 0], dtype=np.float32), {
                "channels": 2,
                "method": "left_only_active",
                "worst_mix_loss_db": 0.0,
                "distinct_stereo_seconds": 0.0,
            }
        if l_energy <= max_ch_energy * 1e-8:
            return np.ascontiguousarray(raw[:, 1], dtype=np.float32), {
                "channels": 2,
                "method": "right_only_active",
                "worst_mix_loss_db": 0.0,
                "distinct_stereo_seconds": 0.0,
            }

    # 100 ms window scan for phase cancellation and sustained distinct stereo content.
    starts = list(range(0, n_frames, win))
    ref_powers: list[float] = []
    mix_powers: list[float] = []
    ch_vars = np.empty((len(starts), 2), dtype=np.float64)
    for idx, start in enumerate(starts):
        end = min(n_frames, start + win)
        seg_l = left[start:end]
        seg_r = right[start:end]
        seg_m = average[start:end]
        ref_powers.append(0.5 * (float(np.dot(seg_l, seg_l)) + float(np.dot(seg_r, seg_r))))
        mix_powers.append(float(np.dot(seg_m, seg_m)))
        ch_vars[idx, 0] = float(np.var(seg_l))
        ch_vars[idx, 1] = float(np.var(seg_r))

    peak_ref = max(ref_powers, default=0.0)
    ratios = [
        mix_p / ref_p
        for ref_p, mix_p in zip(ref_powers, mix_powers)
        if ref_p > 0.0 and ref_p >= peak_ref * 1e-4
    ]
    worst_ratio = min(ratios, default=1.0)
    worst_loss_db = None if worst_ratio <= 1e-12 else round(max(0.0, float(-10.0 * math.log10(worst_ratio))), 2)

    distinct_seconds = 0.0
    max_var = float(ch_vars.max()) if ch_vars.size else 0.0
    if max_var > 0.0:
        active_ch = (ch_vars > 0.0) & (ch_vars >= max_var * 1e-4)
        if active_ch.any(axis=0).all():
            run_frames = 0
            for idx, start in enumerate(starts):
                end = min(n_frames, start + win)
                l_act, r_act = bool(active_ch[idx, 0]), bool(active_ch[idx, 1])
                is_distinct = False
                if l_act != r_act:
                    is_distinct = True
                elif l_act and r_act and end - start >= 16:
                    is_distinct = _different_stereo_content(raw[start:end], sr)
                if is_distinct:
                    run_frames += end - start
                else:
                    if run_frames / sr >= 5.0:
                        distinct_seconds += run_frames / sr
                    run_frames = 0
            if run_frames / sr >= 5.0:
                distinct_seconds += run_frames / sr

    meta: dict = {
        "channels": 2,
        "worst_mix_loss_db": worst_loss_db,
        "distinct_stereo_seconds": round(distinct_seconds, 2),
    }
    if distinct_seconds >= 5.0:
        meta["stereo_distinct_channels_warning"] = True

    if stereo_mode == "left":
        meta["method"] = "left"
        return np.ascontiguousarray(raw[:, 0], dtype=np.float32), meta
    if stereo_mode == "right":
        meta["method"] = "right"
        return np.ascontiguousarray(raw[:, 1], dtype=np.float32), meta
    if stereo_mode == "average":
        meta["method"] = "average"
        return np.ascontiguousarray(average, dtype=np.float32), meta

    cancelled = worst_ratio <= 1e-12 or (worst_loss_db is not None and worst_loss_db >= cancellation_db)
    if cancelled:
        meta["method"] = "left_anti_cancellation"
        return np.ascontiguousarray(raw[:, 0], dtype=np.float32), meta

    meta["method"] = "average"
    return np.ascontiguousarray(average, dtype=np.float32), meta


def write_audition_markers_csv(
    marker_path: Path, master_name: str, sr: int, clips: list[dict], stereo_method: str | None = None
) -> None:
    """Export tab-separated Adobe Audition / Reaper Cue markers in master sample coordinates."""
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    temp = marker_path.with_suffix(marker_path.suffix + ".partial")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("Name", "Start", "Duration", "Time Format", "Type", "Description"))
        for clip in sorted(clips, key=lambda c: (c["begin_frame"], c["end_frame"])):
            desc = f"{master_name} [{clip['category']}]"
            if stereo_method and stereo_method not in {"mono", "average"}:
                desc = f"{desc} ({stereo_method})"
            writer.writerow(
                (
                    clip["id"],
                    int(clip["begin_frame"]),
                    int(clip["end_frame"]) - int(clip["begin_frame"]),
                    f"{sr} Hz",
                    "Cue",
                    desc,
                )
            )
    temp.replace(marker_path)


def metrics(audio: np.ndarray) -> tuple[float, float]:
    if len(audio) == 0:
        return 0.0, 0.0
    if not np.isfinite(audio).all():
        raise ValueError("Non-finite source samples")
    peak = float(np.max(np.abs(audio)))
    rms = math.sqrt(float(np.mean(np.square(audio, dtype=np.float64))))
    return peak, rms


def _pause_runs(audio: np.ndarray, sr: int, threshold_dbfs: float, minimum_ms: int) -> list[tuple[int, float, float, float]]:
    import librosa

    hop = round(sr * 0.01)
    rms = librosa.feature.rms(y=audio, frame_length=4 * hop, hop_length=hop)[0]
    silent = rms < 10.0 ** (threshold_dbfs / 20.0)
    edges = np.diff(np.concatenate(([False], silent, [False])).astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    required = math.ceil(minimum_ms / 10)
    neigh = round(2.0 / 0.01)
    runs = []
    for a, b in zip(starts, ends):
        a, b = int(a), int(b)
        if b - a < required or a <= 0 or b >= len(rms):
            continue
        lo = a + 2 if (b - a) >= 5 else a + 1
        hi = b - 1 if (b - a) >= 5 else b
        valley = (lo + int(np.argmin(rms[lo:hi]))) if hi > lo else (a + b) // 2
        valley_rms = float(rms[valley])
        local_med = float(np.median(rms[max(0, valley - neigh) : min(len(rms), valley + neigh + 1)]))
        runs.append((valley * hop, (b - a) * 0.01, valley_rms, local_med))
    return runs


def _rms_to_dbfs(value: float) -> float:
    return round(20.0 * math.log10(max(value, 1e-12)), 2)


def _build_cut_evidence(
    left_node: tuple[int, float, float, float] | None,
    right_node: tuple[int, float, float, float] | None,
) -> tuple[dict, bool]:
    """Summarize interior pause cut evidence and flag weak valleys near singing."""
    evidence: dict = {}
    weak_valley = False
    if left_node is not None:
        _, pause_sec, v_rms, med_rms = left_node
        evidence["left_pause_ms"] = round(pause_sec * 1000.0, 1)
        evidence["left_valley_dbfs"] = _rms_to_dbfs(v_rms)
        if med_rms > 0.0 and (v_rms / med_rms) > 0.7:
            weak_valley = True
    if right_node is not None:
        _, pause_sec, v_rms, med_rms = right_node
        evidence["right_pause_ms"] = round(pause_sec * 1000.0, 1)
        evidence["right_valley_dbfs"] = _rms_to_dbfs(v_rms)
        if med_rms > 0.0 and (v_rms / med_rms) > 0.7:
            weak_valley = True
    return evidence, weak_valley


def _split_long_singing(
    audio: np.ndarray,
    sr: int,
    begin: int,
    end: int,
    *,
    soft_max_seconds: float,
    hard_max_seconds: float,
    target_seconds: float,
    min_piece_seconds: float,
    second_pause_ms: int,
    threshold_dbfs: float,
    planner: str = "dp",
) -> list[tuple[int, int, bool, bool, dict, bool]]:
    """Split only clips exceeding hard_max_seconds at true pauses; never force-cut.

    Returns list of (a, b, is_long_review, brief_pause_at_right, cut_evidence, weak_valley).
    """
    hard_frames = round(hard_max_seconds * sr)
    target_frames = round(target_seconds * sr)
    min_piece_frames = round(min_piece_seconds * sr)
    if end - begin <= hard_frames:
        return [(begin, end, False, False, {}, False)]

    pauses = [
        (begin + pos, duration, v_rms, med_rms)
        for pos, duration, v_rms, med_rms in _pause_runs(audio[begin:end], sr, threshold_dbfs, second_pause_ms)
    ]

    if planner == "greedy":
        pieces: list[tuple[int, int, bool, bool, dict, bool]] = []
        current = begin
        prev_cut_node: tuple[int, float, float, float] | None = None
        while end - current > hard_frames:
            available = [
                item
                for item in pauses
                if current + min_piece_frames <= item[0] <= current + hard_frames
                and end - item[0] >= min_piece_frames
            ]
            if not available:
                ev, weak = _build_cut_evidence(prev_cut_node, None)
                pieces.append((current, end, True, False, ev, weak))
                return pieces
            strong = [item for item in available if item[1] >= 0.25]
            chosen = min(strong or available, key=lambda item: abs(item[0] - current - target_frames))
            ev, weak = _build_cut_evidence(prev_cut_node, chosen)
            pieces.append((current, chosen[0], False, chosen[1] < 0.25, ev, weak))
            current = chosen[0]
            prev_cut_node = chosen
        ev, weak = _build_cut_evidence(prev_cut_node, None)
        pieces.append((current, end, False, False, ev, weak))
        return pieces

    # Global lexicographic DP strictly over true breath/silence pauses (zero hard cuts).
    interior = [
        item for item in pauses if begin + min_piece_frames <= item[0] <= end - min_piece_frames
    ]
    if not interior:
        return [(begin, end, True, False, {}, False)]

    nodes: list[tuple[int, float, float, float] | None] = [None, *interior, None]
    positions = [begin, *(item[0] for item in interior), end]
    k_last = len(nodes) - 1

    best_cost: list[tuple[float, float, int, float, float] | None] = [None] * (k_last + 1)
    parent: list[int] = [-1] * (k_last + 1)
    best_cost[0] = (0.0, 0.0, 0, 0.0, 0.0)

    for j in range(1, k_last + 1):
        node_j = nodes[j]
        is_interior = node_j is not None
        brief_inc = 1 if (is_interior and node_j[1] < 0.25) else 0
        rms_inc = node_j[2] if is_interior else 0.0
        for i in range(j):
            prev = best_cost[i]
            if prev is None:
                continue
            seg_frames = positions[j] - positions[i]
            if seg_frames < min_piece_frames:
                continue
            seg_sec = seg_frames / sr
            hard_ov = round(max(0.0, seg_sec - hard_max_seconds), 6)
            soft_ov = round(max(0.0, seg_sec - soft_max_seconds), 6)
            target_dist = round(abs(seg_sec - target_seconds), 6)
            cand = (
                round(prev[0] + hard_ov, 6),
                round(prev[1] + soft_ov, 6),
                prev[2] + brief_inc,
                round(prev[3] + rms_inc, 8),
                round(prev[4] + target_dist, 6),
            )
            if best_cost[j] is None or cand < best_cost[j]:
                best_cost[j] = cand
                parent[j] = i

    # Reconstruct optimal true-pause path from 0 to k_last.
    path_indices = [k_last]
    cur = k_last
    while cur > 0:
        cur = parent[cur]
        if cur < 0:
            return [(begin, end, True, False, {}, False)]
        path_indices.append(cur)
    path_indices.reverse()

    pieces = []
    for idx_a, idx_b in zip(path_indices, path_indices[1:]):
        a, b = positions[idx_a], positions[idx_b]
        left_node = nodes[idx_a]
        right_node = nodes[idx_b]
        is_long_review = (b - a) > hard_frames
        brief_pause = right_node is not None and right_node[1] < 0.25
        ev, weak = _build_cut_evidence(left_node, right_node)
        pieces.append((a, b, is_long_review, brief_pause, ev, weak))
    return pieces


def segment_singing_audio(
    audio: np.ndarray,
    sr: int,
    *,
    threshold_dbfs: float = DEFAULTS["threshold_dbfs"],
    min_length_ms: int = DEFAULTS["min_length_ms"],
    first_pause_ms: int = DEFAULTS["first_pause_ms"],
    second_pause_ms: int = DEFAULTS["second_pause_ms"],
    max_silence_kept_ms: int = DEFAULTS["max_silence_kept_ms"],
    extra_leading_ms: int = DEFAULTS["extra_leading_ms"],
    extra_trailing_ms: int = DEFAULTS["extra_trailing_ms"],
    edge_silence_ms: int = DEFAULTS["edge_silence_ms"],
    min_seconds: float = DEFAULTS["min_seconds"],
    ready_min_seconds: float = DEFAULTS["ready_min_seconds"],
    soft_max_seconds: float = DEFAULTS["soft_max_seconds"],
    hard_max_seconds: float = DEFAULTS["hard_max_seconds"],
    target_seconds: float = DEFAULTS["target_seconds"],
    quiet_lufs: float = DEFAULTS["quiet_lufs"],
    planner: str = DEFAULTS["planner"],
) -> dict:
    """Plan singing-voice slices without forced hard cuts or cross-silence merging."""
    if not isinstance(audio, np.ndarray) or audio.ndim != 1 or len(audio) == 0 or sr <= 0:
        raise ValueError("Expected nonempty mono float audio and positive sample rate")
    if not (0 < min_seconds <= ready_min_seconds <= target_seconds <= soft_max_seconds <= hard_max_seconds <= 60.0):
        raise ValueError("Invalid singing duration bounds")
    if not (50 <= second_pause_ms <= first_pause_ms <= 3000):
        raise ValueError("Invalid pause durations")
    if not (-80.0 <= threshold_dbfs <= -10.0):
        raise ValueError("Invalid threshold_dbfs")

    metrics(audio)
    slicer = Slicer(
        sr=sr,
        threshold=threshold_dbfs,
        min_length=min_length_ms,
        min_interval=first_pause_ms,
        hop_size=10,
        max_sil_kept=max_silence_kept_ms,
    )
    chunks = slicer.slice(audio)
    raw_bounds: list[tuple[int, int]] = []
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        if not np.shares_memory(chunk, audio):
            raise ValueError("Slicer returned a copied chunk; source mapping unsafe")
        begin = (chunk.ctypes.data - audio.ctypes.data) // audio.itemsize
        end = begin + len(chunk)
        raw_bounds.append((begin, end))

    raw_bounds = trim_long_silence(
        audio, sr, raw_bounds, threshold=threshold_dbfs, min_gap_ms=max(first_pause_ms, 500), edge_ms=edge_silence_ms
    )

    min_frames = math.ceil(min_seconds * sr)
    ready_min_frames = math.ceil(ready_min_seconds * sr)
    soft_max_frames = round(soft_max_seconds * sr)
    lead_pad = round(extra_leading_ms * sr / 1000.0)
    trail_pad = round(extra_trailing_ms * sr / 1000.0)

    clips: list[dict] = []
    discarded_short: list[dict] = []
    discarded_quiet: list[dict] = []

    for idx, (begin, end) in enumerate(raw_bounds):
        left_limit = (raw_bounds[idx - 1][1] + begin) // 2 if idx > 0 else 0
        right_limit = (end + raw_bounds[idx + 1][0]) // 2 if idx + 1 < len(raw_bounds) else len(audio)
        padded_begin = max(left_limit, begin - lead_pad)
        padded_end = min(right_limit, end + trail_pad)

        pieces = _split_long_singing(
            audio,
            sr,
            padded_begin,
            padded_end,
            soft_max_seconds=soft_max_seconds,
            hard_max_seconds=hard_max_seconds,
            target_seconds=target_seconds,
            min_piece_seconds=ready_min_seconds,
            second_pause_ms=second_pause_ms,
            threshold_dbfs=threshold_dbfs,
            planner=planner,
        )
        for k, (a, b, is_long_review, brief_pause, cut_evidence, weak_valley) in enumerate(pieces):
            if b - a < min_frames:
                discarded_short.append({"begin_frame": a, "end_frame": b, "duration_seconds": round((b - a) / sr, 3)})
                continue
            segment = audio[a:b]
            clip_lufs = measure_lufs(segment, sr)
            peak, rms = metrics(segment)
            if not math.isfinite(clip_lufs) or clip_lufs < quiet_lufs:
                discarded_quiet.append(
                    {
                        "begin_frame": a,
                        "end_frame": b,
                        "duration_seconds": round((b - a) / sr, 3),
                        "lufs": None if not math.isfinite(clip_lufs) else round(clip_lufs, 2),
                    }
                )
                continue
            flags: list[str] = []
            if b - a < ready_min_frames:
                flags.append("short_under_3s")
            if is_long_review:
                flags.append("long_no_safe_pause")
            elif b - a > soft_max_frames:
                flags.append("soft_buffer_15_to_18s")
            if brief_pause or (k > 0 and pieces[k - 1][3]):
                flags.append("boundary_pause_under_250ms")
            if weak_valley:
                flags.append("weak_valley_near_singing")

            category = "review_long" if is_long_review else ("review_short" if b - a < ready_min_frames else "ready")
            clip_row = {
                "begin_frame": a,
                "end_frame": b,
                "start_seconds": round(a / sr, 3),
                "end_seconds": round(b / sr, 3),
                "duration_seconds": round((b - a) / sr, 3),
                "lufs": round(clip_lufs, 2),
                "peak": round(peak, 6),
                "rms": round(rms, 6),
                "category": category,
                "flags": flags,
            }
            if cut_evidence:
                clip_row["cut_evidence"] = cut_evidence
            clips.append(clip_row)

    clips.sort(key=lambda item: (item["begin_frame"], item["end_frame"]))
    return {
        "clips": clips,
        "discarded_short_intervals": discarded_short,
        "discarded_quiet_intervals": discarded_quiet,
        "kept_seconds": round(sum(c["duration_seconds"] for c in clips), 2),
    }


def discover_masters(input_path: Path, pattern: str | None = None, file_stems: list[str] | None = None) -> list[Path]:
    """Select S3 outputs only. A shared folder may also contain TTS-only masters."""
    suffix = "_singing_clean"
    if input_path.is_file():
        candidates = [input_path]
    elif pattern:
        candidates = sorted(p for p in input_path.glob(pattern) if p.is_file())
    else:
        search_dirs = [input_path] + [
            d for d in sorted(input_path.iterdir()) if d.is_dir() and d.name not in {"clips", "suspected_other", "singing"}
        ]
        candidates = [p for folder in search_dirs for p in sorted(folder.glob(f"*{suffix}.wav")) if p.is_file()]

    masters = [p for p in candidates if p.suffix.lower() == ".wav" and p.stem.endswith(suffix)]
    if file_stems:
        wanted = set(file_stems)
        found = set()
        selected = []
        for path in masters:
            matches = wanted.intersection({path.stem, path.stem.removesuffix(suffix)})
            if matches:
                selected.append(path)
                found.update(matches)
        missing = wanted - found
        if missing:
            raise SystemExit("Missing S3 dereverberated masters (*_singing_clean.wav): " + ", ".join(sorted(missing)))
        return selected
    return masters


def resolve_output_root(master: Path, output_arg: Path | None) -> Path:
    return output_arg.resolve() if output_arg else (master.parent.resolve() / "singing")


def process_master(master: Path, args: argparse.Namespace) -> dict:
    raw, sr = sf.read(str(master), always_2d=True, dtype="float32")
    mono, stereo_meta = prepare_mono_waveform(
        raw,
        sr,
        stereo_mode=getattr(args, "stereo_mode", DEFAULTS["stereo_mode"]),
        cancellation_db=getattr(args, "cancellation_db", DEFAULTS["cancellation_db"]),
    )
    if stereo_meta.get("method") == "left_anti_cancellation":
        print(
            f"WARNING {master.name}: stereo mix cancellation detected "
            f"(worst_mix_loss_db={stereo_meta['worst_mix_loss_db']}); using left channel",
            flush=True,
        )
    if stereo_meta.get("stereo_distinct_channels_warning"):
        print(
            f"WARNING {master.name}: L/R channels contain {stereo_meta['distinct_stereo_seconds']}s "
            "of distinct stereo content; inspect channels or pass --stereo-mode left/right if split tracks",
            flush=True,
        )
    if args.no_normalize:
        work = np.ascontiguousarray(mono, dtype=np.float32)
        src_lufs = measure_lufs(work, sr)
        dst_lufs = src_lufs
    else:
        work, src_lufs, dst_lufs = normalize_song_loudness(
            mono, sr, target_lufs=args.target_lufs, target_peak_db=args.target_peak_db
        )
        work = np.ascontiguousarray(work, dtype=np.float32)

    plan = segment_singing_audio(
        work,
        sr,
        threshold_dbfs=args.threshold,
        min_length_ms=args.min_length_ms,
        first_pause_ms=args.first_pause_ms,
        second_pause_ms=args.second_pause_ms,
        max_silence_kept_ms=args.max_silence_kept_ms,
        extra_leading_ms=args.extra_leading_ms,
        extra_trailing_ms=args.extra_trailing_ms,
        edge_silence_ms=args.edge_silence_ms,
        min_seconds=args.min_seconds,
        ready_min_seconds=args.ready_min_seconds,
        soft_max_seconds=args.soft_max_seconds,
        hard_max_seconds=args.hard_max_seconds,
        target_seconds=args.target_seconds,
        quiet_lufs=args.quiet_lufs,
        planner=getattr(args, "planner", DEFAULTS["planner"]),
    )

    out_root = resolve_output_root(master, args.output)
    clips_dir = out_root / "clips"
    stem = safe_stem(master.stem.removesuffix("_singing_clean"))
    written_records = []
    markers_name = None
    if not args.dry_run:
        clips_dir.mkdir(parents=True, exist_ok=True)
        for idx, clip in enumerate(plan["clips"], start=1):
            filename = f"{stem}_{idx:05d}.wav"
            target = clips_dir / filename
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite existing clip: {target}")
            samples = work[clip["begin_frame"] : clip["end_frame"]]
            temp = target.with_suffix(".partial.wav")
            sf.write(str(temp), samples, sr, subtype=args.subtype)
            temp.replace(target)
            written_records.append({"id": f"{stem}_{idx:05d}", "path": f"clips/{filename}", **clip})
        if not getattr(args, "no_markers", False) and written_records:
            markers_name = f"{stem}_markers.csv"
            write_audition_markers_csv(
                out_root / markers_name,
                master.name,
                sr,
                written_records,
                stereo_method=stereo_meta.get("method"),
            )
    else:
        for idx, clip in enumerate(plan["clips"], start=1):
            filename = f"{stem}_{idx:05d}.wav"
            written_records.append({"id": f"{stem}_{idx:05d}", "path": f"clips/{filename}", **clip})

    return {
        "source_master": master.name,
        "source_path": str(master.resolve()),
        "source_sha256": sha256_file(master),
        "sample_rate": sr,
        "source_frames": len(work),
        "stereo_mix": stereo_meta,
        "normalized": not args.no_normalize,
        "src_lufs": None if not math.isfinite(src_lufs) else round(src_lufs, 2),
        "dst_lufs": None if not math.isfinite(dst_lufs) else round(dst_lufs, 2),
        "subtype": args.subtype,
        "markers_csv": markers_name,
        "clips": written_records,
        "counts": {
            "total": len(written_records),
            "ready": sum(1 for c in written_records if c["category"] == "ready"),
            "review_short": sum(1 for c in written_records if c["category"] == "review_short"),
            "review_long": sum(1 for c in written_records if c["category"] == "review_long"),
            "dropped_short": len(plan["discarded_short_intervals"]),
            "dropped_quiet": len(plan["discarded_quiet_intervals"]),
        },
        "kept_seconds": plan["kept_seconds"],
        "discarded_short_intervals": plan["discarded_short_intervals"],
        "discarded_quiet_intervals": plan["discarded_quiet_intervals"],
    }


def _excluded_intervals(source: dict) -> list[tuple[int, int, str]]:
    intervals: list[tuple[int, int, str]] = []
    for row in source.get("removed_clips", []):
        reason = str(row.get("reason") or "removed_clip")
        if reason.startswith("merged_into_"):
            continue
        if "begin_frame" in row and "end_frame" in row:
            intervals.append((int(row["begin_frame"]), int(row["end_frame"]), reason))
    for row in source.get("removed_from_primary_clips", []):
        if "begin_frame" in row and "end_frame" in row:
            intervals.append((int(row["begin_frame"]), int(row["end_frame"]), str(row.get("reason") or "excluded")))
    for row in source.get("excluded_intervals", []):
        if "begin_frame" in row and "end_frame" in row:
            intervals.append((int(row["begin_frame"]), int(row["end_frame"]), str(row.get("reason") or "excluded")))
    return intervals


def _check_no_excluded_between(source: dict, left: dict, right: dict) -> None:
    span_begin = int(left["begin_frame"])
    span_end = int(right["end_frame"])
    for eb, ee, reason in _excluded_intervals(source):
        if eb < span_end and ee > span_begin:
            raise SystemExit(
                f"Cannot revise across excluded interval [{eb}, {ee}) ({reason}) "
                f"between {left['id']} and {right['id']}."
            )


def _load_index_and_pair(folder: Path, left_id: str, right_id: str) -> tuple[Path, dict, dict, int]:
    index_path = folder / "clips_index.json"
    if not index_path.is_file():
        raise SystemExit(f"clips_index.json not found under: {folder}")
    data = json.loads(index_path.read_text(encoding="utf-8-sig"))
    if data.get("mode") != "singing":
        raise SystemExit(f"Expected singing clips_index.json, got mode={data.get('mode')!r}")

    for source in data.get("sources", []):
        clips = source.get("clips", [])
        for idx in range(len(clips) - 1):
            if clips[idx].get("id") == left_id and clips[idx + 1].get("id") == right_id:
                left, right = clips[idx], clips[idx + 1]
                if not (0 <= left["begin_frame"] < left["end_frame"] <= right["begin_frame"] < right["end_frame"]):
                    raise SystemExit("Selected clips do not have valid non-overlapping source frame order.")
                return index_path, data, source, idx

    raise SystemExit(f"Consecutive clip pair ({left_id}, {right_id}) not found in {index_path}")


def _reconstruct_work_audio(source: dict, settings: dict) -> tuple[np.ndarray, int]:
    master = Path(source["source_path"])
    if not master.is_file():
        raise SystemExit(f"Source master WAV missing: {master}")
    if sha256_file(master) != source.get("source_sha256"):
        raise SystemExit(f"Source master SHA256 mismatch (file changed since slicing): {master}")

    raw, sr = sf.read(str(master), always_2d=True, dtype="float32")
    if sr != int(source["sample_rate"]):
        raise SystemExit(f"Sample rate mismatch: expected {source['sample_rate']}, found {sr}")

    stereo_method = (source.get("stereo_mix") or {}).get("method", "mono")
    mode_map = {
        "mono": "auto",
        "average": "average",
        "left": "left",
        "right": "right",
        "left_anti_cancellation": "left",
        "left_only_active": "left",
        "right_only_active": "right",
    }
    mono, _ = prepare_mono_waveform(
        raw,
        sr,
        stereo_mode=mode_map.get(stereo_method, "auto"),
        cancellation_db=float(settings.get("cancellation_db", DEFAULTS["cancellation_db"])),
    )

    if source.get("normalized", True):
        target_lufs = settings.get("target_lufs", DEFAULTS["target_lufs"])
        target_peak = settings.get("target_peak_db", DEFAULTS["target_peak_db"])
        work, _, _ = normalize_song_loudness(mono, sr, target_lufs=float(target_lufs), target_peak_db=float(target_peak))
    else:
        work = mono
    work = np.ascontiguousarray(work, dtype=np.float32)
    if len(work) != int(source["source_frames"]):
        raise SystemExit(f"Master frame count mismatch: expected {source['source_frames']}, found {len(work)}")
    return work, sr


def _classify_revised_clip(begin: int, end: int, work: np.ndarray, sr: int, settings: dict, *, allow_quiet: bool) -> dict:
    min_seconds = float(settings.get("min_seconds", DEFAULTS["min_seconds"]))
    ready_min_seconds = float(settings.get("ready_min_seconds", DEFAULTS["ready_min_seconds"]))
    soft_max_seconds = float(settings.get("soft_max_seconds", DEFAULTS["soft_max_seconds"]))
    hard_max_seconds = float(settings.get("hard_max_seconds", DEFAULTS["hard_max_seconds"]))
    quiet_lufs = float(settings.get("quiet_lufs", DEFAULTS["quiet_lufs"]))

    dur = (end - begin) / sr
    if dur < min_seconds:
        raise SystemExit(f"Revised clip duration {dur:.3f}s is below min_seconds={min_seconds}s")

    segment = work[begin:end]
    clip_lufs = measure_lufs(segment, sr)
    peak, rms = metrics(segment)
    if not allow_quiet and (not math.isfinite(clip_lufs) or clip_lufs < quiet_lufs):
        raise SystemExit(
            f"Revised clip LUFS ({clip_lufs}) is below quiet_lufs={quiet_lufs}; pass --allow-quiet to override"
        )

    flags: list[str] = ["cut_revised"]
    if dur < ready_min_seconds:
        flags.append("short_under_3s")
    if dur > hard_max_seconds:
        flags.append("long_over_hard_max")
        category = "review_long"
    elif dur < ready_min_seconds:
        category = "review_short"
    else:
        if dur > soft_max_seconds:
            flags.append("soft_buffer_15_to_18s")
        category = "ready"

    return {
        "begin_frame": int(begin),
        "end_frame": int(end),
        "start_seconds": round(begin / sr, 3),
        "end_seconds": round(end / sr, 3),
        "duration_seconds": round(dur, 3),
        "lufs": None if not math.isfinite(clip_lufs) else round(clip_lufs, 2),
        "peak": round(peak, 6),
        "rms": round(rms, 6),
        "category": category,
        "flags": flags,
    }


def _recompute_counts(source: dict) -> None:
    clips = source.get("clips", [])
    source["kept_seconds"] = round(sum(float(c["duration_seconds"]) for c in clips), 2)
    counts = source.setdefault("counts", {})
    counts["total"] = len(clips)
    counts["ready"] = sum(1 for c in clips if c.get("category") == "ready")
    counts["review_short"] = sum(1 for c in clips if c.get("category") == "review_short")
    counts["review_long"] = sum(1 for c in clips if c.get("category") == "review_long")
    counts["dropped_short"] = len(source.get("discarded_short_intervals", []))
    counts["dropped_quiet"] = len(source.get("discarded_quiet_intervals", []))


def cmd_inspect(args: argparse.Namespace) -> None:
    folder = args.folder.resolve()
    _, data, source, idx = _load_index_and_pair(folder, args.left, args.right)
    settings = data.get("settings", {})
    work, sr = _reconstruct_work_audio(source, settings)
    left = source["clips"][idx]
    right = source["clips"][idx + 1]

    win_frames = round(args.window_ms * sr / 1000.0)
    win_begin = max(int(left["begin_frame"]), int(left["end_frame"]) - win_frames)
    win_end = min(int(right["end_frame"]), int(right["begin_frame"]) + win_frames)
    hop = max(1, round(sr * 0.01))

    profile = []
    for center in range(win_begin, win_end + 1, hop):
        lo = max(0, center - hop)
        hi = min(len(work), center + hop)
        frame = work[lo:hi]
        rms_val = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) if len(frame) else 0.0
        dbfs = round(20.0 * math.log10(max(rms_val, 1e-12)), 2)
        profile.append({"frame": int(center), "seconds": round(center / sr, 3), "rms_dbfs": dbfs})

    valleys = []
    for k in range(1, len(profile) - 1):
        if profile[k]["rms_dbfs"] <= profile[k - 1]["rms_dbfs"] and profile[k]["rms_dbfs"] < profile[k + 1]["rms_dbfs"]:
            valleys.append(profile[k])
    if not valleys and profile:
        valleys = [min(profile, key=lambda item: item["rms_dbfs"])]
    valleys.sort(key=lambda item: item["rms_dbfs"])

    gap_frames = int(right["begin_frame"]) - int(left["end_frame"])
    payload = {
        "source_master": source["source_master"],
        "sample_rate": sr,
        "left": {"id": left["id"], "begin_frame": left["begin_frame"], "end_frame": left["end_frame"]},
        "right": {"id": right["id"], "begin_frame": right["begin_frame"], "end_frame": right["end_frame"]},
        "shared_boundary": gap_frames == 0,
        "gap_frames": gap_frames,
        "gap_ms": round(gap_frames * 1000.0 / sr, 1),
        "window_frames": [win_begin, win_end],
        "top_valleys": valleys[:5],
        "rms_profile": profile,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def cmd_revise(args: argparse.Namespace) -> None:
    folder = args.folder.resolve()
    index_path, data, source, idx = _load_index_and_pair(folder, args.left, args.right)
    settings = data.get("settings", {})
    work, sr = _reconstruct_work_audio(source, settings)
    clips = source["clips"]
    left = clips[idx]
    right = clips[idx + 1]
    _check_no_excluded_between(source, left, right)

    left_wav = (folder / left["path"]).resolve()
    right_wav = (folder / right["path"]).resolve()
    left_lab = left_wav.with_suffix(".lab")
    right_lab = right_wav.with_suffix(".lab")

    if args.apply:
        existing_labs = [p for p in (left_lab, right_lab) if p.exists()]
        if existing_labs and not args.clear_stale_lab:
            names = ", ".join(p.name for p in existing_labs)
            raise SystemExit(
                f"Existing .lab file(s) would become stale ({names}); pass --clear-stale-lab to back up and clear them"
            )

    subtype = source.get("subtype", settings.get("subtype", DEFAULTS["subtype"]))

    if args.merge:
        new_left = {
            "id": left["id"],
            "path": left["path"],
            **_classify_revised_clip(
                int(left["begin_frame"]), int(right["end_frame"]), work, sr, settings, allow_quiet=args.allow_quiet
            ),
        }
        preview = {
            "action": "merge",
            "applied": bool(args.apply),
            "old_clips": [left, right],
            "new_clips": [new_left],
            "removed_clip_id": right["id"],
        }
        if not args.apply:
            print(json.dumps(preview, ensure_ascii=False, indent=2))
            return

        for lab in (left_lab, right_lab):
            if lab.exists():
                lab.replace(lab.with_name(lab.name + ".bak"))

        temp_left = left_wav.with_suffix(".partial.wav")
        sf.write(str(temp_left), work[new_left["begin_frame"] : new_left["end_frame"]], sr, subtype=subtype)
        temp_left.replace(left_wav)
        if right_wav.exists():
            right_wav.unlink()

        source.setdefault("removed_clips", []).append({**right, "reason": f"merged_into_{left['id']}"})
        clips[idx] = new_left
        del clips[idx + 1]
        source.setdefault("cut_revisions", []).append(
            {
                "action": "merge",
                "left_id": left["id"],
                "right_id": right["id"],
                "old_left": [left["begin_frame"], left["end_frame"]],
                "old_right": [right["begin_frame"], right["end_frame"]],
                "new_left": [new_left["begin_frame"], new_left["end_frame"]],
            }
        )
    else:
        new_cut = int(args.move_to_frame) if args.move_to_frame is not None else int(round(args.move_to_seconds * sr))
        if not (int(left["begin_frame"]) < new_cut < int(right["end_frame"])):
            raise SystemExit(
                f"Target cut frame {new_cut} must lie strictly inside ({left['begin_frame']}, {right['end_frame']})"
            )
        new_left = {
            "id": left["id"],
            "path": left["path"],
            **_classify_revised_clip(int(left["begin_frame"]), new_cut, work, sr, settings, allow_quiet=args.allow_quiet),
        }
        new_right = {
            "id": right["id"],
            "path": right["path"],
            **_classify_revised_clip(new_cut, int(right["end_frame"]), work, sr, settings, allow_quiet=args.allow_quiet),
        }
        preview = {
            "action": "move",
            "applied": bool(args.apply),
            "new_cut_frame": new_cut,
            "new_cut_seconds": round(new_cut / sr, 3),
            "old_clips": [left, right],
            "new_clips": [new_left, new_right],
        }
        if not args.apply:
            print(json.dumps(preview, ensure_ascii=False, indent=2))
            return

        for lab in (left_lab, right_lab):
            if lab.exists():
                lab.replace(lab.with_name(lab.name + ".bak"))

        temp_left = left_wav.with_suffix(".partial.wav")
        temp_right = right_wav.with_suffix(".partial.wav")
        sf.write(str(temp_left), work[new_left["begin_frame"] : new_left["end_frame"]], sr, subtype=subtype)
        sf.write(str(temp_right), work[new_right["begin_frame"] : new_right["end_frame"]], sr, subtype=subtype)
        temp_left.replace(left_wav)
        temp_right.replace(right_wav)

        clips[idx] = new_left
        clips[idx + 1] = new_right
        source.setdefault("cut_revisions", []).append(
            {
                "action": "move",
                "left_id": left["id"],
                "right_id": right["id"],
                "old_left": [left["begin_frame"], left["end_frame"]],
                "old_right": [right["begin_frame"], right["end_frame"]],
                "new_cut_frame": new_cut,
            }
        )

    _recompute_counts(source)
    if "voiceprint_screening" in data:
        stale = data.pop("voiceprint_screening")
        if isinstance(stale, dict):
            stale = {**stale, "invalidated": True, "invalidated_by": "cut_revision"}
        data.setdefault("stale_voiceprint_screening", []).append(stale)
    save_json(index_path, data)
    markers_name = source.get("markers_csv")
    if markers_name:
        write_audition_markers_csv(
            folder / markers_name,
            source["source_master"],
            sr,
            source["clips"],
            stereo_method=(source.get("stereo_mix") or {}).get("method"),
        )
    print(json.dumps(preview, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if raw_argv and raw_argv[0] in {"inspect", "revise"}:
        sub_parser = argparse.ArgumentParser(description="Inspect or revise a singing clip boundary without renumbering.")
        sub = sub_parser.add_subparsers(dest="command", required=True)

        p_ins = sub.add_parser("inspect", help="Inspect 10 ms RMS around the boundary of two consecutive clips")
        p_ins.add_argument("--folder", type=Path, required=True, help="Directory containing clips_index.json and clips/")
        p_ins.add_argument("--left", required=True, help="Left clip ID")
        p_ins.add_argument("--right", required=True, help="Right clip ID")
        p_ins.add_argument("--window-ms", type=int, default=800, help="Inspection half-window in milliseconds")
        p_ins.set_defaults(func=cmd_inspect)

        p_rev = sub.add_parser("revise", help="Preview or apply a local boundary shift or clip merge")
        p_rev.add_argument("--folder", type=Path, required=True, help="Directory containing clips_index.json and clips/")
        p_rev.add_argument("--left", required=True, help="Left clip ID")
        p_rev.add_argument("--right", required=True, help="Right clip ID")
        mode = p_rev.add_mutually_exclusive_group(required=True)
        mode.add_argument("--move-to-frame", type=int, help="New boundary position in master sample frames")
        mode.add_argument("--move-to-seconds", type=float, help="New boundary position in master seconds")
        mode.add_argument("--merge", action="store_true", help="Merge right clip into left clip without renumbering")
        p_rev.add_argument("--apply", action="store_true", help="Write revised WAV(s), clips_index.json, and markers CSV")
        p_rev.add_argument("--clear-stale-lab", action="store_true", help="Back up (.lab.bak) and clear existing .lab files")
        p_rev.add_argument("--allow-quiet", action="store_true", help="Allow revised clip below quiet_lufs threshold")
        p_rev.set_defaults(func=cmd_revise)

        args = sub_parser.parse_args(raw_argv)
        args.func(args)
        return

    if raw_argv and raw_argv[0] == "slice":
        raw_argv = raw_argv[1:]

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Boundary revision subcommands: `segment_singing.py inspect ...` and `segment_singing.py revise ...`.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="S3 *_singing_clean.wav or preprocessed folder")
    source.add_argument("--masters-manifest", type=Path, help="Verified masters.json from singing_pipeline refine")
    parser.add_argument("--output", type=Path, help="Optional output folder (defaults to <master_parent>/singing)")
    parser.add_argument("--pattern", help="Restrict S3 masters by glob (e.g. 'song*_singing_clean.wav')")
    parser.add_argument("--files", nargs="+", help="Require S3 masters for these source stems")
    parser.add_argument("--threshold", type=float, default=DEFAULTS["threshold_dbfs"])
    parser.add_argument("--min-length-ms", type=int, default=DEFAULTS["min_length_ms"])
    parser.add_argument("--first-pause-ms", type=int, default=DEFAULTS["first_pause_ms"])
    parser.add_argument("--second-pause-ms", type=int, default=DEFAULTS["second_pause_ms"])
    parser.add_argument("--max-silence-kept-ms", type=int, default=DEFAULTS["max_silence_kept_ms"])
    parser.add_argument("--extra-leading-ms", type=int, default=DEFAULTS["extra_leading_ms"])
    parser.add_argument("--extra-trailing-ms", type=int, default=DEFAULTS["extra_trailing_ms"])
    parser.add_argument("--edge-silence-ms", type=int, default=DEFAULTS["edge_silence_ms"])
    parser.add_argument("--min-seconds", type=float, default=DEFAULTS["min_seconds"])
    parser.add_argument("--ready-min-seconds", type=float, default=DEFAULTS["ready_min_seconds"])
    parser.add_argument("--soft-max-seconds", type=float, default=DEFAULTS["soft_max_seconds"])
    parser.add_argument("--hard-max-seconds", type=float, default=DEFAULTS["hard_max_seconds"])
    parser.add_argument("--target-seconds", type=float, default=DEFAULTS["target_seconds"])
    parser.add_argument("--target-lufs", type=float, default=DEFAULTS["target_lufs"])
    parser.add_argument("--target-peak-db", type=float, default=DEFAULTS["target_peak_db"])
    parser.add_argument("--quiet-lufs", type=float, default=DEFAULTS["quiet_lufs"])
    parser.add_argument("--no-normalize", action="store_true", help="Skip whole-song LUFS normalization")
    parser.add_argument("--subtype", choices=["PCM_16", "FLOAT"], default=DEFAULTS["subtype"])
    parser.add_argument("--planner", choices=["dp", "greedy"], default=DEFAULTS["planner"], help="True-pause split planner")
    parser.add_argument(
        "--stereo-mode",
        choices=["auto", "average", "left", "right"],
        default=DEFAULTS["stereo_mode"],
        help="Stereo-to-mono handling (auto guards against phase cancellation)",
    )
    parser.add_argument("--cancellation-db", type=float, default=DEFAULTS["cancellation_db"], help="Mix-loss threshold in dB")
    parser.add_argument("--no-markers", action="store_true", help="Disable Audition/Reaper tab-separated marker CSV export")
    parser.add_argument("--dry-run", action="store_true", help="Plan and print stats without writing WAV/index")
    args = parser.parse_args(raw_argv)

    if args.masters_manifest:
        if args.pattern or args.files:
            parser.error("Use --input for --pattern or --files")
        masters, seen = [], set()
        for row in json.loads(args.masters_manifest.read_text(encoding="utf-8-sig")):
            path = Path(row["output"]).resolve()
            if not path.name.endswith("_singing_clean.wav") or not path.is_file() or sha256_file(path) != row["sha256"]:
                parser.error(f"Missing or changed S3 master: {path}")
            folder = resolve_output_root(path, args.output)
            key = (folder, safe_stem(path.name.removesuffix("_singing_clean.wav")).casefold())
            if key in seen or (not args.dry_run and (folder / "clips_index.json").exists()):
                parser.error(f"Duplicate master or existing index in {folder}. Select a fresh output.")
            seen.add(key)
            masters.append(path)
        if not masters:
            parser.error("Empty S3 manifest")
    else:
        masters = discover_masters(args.input, pattern=args.pattern, file_stems=args.files)
    if not masters:
        raise SystemExit(f"No S3 dereverberated masters (*_singing_clean.wav) matched: {args.input}")

    by_output_root: dict[Path, list[dict]] = {}
    for master in masters:
        record = process_master(master, args)
        out_root = resolve_output_root(master, args.output)
        by_output_root.setdefault(out_root, []).append(record)
        c = record["counts"]
        print(
            f"{master.name}: total={c['total']} (ready={c['ready']}, short={c['review_short']}, "
            f"long={c['review_long']}, drop_short={c['dropped_short']}, drop_quiet={c['dropped_quiet']}) "
            f"kept={record['kept_seconds']}s lufs={record['src_lufs']}->{record['dst_lufs']}",
            flush=True,
        )

    if not args.dry_run:
        settings = {
            **DEFAULTS,
            "threshold_dbfs": args.threshold,
            "min_length_ms": args.min_length_ms,
            "first_pause_ms": args.first_pause_ms,
            "second_pause_ms": args.second_pause_ms,
            "max_silence_kept_ms": args.max_silence_kept_ms,
            "extra_leading_ms": args.extra_leading_ms,
            "extra_trailing_ms": args.extra_trailing_ms,
            "edge_silence_ms": args.edge_silence_ms,
            "min_seconds": args.min_seconds,
            "ready_min_seconds": args.ready_min_seconds,
            "soft_max_seconds": args.soft_max_seconds,
            "hard_max_seconds": args.hard_max_seconds,
            "target_seconds": args.target_seconds,
            "target_lufs": None if args.no_normalize else args.target_lufs,
            "target_peak_db": None if args.no_normalize else args.target_peak_db,
            "quiet_lufs": args.quiet_lufs,
            "subtype": args.subtype,
            "planner": args.planner,
            "stereo_mode": args.stereo_mode,
            "cancellation_db": args.cancellation_db,
            "export_markers": not args.no_markers,
        }
        for out_root, sources in by_output_root.items():
            index_path = out_root / "clips_index.json"
            payload = {"mode": "singing", "settings": settings, "sources": sources}
            save_json(index_path, payload)
            print(f"WROTE {index_path}", flush=True)


if __name__ == "__main__":
    main()
