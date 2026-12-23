"""Convert standard diarization (.rttm or JSON/JSONL) into exclusions on an unchanged vocal master timeline.

Never edits audio; computes overlap guards, solo context padding, and non-overlap energy-corridor tail extension.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_preparation import parse_diarization_file  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def merge_ranges(ranges):
    result = []
    for a, b in sorted(ranges):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def complement(ranges, length):
    kept, cursor = [], 0
    for a, b in merge_ranges(ranges):
        if a > cursor:
            kept.append([cursor, a])
        cursor = b
    if cursor < length:
        kept.append([cursor, length])
    return kept


def active_periods(segments):
    events = {}
    for s in segments:
        for t, delta in [(s["start"], 1), (s["end"], -1)]:
            events.setdefault(t, []).append((s["speaker"], delta))
    active, previous, result = {}, None, []
    for t in sorted(events):
        speakers = sorted(s for s, count in active.items() if count > 0)
        if previous is not None and t > previous and speakers:
            result.append({"start": previous, "end": t, "speakers": speakers})
        for s, delta in events[t]:
            active[s] = active.get(s, 0) + delta
        previous = t
    return result


def single_speaker_ranges(periods, duration, padding=1., guard=.25):
    """Keep exactly-one-ID activity plus context, without crossing overlap barriers."""
    solo = merge_ranges([(r["start"], r["end"]) for r in periods if len(r["speakers"]) == 1])
    blocked = merge_ranges([(max(0, r["start"] - guard), min(duration, r["end"] + guard))
                            for r in periods if len(r["speakers"]) >= 2])
    allowed = []
    # Restrict padding to the same overlap-free region as its solo activity.
    for left, right in complement(blocked, duration):
        for a, b in solo:
            a, b = max(a, left), min(b, right)
            if a < b:
                allowed.append([max(left, a - padding), min(right, b + padding)])
    return merge_ranges(allowed), blocked


def segments_from_probabilities(path, duration, threshold, min_activity):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        probs = data["probabilities"]
        stride = float(data["frame_stride_seconds"])
    if probs.ndim == 3 and probs.shape[0] == 1:
        probs = probs[0]
    if probs.ndim != 2 or not np.isfinite(probs).all() or not 0 < stride <= 1:
        raise ValueError("Invalid activity tensor or frame stride")
    if np.min(probs) < 0 or np.max(probs) > 1 or abs(probs.shape[0] * stride - duration) > max(.1, 2 * stride):
        raise ValueError("Probabilities or timeline mismatch")
    result = []
    for speaker in range(probs.shape[1]):
        active = probs[:, speaker] >= threshold
        edges = np.diff(np.r_[False, active, False].astype(np.int8))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            start, end = float(a * stride), min(float(b * stride), duration)
            if end - start >= min_activity:
                result.append({"start": start, "end": end, "speaker": f"speaker_{speaker}"})
    return result


def _frame_rms(samples, frame_length, hop_length):
    """Fast 40ms/10ms centered RMS matching librosa.feature.rms without importing librosa."""
    import numpy as np
    if len(samples) == 0:
        return np.empty(0, dtype=np.float32)
    pad = frame_length // 2
    padded = np.pad(samples.astype(np.float64, copy=False), (pad, pad), mode="reflect") if len(samples) > 1 else np.pad(samples.astype(np.float64, copy=False), (pad, pad), mode="constant")
    n_frames = 1 + (len(padded) - frame_length) // hop_length
    if n_frames <= 0:
        return np.array([math.sqrt(float(np.mean(samples.astype(np.float64) ** 2)))], dtype=np.float32)
    sq = np.square(padded)
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(n_frames) * hop_length
    means = (csum[starts + frame_length] - csum[starts]) / frame_length
    return np.sqrt(np.maximum(means, 0.0)).astype(np.float32)


def extend_non_overlap_edges(audio, allowed, blocked, duration, sr, max_extend=4.0,
                             threshold_dbfs=-40.0, silence_ms=250):
    """Extend non-overlap padding edges when Nemotron stopped mid-utterance.

    Never crosses an overlap barrier in `blocked`; stops once energy stays below
    `threshold_dbfs` for at least `silence_ms` (cutting at the quietest valley).
    """
    if max_extend <= 0 or not allowed:
        return allowed
    import numpy as np
    import soundfile as sf
    corridors = complement(blocked, duration)
    thresh = 10.0 ** (threshold_dbfs / 20.0)
    hop = round(sr * 0.01)
    win = 4 * hop
    edge_frames = max(1, round(sr * 0.03))
    need_silent = max(1, math.ceil(silence_ms / 10))
    extended = []
    with sf.SoundFile(audio) as handle:
        total = handle.frames

        def edge_is_active(center_sec, side):
            pos = int(round(center_sec * sr))
            if side == "left":
                lo, hi = max(0, pos), min(total, pos + edge_frames)
            else:
                lo, hi = max(0, pos - edge_frames), min(total, pos)
            if hi <= lo:
                return False
            handle.seek(lo)
            sig = handle.read(hi - lo, dtype="float32")
            return math.sqrt(float(np.mean(np.square(sig, dtype=np.float64)))) >= thresh

        for a, b in allowed:
            corridor = next(((l, r) for l, r in corridors if l - 1e-6 <= a and b <= r + 1e-6), (0.0, duration))
            c_left, c_right = corridor
            new_a, new_b = a, b

            # Only extend left if `a` is NOT an overlap barrier (or recording start) and is active speech.
            if a > c_left + 1e-4 and edge_is_active(a, "left"):
                search_start = max(c_left, a - max_extend)
                lo = max(0, int(math.floor(search_start * sr)))
                hi = min(total, int(math.ceil(a * sr)))
                if hi > lo:
                    handle.seek(lo)
                    sig = handle.read(hi - lo, dtype="float32")
                    rms = _frame_rms(sig, win, hop)
                    silent = rms < thresh
                    run = 0
                    found_frame = None
                    for idx in range(len(silent) - 1, -1, -1):
                        if silent[idx]:
                            run += 1
                            if run >= need_silent:
                                run_end = idx + run
                                valley = idx + int(np.argmin(rms[idx:run_end]))
                                found_frame = lo + valley * hop
                                break
                        else:
                            run = 0
                    if found_frame is not None:
                        new_a = max(c_left, found_frame / sr)
                    else:
                        new_a = search_start

            # Only extend right if `b` is NOT an overlap barrier (or recording end) and is active speech.
            if b < c_right - 1e-4 and edge_is_active(b, "right"):
                search_end = min(c_right, b + max_extend)
                lo = max(0, int(math.floor(b * sr)))
                hi = min(total, int(math.ceil(search_end * sr)))
                if hi > lo:
                    handle.seek(lo)
                    sig = handle.read(hi - lo, dtype="float32")
                    rms = _frame_rms(sig, win, hop)
                    silent = rms < thresh
                    run = 0
                    found_frame = None
                    for idx in range(len(silent)):
                        if silent[idx]:
                            run += 1
                            if run >= need_silent:
                                run_start = idx - run + 1
                                valley = run_start + int(np.argmin(rms[run_start:idx + 1]))
                                found_frame = lo + valley * hop
                                break
                        else:
                            run = 0
                    if found_frame is not None:
                        new_b = min(c_right, found_frame / sr)
                    else:
                        new_b = search_end

            extended.append([new_a, new_b])
    return merge_ranges(extended)


def build_exclusions(audio, prediction, policy="single", target=None, guard=.25, probabilities=None,
                     threshold=.2, min_activity=.2, speech_padding=1.,
                     energy_extend_seconds=4.0, energy_threshold_dbfs=-40.0):
    import soundfile as sf
    info = sf.info(audio)
    if info.samplerate != 44100 or info.channels != 1 or info.subtype != "FLOAT":
        raise ValueError("Expected 44100 Hz mono FLOAT vocal master")
    parsed_segments, data = parse_diarization_file(prediction)
    audio_hash = sha256(audio)
    if data.get("audio_sha256") and data["audio_sha256"] != audio_hash:
        raise ValueError("Diarization was produced from different audio contents")
    # WSL and Windows spell the same path differently; verify filename & duration when recorded.
    if data.get("audio") and data.get("duration_seconds") is not None:
        predicted_name = str(data["audio"]).replace("\\", "/").rsplit("/", 1)[-1]
        if predicted_name != audio.name or abs(float(data["duration_seconds"]) - info.duration) > .1:
            raise ValueError("Diarization must run on this unchanged vocal master, not a cut or RAW timeline")
    segments = segments_from_probabilities(probabilities, info.duration, threshold, min_activity) if probabilities else parsed_segments
    if segments is None:
        raise ValueError("Prediction file has no speaker activity segments")
    for s in segments:
        if not math.isfinite(s["start"]) or not math.isfinite(s["end"]) or not 0 <= s["start"] < s["end"] <= info.duration + .25:
            raise ValueError("Invalid diarization segment")
        s["end"] = min(s["end"], info.duration)
    durations = {}
    for speaker in sorted({s["speaker"] for s in segments}):
        durations[speaker] = sum(b - a for a, b in merge_ranges([(s["start"], s["end"]) for s in segments if s["speaker"] == speaker]))
    if policy in ("primary", "single") and not durations:
        raise ValueError("No speaker detected: needs listening review, cannot claim a clean single speaker")
    if target and target not in durations:
        raise ValueError("Selected target speaker is absent")
    selected = target or (max(durations, key=durations.get) if durations else None)
    candidates, overlaps = [], []
    periods = active_periods(segments)
    for r in periods:
        is_overlap = len(r["speakers"]) >= 2
        if is_overlap:
            overlaps.append(r)
        if is_overlap or (policy == "primary" and any(s != selected for s in r["speakers"])):
            candidates.append({**r, "reason": "multiple_speakers" if is_overlap else "non_primary_speaker"})
    excluded = merge_ranges([(max(0, r["start"] - guard), min(info.duration, r["end"] + guard)) for r in candidates])
    extra = {}
    if policy == "single":
        allowed, overlap_barriers = single_speaker_ranges(periods, info.duration, speech_padding, guard)
        if energy_extend_seconds and energy_extend_seconds > 0:
            allowed = extend_non_overlap_edges(
                audio, allowed, overlap_barriers, info.duration, info.samplerate,
                max_extend=energy_extend_seconds, threshold_dbfs=energy_threshold_dbfs,
            )
        excluded = complement(allowed, info.duration)
        extra = {"speech_padding_seconds": speech_padding,
                 "energy_tail_extension_seconds": energy_extend_seconds,
                 "energy_threshold_dbfs": energy_threshold_dbfs if energy_extend_seconds else None,
                 "single_speaker_intervals": [{"start": a, "end": b} for a, b in merge_ranges(
                     [(r["start"], r["end"]) for r in periods if len(r["speakers"]) == 1])],
                 "allowed_intervals": [{"start": a, "end": b} for a, b in allowed],
                 "overlap_barrier_intervals": [{"start": a, "end": b} for a, b in overlap_barriers]}
        candidates = [{"start": a, "end": b, "reason": "outside_padded_single_speaker_activity"}
                      for a, b in excluded]
    return {"version": 1, "audio": audio.name, "audio_sha256": audio_hash,
            "sample_rate": info.samplerate, "source_frames": info.frames, "duration_seconds": info.duration,
            "time_basis": "unchanged_vocal_master_seconds", "model_id": data.get("model_id"),
            "model_revision": data.get("model_revision"), "prediction_sha256": sha256(prediction),
            "probabilities_sha256": sha256(probabilities) if probabilities else None,
            "activity_threshold": threshold if probabilities else "model_segment_postprocessing",
            "min_activity_seconds": min_activity if probabilities else None,
            "policy": policy, "primary_speaker": selected,
            "primary_selection": "explicit_speaker" if target else "longest_activity_candidate",
            "primary_identity_verified": bool(target), "speaker_duration_seconds": durations,
            "guard_seconds": guard, "speaker_segments": segments, "overlaps": overlaps,
            "exclusion_candidates": candidates,
            "excluded_intervals": [{"start": a, "end": b} for a, b in excluded],
            "needs_primary_listening_review": policy == "primary" and not bool(target),
            "note": "Anonymous speaker IDs reset per recording; longest activity does not establish named identity.",
            **extra}


def exclusion_path(audio):
    base = audio.stem.removesuffix("_vocal")
    return audio.with_name(base + "_exclusions.json")


def split_speaker_turns(meta, allowed, sr):
    """Partition the already overlap-free complement, in native sample frames."""
    if meta['policy'] == 'explicit_no_speaker_filter':
        return allowed, [None] * len(allowed)
    segments = json.loads(Path(meta['path']).read_text('utf-8-sig')).get('speaker_segments')
    if not segments:
        raise ValueError('Missing speaker_segments for turn-aware slicing')
    events = sorted((round(x['start']*sr), round(x['end']*sr), x['speaker']) for x in segments)
    regions, labels = [], []
    first = 0
    for a, b in allowed:
        while first < len(events) and events[first][1] <= a:
            first += 1
        begin, last, label = a, a, None
        for i in range(first, len(events)):
            lo, hi, speaker = events[i]
            if lo >= b:
                break
            lo, hi = max(lo, a), min(hi, b)
            if hi <= lo:
                continue
            if label is not None and label != speaker:
                if lo < last:
                    raise ValueError('Unexcluded speaker overlap')
                cut = (last + lo) // 2
                regions.append((begin, cut))
                labels.append(label)
                begin = cut
            label, last = speaker, max(last, hi)
        regions.append((begin, b))
        labels.append(label)
    return regions, labels


def load_exclusions(audio, frames, sr, skip=False):
    if skip:
        return {"policy": "explicit_no_speaker_filter"}, [], [[0, frames]]
    path = exclusion_path(audio)
    if not path.is_file():
        raise ValueError(f"Missing speaker exclusions JSON: {path}; use --no-speaker-filter only for deliberately unfiltered sources")
    data = json.loads(path.read_text("utf-8-sig"))
    if (data.get("version") != 1 or data.get("audio") != audio.name or data.get("source_frames") != frames
            or data.get("sample_rate") != sr or data.get("time_basis") != "unchanged_vocal_master_seconds"
            or data.get("audio_sha256") != sha256(audio)):
        raise ValueError("Exclusions refer to a different master or timeline")
    intervals = []
    for r in data["excluded_intervals"]:
        a, b = r["start"], r["end"]
        if not math.isfinite(a) or not math.isfinite(b) or not 0 <= a < b <= frames / sr + 1e-8:
            raise ValueError("Invalid exclusion range")
        intervals.append([max(0, math.floor(a * sr)), min(frames, math.ceil(b * sr))])
    excluded = merge_ranges(intervals)
    return {"path": str(path.resolve()), "sha256": sha256(path), "policy": data["policy"],
            "primary_speaker": data.get("primary_speaker"),
            "needs_primary_listening_review": data.get("needs_primary_listening_review", False)}, excluded, complement(excluded, frames)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--policy", choices=["primary", "overlap", "single"], default="single")
    p.add_argument("--target-speaker", help="Auditioned anonymous speaker ID; otherwise longest activity is the candidate")
    p.add_argument("--guard-seconds", type=float, default=.25)
    p.add_argument("--speech-padding-seconds", type=float, default=1., help="Context on each side of single-speaker activity for --policy single")
    p.add_argument("--energy-extend-seconds", type=float, default=4., help="Extend non-overlap --policy single edges up to this many seconds when speech continues past a diarization segment; 0 disables")
    p.add_argument("--energy-threshold-dbfs", type=float, default=-40., help="RMS threshold for non-overlap energy tail extension")
    p.add_argument("--probabilities", type=Path, help="Optional frame-level speaker probabilities NPZ with frame_stride_seconds")
    p.add_argument("--activity-threshold", type=float, default=.2)
    p.add_argument("--min-activity-seconds", type=float, default=.2)
    args = p.parse_args()
    if (not 0 <= args.guard_seconds <= 5 or not 0 <= args.speech_padding_seconds <= 5
            or not 0 <= args.energy_extend_seconds <= 15 or not -80 <= args.energy_threshold_dbfs <= -10
            or not 0 < args.activity_threshold < 1 or args.min_activity_seconds < 0):
        p.error("Invalid guard or activity settings")
    audio = args.audio.resolve()
    target = args.output or exclusion_path(audio)
    if target.exists():
        raise FileExistsError(f"Preserve current exclusion decisions; choose a new output: {target}")
    result = build_exclusions(audio, args.prediction, args.policy, args.target_speaker, args.guard_seconds,
                              args.probabilities, args.activity_threshold, args.min_activity_seconds,
                              args.speech_padding_seconds, args.energy_extend_seconds, args.energy_threshold_dbfs)
    temporary = target.with_suffix(".json.partial")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)
    print(json.dumps({"output": str(target), "primary_speaker": result["primary_speaker"],
                      "excluded_intervals": len(result["excluded_intervals"]),
                      "needs_primary_listening_review": result["needs_primary_listening_review"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
