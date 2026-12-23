"""Bundled silence slicing with source offsets and safe long-clip handling.

Uses the bundled silence_slicer module; no Navigator or FAP installation needed.
No duration-based hard cutting or concatenation. All processing is local.
"""
import argparse
import bisect
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_preparation import safe_stem, trim_long_silence
from segment_singing import measure_lufs
from speaker_exclusions import split_speaker_turns, load_exclusions, complement, sha256
from silence_slicer import Slicer


SETTINGS = {
    'speaker_turn_boundary': 'midpoint_between_distinct_speakers',
    'boundary_cut_guard': True,
    'boundary_retract_pause_ms': 150,
    'boundary_edge_window_ms': 30,
    'pause_cut_mode': 'rms_valley',
    'engine': 'silence_slicer',
    'threshold_dbfs': -40, 'min_length_ms': 4000, 'min_interval_ms': 400,
    'hop_ms': 10, 'max_silence_kept_ms': 250,
    'extra_leading_ms': 120, 'extra_trailing_ms': 200,
    'soft_target_seconds': 12, 'max_seconds_without_review': 16,
    'long_split_min_pause_ms': 200, 'quiet_review_threshold_dbfs': -60,
    'output': '44100Hz mono WAV FLOAT', 'merge_short': False,
    'residual_gap_ms': 500, 'edge_silence_ms': 250,
    'min_output_seconds': 1,
    'recover_quiet': False,
    'short_source_no_split_seconds': 16,
    'naming': 'short_name_6hex_optional_part_sequential_clip',
    'layout': 'vocal_sibling_clips_with_review_flags',
    'loudness_norm': True,
    'target_lufs': -20.0,
    'target_peak_db': -1.0,
    'max_gain_db': 12.0,
}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def bounds_from_slicer(audio, sr, threshold=None, min_length=None, min_interval=None):
    threshold = SETTINGS["threshold_dbfs"] if threshold is None else threshold
    min_length = SETTINGS['min_length_ms'] if min_length is None else min_length
    min_interval = SETTINGS['min_interval_ms'] if min_interval is None else min_interval
    slicer = Slicer(sr, threshold=threshold, min_length=min_length,
                    min_interval=min_interval, hop_size=10, max_sil_kept=250)
    chunks = slicer.slice(audio)
    bounds = []
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        if not np.shares_memory(chunk, audio):
            raise ValueError('Slicer returned a copied chunk; source mapping unsafe')
        begin = (chunk.ctypes.data - audio.ctypes.data) // audio.itemsize
        end = begin + len(chunk)
        if not 0 <= begin < end <= len(audio):
            raise ValueError('Invalid source interval')
        bounds.append((begin, end))
    return bounds


def metrics(audio):
    peak = 0.0
    power = 0.0
    for offset in range(0, len(audio), 1000000):
        block = audio[offset:offset + 1000000]
        if not np.isfinite(block).all():
            raise ValueError('Non-finite source samples')
        peak = max(peak, float(np.max(np.abs(block))))
        power += float(np.sum(np.square(block, dtype=np.float64)))
    rms = math.sqrt(power / len(audio)) if len(audio) else 0.0
    return peak, rms


def align_session_loudness(audio, sr, allowed, *, enabled=True, target_lufs=-20.0,
                           target_peak_db=-1.0, max_gain_db=12.0):
    """Apply one uniform linear gain in memory over allowed single-speaker speech.

    Measures ITU-R BS.1770-4 integrated LUFS strictly over ``allowed`` intervals,
    preserving intra-session dynamics while capping upward boost and peak level.
    The on-disk *_vocal.wav master is never modified.
    """
    meta = {
        'enabled': bool(enabled),
        'target_lufs': float(target_lufs),
        'target_peak_db': float(target_peak_db),
        'max_gain_db': float(max_gain_db),
        'source_lufs': None,
        'output_lufs': None,
        'applied_gain': 1.0,
        'applied_gain_db': 0.0,
    }
    parts = [audio[a:b] for a, b in allowed if b > a]
    if not parts:
        return audio, meta
    allowed_audio = parts[0] if len(parts) == 1 else np.concatenate(parts)
    src_lufs = measure_lufs(allowed_audio, sr)
    allowed_peak = float(np.max(np.abs(allowed_audio))) if len(allowed_audio) else 0.0
    if math.isfinite(src_lufs):
        meta['source_lufs'] = round(src_lufs, 3)
        meta['output_lufs'] = round(src_lufs, 3)
    if not enabled or allowed_peak < 1e-8 or not math.isfinite(src_lufs):
        return audio, meta
    desired_db = min(float(target_lufs) - src_lufs, float(max_gain_db))
    peak_limit = 10.0 ** (float(target_peak_db) / 20.0)
    max_peak_db = 20.0 * math.log10(peak_limit / allowed_peak)
    applied_gain_db = min(desired_db, max_peak_db)
    applied_gain = float(10.0 ** (applied_gain_db / 20.0))
    scaled = np.ascontiguousarray(audio.astype(np.float64) * applied_gain, dtype=np.float32)
    scaled_parts = [scaled[a:b] for a, b in allowed if b > a]
    scaled_allowed = scaled_parts[0] if len(scaled_parts) == 1 else np.concatenate(scaled_parts)
    dst_lufs = measure_lufs(scaled_allowed, sr)
    meta['applied_gain'] = applied_gain
    meta['applied_gain_db'] = round(applied_gain_db, 4)
    meta['output_lufs'] = round(dst_lufs, 3) if math.isfinite(dst_lufs) else None
    return scaled, meta


def pause_runs(audio, sr, threshold=None, minimum_ms=120):
    threshold = SETTINGS["threshold_dbfs"] if threshold is None else threshold
    # Match the upstream 40ms centered RMS / 10ms hop geometry, cutting at the RMS valley.
    import librosa
    hop = round(sr * .01)
    rms = librosa.feature.rms(y=audio, frame_length=4 * hop, hop_length=hop)[0]
    silent = rms < 10 ** (threshold / 20)
    edges = np.diff(np.concatenate(([False], silent, [False])).astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    required = math.ceil(minimum_ms / 10)
    runs = []
    for a, b in zip(starts, ends):
        a, b = int(a), int(b)
        if b - a < required or a <= 0 or b >= len(rms):
            continue
        lo = a + 2 if (b - a) >= 5 else a + 1
        hi = b - 1 if (b - a) >= 5 else b
        valley = (lo + int(np.argmin(rms[lo:hi]))) if hi > lo else (a + b) // 2
        runs.append((valley * hop, (b - a) * .01))
    return runs


def _edge_is_abrupt(audio, sr, begin, end, side, threshold_dbfs, edge_ms=30):
    edge_n = min(max(1, round(sr * edge_ms / 1000)), end - begin)
    if edge_n <= 0:
        return False
    seg = audio[begin:begin + edge_n] if side == 'left' else audio[end - edge_n:end]
    rms = math.sqrt(float(np.mean(np.square(seg, dtype=np.float64))))
    return rms >= 10 ** (threshold_dbfs / 20)


def retract_abrupt_boundary(audio, sr, begin, end, *, hit_left, hit_right,
                            threshold_dbfs, pause_ms=150, edge_ms=30):
    """Retract an abrupt speaker-boundary cut inward to the nearest real pause.

    Returns (new_begin, new_end, retracted) if clean audio remains, or None if
    the fragment has no internal pause to salvage (unsalvageable mid-word cut).
    """
    abrupt_left = hit_left and _edge_is_abrupt(audio, sr, begin, end, 'left', threshold_dbfs, edge_ms)
    abrupt_right = hit_right and _edge_is_abrupt(audio, sr, begin, end, 'right', threshold_dbfs, edge_ms)
    if not abrupt_left and not abrupt_right:
        return begin, end, False
    import librosa
    hop = round(sr * .01)
    seg = audio[begin:end]
    rms = librosa.feature.rms(y=seg, frame_length=4 * hop, hop_length=hop)[0]
    silent = rms < 10 ** (threshold_dbfs / 20)
    edges = np.diff(np.concatenate(([False], silent, [False])).astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    required = max(1, math.ceil(pause_ms / 10))
    pauses = [
        (int(a), int(b))
        for a, b in zip(starts, ends)
        if int(b) - int(a) >= required and int(a) > 0 and int(b) < len(rms)
    ]
    if not pauses:
        return None
    new_begin, new_end = begin, end
    if abrupt_left:
        sa, sb = pauses[0]
        # Cut in silence close to the clean next onset (up to ~120ms leading quiet margin).
        lo = max(sa + 1, sb - 12)
        hi = max(lo + 1, sb - 1) if sb - 1 > lo else sb
        valley = lo + int(np.argmin(rms[lo:hi])) if hi > lo else (sa + sb) // 2
        new_begin = min(end, begin + valley * hop)
    if abrupt_right:
        valid_right = [(sa, sb) for sa, sb in pauses if begin + sa * hop > new_begin]
        if not valid_right:
            return None
        sa, sb = valid_right[-1]
        # Cut in silence after the clean previous tail (up to ~200ms trailing quiet margin).
        lo = min(sa + 2, sb - 1) if sb - 1 > sa + 2 else sa + 1
        hi = min(sb - 1, sa + 20) if sb - 1 > lo else sb
        valley = lo + int(np.argmin(rms[lo:hi])) if hi > lo else (sa + sb) // 2
        new_end = max(new_begin, min(end, begin + valley * hop))
    if new_end <= new_begin:
        return None
    return new_begin, new_end, True


def split_long(audio, sr, begin, end, max_seconds=None, target_seconds=None, minimum_pause_ms=None, threshold=None):
    max_seconds = SETTINGS['max_seconds_without_review'] if max_seconds is None else max_seconds
    target_seconds = SETTINGS['soft_target_seconds'] if target_seconds is None else target_seconds
    minimum_pause_ms = SETTINGS['long_split_min_pause_ms'] if minimum_pause_ms is None else minimum_pause_ms
    max_frames = round(max_seconds * sr)
    target_frames = round(target_seconds * sr)
    if end - begin <= max_frames:
        return [(begin, end, False, False)]
    pauses = [(begin + pos, duration) for pos, duration in pause_runs(
        audio[begin:end], sr, threshold=threshold, minimum_ms=minimum_pause_ms)]
    pieces = []
    current = begin
    while end - current > max_frames:
        available = [(pos, duration) for pos, duration in pauses
                     if current + 3 * sr <= pos <= current + max_frames and end - pos >= 2 * sr]
        if not available:
            pieces.append((current, end, True, False))
            return pieces
        # Prefer pauses >=300ms, then the one nearest the configured soft target.
        normal = [item for item in available if item[1] >= .3]
        pos, duration = min(normal or available, key=lambda item: abs(item[0] - current - target_frames))
        pieces.append((current, pos, False, duration < .3))
        current = pos
    pieces.append((current, end, False, False))
    return pieces


def segment_audio(audio, sr, *, first_pause_ms=400, second_pause_ms=200,
                  min_seconds=1., max_seconds=16., target_seconds=12., threshold_dbfs=-40.,
                  min_length_ms=4000, allowed_intervals=None, residual_gap_ms=None, recover_quiet=False,
                  short_source_no_split_seconds=16., boundary_cut_guard=True,
                  boundary_retract_pause_ms=150):
    """Plan both slicing passes and return all candidates in original-time order.

    No files are written or source samples changed. Only overlong first-pass clips
    enter the second pass. max_seconds is a pause-based target: when no safe pause
    exists, an overlong review candidate is retained instead of cutting a word.
    allowed_intervals contains native sample-frame [begin,end) pairs. Short source
    recordings retain internal pauses; only edges and speaker exclusions trim them.
    When boundary_cut_guard is enabled, active-speech chops at speaker-exclusion or
    turn boundaries retract inward to the nearest real pause, or are dropped when
    no internal pause exists to salvage a complete utterance.
    """
    if not isinstance(audio, np.ndarray) or audio.ndim != 1 or not len(audio) or not math.isfinite(sr) or sr <= 0:
        raise ValueError('Expected nonempty mono samples and a positive sample rate')
    residual_gap_ms = first_pause_ms if residual_gap_ms is None else residual_gap_ms
    values = [first_pause_ms, second_pause_ms, min_length_ms, min_seconds, max_seconds,
              target_seconds, threshold_dbfs, residual_gap_ms, short_source_no_split_seconds,
              boundary_retract_pause_ms]
    if (not all(math.isfinite(v) for v in values)
            or not 10 <= second_pause_ms <= first_pause_ms <= min_length_ms
            or not 1000 <= min_length_ms <= 30000
            or not 0 <= min_seconds <= max_seconds or not 5 <= max_seconds <= 60
            or not 1 <= target_seconds <= max_seconds or not -80 <= threshold_dbfs <= -10
            or residual_gap_ms < 300 or not 0 <= short_source_no_split_seconds <= max_seconds
            or not 50 <= boundary_retract_pause_ms <= 2000):
        raise ValueError('Invalid pause thresholds or duration limits')
    metrics(audio)
    allowed = sorted(allowed_intervals if allowed_intervals is not None else [(0,len(audio))])
    for n, (a,b) in enumerate(allowed):
        if not (int(a) == a and int(b) == b and 0 <= a < b <= len(audio)):
            raise ValueError('Invalid allowed source interval')
        if n and allowed[n-1][1] > a:
            raise ValueError('Allowed source intervals overlap')
    allowed = [(int(a),int(b)) for a,b in allowed]
    minimum_frames = math.ceil(min_seconds * sr)
    keep_short_source = len(audio) <= round(short_source_no_split_seconds * sr)
    candidates, discarded_short, discarded_boundary_cut = [], [], []
    for region_begin, region_end in allowed:
        region = audio[region_begin:region_end]
        raw = ([(0,len(region))] if keep_short_source else
               bounds_from_slicer(region, sr, threshold=threshold_dbfs,
                                  min_length=min_length_ms, min_interval=first_pause_ms))
        raw = trim_long_silence(region, sr, raw, threshold=threshold_dbfs,
                               min_gap_ms=residual_gap_ms, edge_ms=250,
                               edges_only=keep_short_source)
        for n, (begin,end) in enumerate(raw):
            left_limit = (raw[n-1][1]+begin)//2 if n else 0
            right_limit = (end+raw[n+1][0])//2 if n+1<len(raw) else len(region)
            begin = region_begin + max(left_limit, begin-round(.12*sr))
            end = region_begin + min(right_limit, end+round(.2*sr))
            retracted = False
            if boundary_cut_guard:
                hit_left = begin == region_begin and region_begin > 0
                hit_right = end == region_end and region_end < len(audio)
                if hit_left or hit_right:
                    guarded = retract_abrupt_boundary(
                        audio, sr, begin, end, hit_left=hit_left, hit_right=hit_right,
                        threshold_dbfs=threshold_dbfs, pause_ms=boundary_retract_pause_ms,
                        edge_ms=SETTINGS['boundary_edge_window_ms'],
                    )
                    if guarded is None:
                        discarded_boundary_cut.append((begin, end))
                        continue
                    new_begin, new_end, retracted = guarded
                    if new_end - new_begin < minimum_frames:
                        discarded_boundary_cut.append((begin, end))
                        continue
                    begin, end = new_begin, new_end
            pieces = split_long(audio,sr,begin,end,max_seconds,target_seconds,second_pause_ms,threshold_dbfs)
            for k,(a,b,long_review,brief) in enumerate(pieces):
                if b-a < minimum_frames:
                    discarded_short.append((a,b))
                    continue
                flags = []
                if b-a < 2*sr:
                    flags.append('short_under_2s')
                if long_review:
                    flags.append('long_no_safe_pause')
                if brief or (k and pieces[k-1][3]):
                    flags.append('boundary_pause_under_300ms')
                if (a == region_begin and region_begin > 0) or (b == region_end and region_end < len(audio)):
                    flags.append('speaker_exclusion_boundary')
                if retracted and (k == 0 or k == len(pieces) - 1):
                    flags.append('boundary_cut_retracted')
                category = 'review_long' if long_review else 'review_short' if b-a<2*sr else 'ready'
                candidates.append({'begin_frame':a,'end_frame':b,'category':category,'flags':flags})
    main_ranges = [(c['begin_frame'],c['end_frame']) for c in candidates]
    removed = []
    for region_begin,region_end in allowed:
        local = [(a-region_begin,b-region_begin) for a,b in main_ranges
                 if region_begin <= a < b <= region_end]
        for ga,gb in complement(local,region_end-region_begin):
            cursor,end = region_begin+ga,region_begin+gb
            gap = audio[cursor:end]
            peak,rms = metrics(gap)
            contains_short = any(a<end and b>cursor for a,b in discarded_short)
            contains_boundary_cut = any(a<end and b>cursor for a,b in discarded_boundary_cut)
            record = {'begin_frame':cursor,'end_frame':end,'duration_seconds':len(gap)/sr,
                      'peak':peak,'rms':rms,'quiet_review_clips':[],
                      'contains_discarded_short_output':contains_short,
                      'contains_discarded_boundary_cut':contains_boundary_cut}
            if recover_quiet and not contains_short and not contains_boundary_cut and len(gap)>=max(.15*sr,minimum_frames) and peak>=.002:
                quiet = bounds_from_slicer(gap,sr,threshold=-60,min_length=300,min_interval=100)
                for n,(qa,qb) in enumerate(quiet):
                    left = (quiet[n-1][1]+qa)//2 if n else 0
                    right = (qb+quiet[n+1][0])//2 if n+1<len(quiet) else len(gap)
                    qa,qb = max(left,qa-round(.12*sr)),min(right,qb+round(.2*sr))
                    if qb-qa < max(.15*sr,minimum_frames):
                        continue
                    p,r = metrics(gap[qa:qb])
                    if p<.002 or r<10**(-65/20):
                        continue
                    pieces = split_long(audio,sr,cursor+qa,cursor+qb,max_seconds,target_seconds,second_pause_ms,-60)
                    for a,b,too_long,brief in pieces:
                        if b-a < minimum_frames:
                            continue
                        flags = ['quiet_signal_candidate','not_automatically_training_ready']
                        if too_long:
                            flags.append('long_no_safe_pause')
                        candidates.append({'begin_frame':a,'end_frame':b,'category':'review_quiet','flags':flags})
            removed.append(record)
    # Final order includes weak candidates; numbering happens once, after both passes.
    candidates.sort(key=lambda c:(c['begin_frame'],c['end_frame'],c['category']))
    return {'clips':candidates,'removed_from_primary_clips':removed,
            'discarded_short_intervals':[{'begin_frame':a,'end_frame':b} for a,b in sorted(discarded_short)],
            'discarded_boundary_cut_intervals':[{'begin_frame':a,'end_frame':b} for a,b in sorted(discarded_boundary_cut)],
            'primary_kept_frames':sum(b-a for a,b in main_ranges)}


def write_clip(output, category, stem, index, audio, sr, begin, end, flags, group=None):
    directory = output / 'clips'
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{stem}_{index:05d}.wav'
    if target.exists():
        raise FileExistsError(f'Untracked output exists: {target}')
    samples = audio[begin:end]
    peak, rms = metrics(samples)
    temporary = target.with_suffix('.partial.wav')
    sf.write(temporary, samples, sr, subtype='FLOAT')
    info = sf.info(temporary)
    if (info.frames, info.samplerate, info.channels, info.subtype) != (len(samples), sr, 1, 'FLOAT'):
        raise ValueError('Written clip metadata mismatch')
    temporary.replace(target)
    return {'path': str(target.relative_to(output)), 'begin_frame': begin, 'end_frame': end,
            'begin_seconds': begin / sr, 'end_seconds': end / sr, 'duration_seconds': len(samples) / sr,
            'peak': peak, 'rms': rms, 'flags': flags, 'category': category, 'reviewed': False}


def process_source(source, output, identity=None, start_index=1, no_speaker_filter=False):
    prefix = safe_stem(source.stem.removesuffix('_vocal'))
    if not re.fullmatch(r'.+_[0-9a-f]{6}(?:_p\d+)?', prefix):
        raise ValueError('Organize original RAW names first; expected short_name_6hash[_pNN]_vocal.wav')
    identity = identity or {'output_stem': prefix, 'output_group': source.parent.name, 'clip_prefix': prefix,
                            'original_source': str(source.resolve())}
    stat = source.stat()
    fingerprint = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    info = sf.info(source)
    exclusion_meta, excluded, allowed = load_exclusions(source, info.frames, info.samplerate, no_speaker_filter)
    index_path = output / 'clips_index.json'
    previous = json.loads(index_path.read_text('utf-8')) if index_path.exists() else {'sources': []}
    existing = next((r for r in previous['sources'] if r['source'] == str(source.resolve())), None)
    if existing:
        if (existing['source_fingerprint'] != fingerprint or existing['settings'] != SETTINGS
                or existing['source_identity'] != identity or existing.get('speaker_exclusions') != exclusion_meta):
            raise ValueError(f'{source.stem}: previous source/settings/exclusions differ; preserve existing clips and LABs')
        if existing['source_sha256'] != sha256(source):
            raise ValueError('Source content changed')
        for row in existing['clips']:
            if not (output / row['path']).is_file():
                raise ValueError(f'{source.stem}: previous output missing')
        print(f'SKIP {source.stem}', flush=True)
        return existing
    if previous.get('voiceprint_screening'):
        raise ValueError('Cannot append sources to a screened index')
    allowed, labels = split_speaker_turns(exclusion_meta, allowed, info.samplerate)
    ends = [b for a,b in allowed]
    started = time.monotonic()
    audio, sr = sf.read(source, dtype='float32')
    if sr != 44100 or audio.ndim != 1 or info.subtype != 'FLOAT':
        raise ValueError('Expected 44.1kHz mono FLOAT preprocessing output')
    audio, loudness_meta = align_session_loudness(
        audio, sr, allowed,
        enabled=SETTINGS['loudness_norm'],
        target_lufs=SETTINGS['target_lufs'],
        target_peak_db=SETTINGS['target_peak_db'],
        max_gain_db=SETTINGS['max_gain_db'],
    )
    planned = segment_audio(audio,sr,first_pause_ms=SETTINGS['min_interval_ms'],
                            second_pause_ms=SETTINGS['long_split_min_pause_ms'],
                            min_length_ms=SETTINGS['min_length_ms'],
                            min_seconds=SETTINGS['min_output_seconds'],
                            max_seconds=SETTINGS['max_seconds_without_review'],
                            target_seconds=SETTINGS['soft_target_seconds'],
                            threshold_dbfs=SETTINGS['threshold_dbfs'],allowed_intervals=allowed,
                            residual_gap_ms=SETTINGS['residual_gap_ms'],
                            recover_quiet=SETTINGS['recover_quiet'],
                            short_source_no_split_seconds=SETTINGS['short_source_no_split_seconds'],
                            boundary_cut_guard=SETTINGS['boundary_cut_guard'],
                            boundary_retract_pause_ms=SETTINGS['boundary_retract_pause_ms'])
    clips = []
    removed = planned['removed_from_primary_clips']
    for index,c in enumerate(planned['clips'],start_index):
        row = write_clip(output,c['category'],prefix,index,audio,sr,c['begin_frame'],c['end_frame'],c['flags'])
        turn = bisect.bisect_right(ends, row['begin_frame'])
        if not allowed[turn][0] <= row['begin_frame'] < row['end_frame'] <= ends[turn]:
            raise ValueError('Clip crosses a speaker boundary')
        row['speaker'] = labels[turn]
        clips.append(row)
        if c['category']=='review_quiet':
            gap = next(r for r in removed if r['begin_frame'] <= c['begin_frame'] < c['end_frame'] <= r['end_frame'])
            gap['quiet_review_clips'].append(row['path'])
    after = source.stat()
    if fingerprint != {'bytes': after.st_size, 'mtime_ns': after.st_mtime_ns}:
        raise ValueError('Source changed during segmentation')
    record = {'source': str(source.resolve()), 'source_identity': identity, 'clip_index_start': start_index,
              'source_fingerprint': fingerprint, 'source_sha256': sha256(source), 'settings': dict(SETTINGS),
              'source_frames': len(audio), 'sample_rate': sr, 'loudness': loudness_meta, 'clips': clips,
              'speaker_exclusions': exclusion_meta,
              'excluded_source_intervals': [{'begin_frame': a, 'end_frame': b} for a, b in excluded],
              'allowed_source_intervals': [{'begin_frame': a, 'end_frame': b} for a, b in allowed],
              'removed_from_primary_clips': removed,
              'discarded_short_intervals': planned['discarded_short_intervals'],
              'discarded_boundary_cut_intervals': planned['discarded_boundary_cut_intervals'],
              'primary_kept_frames': planned['primary_kept_frames'],
              'elapsed_seconds': time.monotonic() - started}
    print(f'DONE {source.stem} clips={len(clips)} excluded={sum(b-a for a,b in excluded)/sr:.2f}s '
          f'dropped_boundary_cuts={len(planned["discarded_boundary_cut_intervals"])} '
          f'lufs={loudness_meta["source_lufs"]}->{loudness_meta["output_lufs"]} '
          f'({loudness_meta["applied_gain_db"]:+.2f}dB)', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description='Slice *_vocal.wav masters into sibling clips folders')
    parser.add_argument('--files', nargs='*')
    parser.add_argument('--input', type=Path, required=True, help='preprocessed root or one source folder')
    parser.add_argument('--threshold', type=float, default=-40)
    parser.add_argument('--min-length-ms', type=int, default=4000, help='Minimum clip duration (ms) before first-pass pause cutting')
    parser.add_argument('--residual-gap-ms', type=int, default=500)
    parser.add_argument('--min-interval-ms', '--first-pause-ms', dest='min_interval_ms', type=int, default=400, help='Minimum silence pause for first-pass slicing')
    parser.add_argument('--min-output-seconds', '--min-seconds', dest='min_output_seconds', type=float, default=1, help='Drop final main and quiet clips shorter than this duration')
    parser.add_argument('--max-seconds', type=float, default=16, help='Try pause-based reslicing above this duration; never blindly hard-cut')
    parser.add_argument('--target-seconds', type=float, default=12, help='Preferred length when reslicing an overlong clip')
    parser.add_argument('--long-min-pause-ms', '--second-pause-ms', dest='long_min_pause_ms', type=int, default=200, help='Second-pass pause threshold; only used on overlong clips')
    parser.add_argument('--recover-quiet', action='store_true', help='Explicitly recover weak candidates for diagnostics; disabled by default')
    parser.add_argument('--short-source-no-split-seconds', type=float, default=None,
                        help='Whole source recordings at/below this length keep internal pauses (defaults to min(16, max-seconds)); 0 disables')
    parser.add_argument('--no-boundary-cut-guard', action='store_true',
                        help='Disable inward retract / drop guard for active-speech chops at speaker-exclusion boundaries')
    parser.add_argument('--boundary-retract-pause-ms', type=int, default=150,
                        help='Minimum internal pause (ms) when retracting an abrupt speaker-boundary cut inward')
    parser.add_argument('--no-speaker-filter', action='store_true', help='Deliberately bypass exclusions for clean single-speaker input')
    parser.add_argument('--target-lufs', type=float, default=-20.0, help='Per-session integrated LUFS target measured over allowed single-speaker speech')
    parser.add_argument('--target-peak-db', type=float, default=-1.0, help='Peak ceiling (dBFS) for per-session loudness alignment')
    parser.add_argument('--max-gain-db', type=float, default=12.0, help='Maximum upward gain (dB) allowed during per-session loudness alignment')
    parser.add_argument('--no-loudness-norm', action='store_true', help='Disable per-session loudness alignment and keep raw master amplitude')
    args = parser.parse_args()
    short_no_split = min(16.0, args.max_seconds) if args.short_source_no_split_seconds is None else args.short_source_no_split_seconds
    SETTINGS['threshold_dbfs'] = args.threshold
    SETTINGS['min_length_ms'] = args.min_length_ms
    SETTINGS['residual_gap_ms'] = args.residual_gap_ms
    SETTINGS['min_interval_ms'] = args.min_interval_ms
    SETTINGS['min_output_seconds'] = args.min_output_seconds
    SETTINGS['max_seconds_without_review'] = args.max_seconds
    SETTINGS['soft_target_seconds'] = args.target_seconds
    SETTINGS['long_split_min_pause_ms'] = args.long_min_pause_ms
    SETTINGS['recover_quiet'] = args.recover_quiet
    SETTINGS['short_source_no_split_seconds'] = short_no_split
    SETTINGS['boundary_cut_guard'] = not args.no_boundary_cut_guard
    SETTINGS['boundary_retract_pause_ms'] = args.boundary_retract_pause_ms
    SETTINGS['loudness_norm'] = not args.no_loudness_norm
    SETTINGS['target_lufs'] = args.target_lufs
    SETTINGS['target_peak_db'] = args.target_peak_db
    SETTINGS['max_gain_db'] = args.max_gain_db
    if (not -80 <= args.threshold <= -10 or args.residual_gap_ms < 300
            or not 1000 <= args.min_length_ms <= 30000
            or not SETTINGS['hop_ms'] <= args.min_interval_ms <= SETTINGS['min_length_ms']
            or not math.isfinite(args.min_output_seconds) or not 0 <= args.min_output_seconds <= args.max_seconds
            or not 5 <= args.max_seconds <= 60 or not 1 <= args.target_seconds <= args.max_seconds
            or not SETTINGS['hop_ms'] <= args.long_min_pause_ms <= args.min_interval_ms
            or not math.isfinite(short_no_split)
            or not 0 <= short_no_split <= args.max_seconds
            or not 50 <= args.boundary_retract_pause_ms <= 2000
            or not -40.0 <= args.target_lufs <= -10.0
            or not -12.0 <= args.target_peak_db <= -0.1
            or not 0.0 <= args.max_gain_db <= 30.0):
        raise ValueError('Invalid threshold, loudness target, or residual gap')
    input_dir = args.input.resolve()
    sources = sorted([*input_dir.glob('*_vocal.wav'), *input_dir.glob('*/*_vocal.wav')])
    if args.files:
        requested = set(args.files)
        sources = [p for p in sources if p.stem in requested or p.stem.removesuffix('_vocal') in requested]
        if {p.stem.removesuffix('_vocal') for p in sources} != {s.removesuffix('_vocal') for s in requested}:
            raise ValueError('Some requested files were not found')
    if not sources:
        raise ValueError('No *_vocal.wav inputs')
    for source in sources:
        output = source.parent
        index_path = output / 'clips_index.json'
        index = json.loads(index_path.read_text('utf-8')) if index_path.exists() else {'settings': dict(SETTINGS), 'sources': []}
        if index['settings'] != SETTINGS:
            raise ValueError('Output settings differ; do not overwrite curated clips')
        record = process_source(source, output, no_speaker_filter=args.no_speaker_filter)
        index['sources'] = [r for r in index['sources'] if r['source'] != record['source']] + [record]
        index['sources'].sort(key=lambda r: r['source'])
        save_json(index_path, index)


if __name__ == '__main__':
    main()

