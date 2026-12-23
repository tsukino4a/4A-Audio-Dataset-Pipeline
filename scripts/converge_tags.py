#!/usr/bin/env python3
"""Validate, prescan silence valleys, extract overflow custom_tags, converge synonyms,
and render single-standard English inline [tag] .lab files for 4A-Audio-Dataset-Pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

# Default concise base vocabulary (32 tags: 10 emotion + 12 delivery + 10 vocalization).
CORE_VOCABULARY: Dict[str, List[str]] = {
    "emotion": [
        "happy", "excited", "surprised", "confused", "sad",
        "angry", "annoyed", "nervous", "fearful", "pleading",
    ],
    "delivery": [
        "reading", "soft tone", "whispering", "shouting", "screaming",
        "laughing tone", "crying voice", "tired voice", "mocking tone",
        "rapid speech", "slow speech", "deadpan",
    ],
    "vocalization": [
        "chuckle", "laughing", "breaking into laughter", "sigh", "inhale", "gasping",
        "clearing throat", "sobbing", "tsk", "yawn",
    ],
}

# Optional detailed extension (+5 tags; enabled on demand when finer granularity is needed).
EXTENDED_VOCABULARY: Dict[str, List[str]] = {
    "emotion": ["amused", "teasing", "agitated", "affectionate"],
    "delivery": ["breathy voice"],
    "vocalization": [],
}

# Chinese 1-to-1 mirror of the concise 32-tag base vocabulary (+5 extended).
CORE_VOCABULARY_ZH: Dict[str, List[str]] = {
    "emotion": [
        "开心", "兴奋", "惊讶", "困惑", "悲伤",
        "愤怒", "不耐烦", "紧张", "害怕", "恳求",
    ],
    "delivery": [
        "朗读", "柔和", "耳语", "喊叫", "尖叫",
        "笑腔", "哭腔", "疲惫", "模仿嘲弄",
        "急说", "慢说", "棒读",
    ],
    "vocalization": [
        "轻笑", "大笑", "破功笑", "叹气", "深吸气", "倒吸凉气",
        "清嗓", "抽泣", "咂舌", "打哈欠",
    ],
}

EXTENDED_VOCABULARY_ZH: Dict[str, List[str]] = {
    "emotion": ["好笑", "调侃", "急躁", "亲昵"],
    "delivery": ["气声"],
    "vocalization": [],
}

EN_TO_ZH_TAG_MAP: Dict[str, str] = {
    en: zh
    for grp in ("emotion", "delivery", "vocalization")
    for en, zh in zip(
        CORE_VOCABULARY[grp] + EXTENDED_VOCABULARY[grp],
        CORE_VOCABULARY_ZH[grp] + EXTENDED_VOCABULARY_ZH[grp],
    )
}
ZH_TO_EN_TAG_MAP: Dict[str, str] = {zh: en for en, zh in EN_TO_ZH_TAG_MAP.items()}

CORE_EN_EMOTION_SET = set(CORE_VOCABULARY["emotion"]) | set(EXTENDED_VOCABULARY["emotion"])
CORE_EN_DELIVERY_SET = set(CORE_VOCABULARY["delivery"]) | set(EXTENDED_VOCABULARY["delivery"])
CORE_EN_VOCALIZATION_SET = set(CORE_VOCABULARY["vocalization"])
CORE_EN_ALL_SET = CORE_EN_EMOTION_SET | CORE_EN_DELIVERY_SET | CORE_EN_VOCALIZATION_SET

CORE_ZH_EMOTION_SET = set(CORE_VOCABULARY_ZH["emotion"]) | set(EXTENDED_VOCABULARY_ZH["emotion"])
CORE_ZH_DELIVERY_SET = set(CORE_VOCABULARY_ZH["delivery"]) | set(EXTENDED_VOCABULARY_ZH["delivery"])
CORE_ZH_VOCALIZATION_SET = set(CORE_VOCABULARY_ZH["vocalization"])
CORE_ZH_ALL_SET = CORE_ZH_EMOTION_SET | CORE_ZH_DELIVERY_SET | CORE_ZH_VOCALIZATION_SET

CORE_EMOTION_SET = CORE_EN_EMOTION_SET | CORE_ZH_EMOTION_SET
CORE_DELIVERY_SET = CORE_EN_DELIVERY_SET | CORE_ZH_DELIVERY_SET
CORE_VOCALIZATION_SET = CORE_EN_VOCALIZATION_SET | CORE_ZH_VOCALIZATION_SET
CORE_ALL_SET = CORE_EMOTION_SET | CORE_DELIVERY_SET | CORE_VOCALIZATION_SET
VALID_TAG_LANGS = ("en", "zh")
DEFAULT_TAG_LANG = "en"

EMOTION_ZH_NAMES: Dict[str, str] = {
    "happy": "开心", "excited": "兴奋", "surprised": "惊讶", "confused": "困惑",
    "sad": "悲伤", "angry": "愤怒", "annoyed": "不耐烦", "nervous": "紧张",
    "fearful": "害怕", "pleading": "恳求",
    "amused": "好笑", "teasing": "调侃", "agitated": "急躁", "affectionate": "亲昵",
}

MIN_ANNOTATION_SECONDS = 2


def joint_prompt(lang: str = DEFAULT_TAG_LANG):
    """The worker and the multimodal API use the same annotation instructions (default English tags, optional Chinese)."""
    if lang not in VALID_TAG_LANGS:
        raise ValueError(f"Unsupported tag language: {lang!r} (choose 'en' or 'zh')")
    doc = (Path(__file__).resolve().parents[1] / "references/annotation.md").read_text(encoding="utf8")
    fence = chr(96) * 3
    marker = "**System Prompt（英文标签版" if lang == "en" else "**System Prompt（中文标签版"
    section = doc.split(marker, 1)[1] if marker in doc else doc.split("**System Prompt", 1)[1]
    return section.split(fence + "text", 1)[1].split(fence, 1)[0].strip()


def quality_rule(lang: str = DEFAULT_TAG_LANG):
    rule = joint_prompt(lang).partition("去留判定\n")[2].splitlines()
    if not rule:
        raise ValueError("Missing quality instructions")
    return rule[0]


def emotion_rule(lang: str = DEFAULT_TAG_LANG):
    block = joint_prompt(lang).split("规则：", 1)[0]
    rule = block.partition("情绪判定硬规则")[2].strip()
    if not rule:
        raise ValueError("Missing emotion instructions")
    return rule


def eligible_wavs(paths):
    """Gate standalone model input by exact source frames before any inference."""
    import soundfile as sf

    eligible = []
    for path in paths:
        info = sf.info(str(path))
        if info.frames >= info.samplerate * MIN_ANNOTATION_SECONDS:
            eligible.append(path)
    if len(eligible) != len(paths):
        print(f"Skipped {len(paths)-len(eligible)} clips shorter than 2 s")
    if not eligible:
        raise ValueError("No clips reach the 2 s annotation minimum")
    return eligible


TTS_FIELDS = ("id", "description", "intensity", "annotated_text", "status", "speaker", "cut", "confidence", "note")
VALID_STATUS = {"keep", "review", "singing", "drop"}
VALID_SPEAKER = {"target", "mixed", "other", "uncertain"}
VALID_CUT = {"clean", "head", "tail", "both", "uncertain"}
VALID_CONFIDENCE = {"high", "medium", "low"}
VALID_INTENSITY = {"none", "mild", "clear", "strong"}
BANNED_TAGS = {"pause", "neutral", "normal", "停顿", "中性", "正常"}

CUSTOM_TAG_RE = re.compile(r"^[a-z][a-z0-9 -]{1,39}$")
CUSTOM_ZH_TAG_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9][\u4e00-\u9fffA-Za-z0-9 ·_-]{0,15}$")
BRACKET_TOKEN_RE = re.compile(r"\[([^\[\]\r\n]+)\]")
CLAUSE_BOUNDARY_CHARS = set("，。！？；：、…—,.!?;: \t\n]")
QUOTE_CHARS = set('"\'“”‘’')


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def parse_annotated_text_to_segments(text: str) -> List[Dict[str, Any]]:
    """Parse flat inline `[tag] text` string into structured `segments`."""
    raw = (text or "").strip()
    if not raw:
        return []
    segments: List[Dict[str, Any]] = []
    pending_speech_tags: List[str] = []
    pending_custom = ""

    pos = 0
    for m in BRACKET_TOKEN_RE.finditer(raw):
        chunk = raw[pos : m.start()].strip()
        if chunk:
            segments.append(
                {
                    "kind": "speech",
                    "text": chunk,
                    "tags": pending_speech_tags,
                    "custom_tag": pending_custom,
                }
            )
            pending_speech_tags = []
            pending_custom = ""

        tok = m.group(1).strip()
        if tok in CORE_VOCALIZATION_SET:
            segments.append({"kind": "event", "text": "", "tags": [tok], "custom_tag": ""})
        elif tok in CORE_EMOTION_SET or tok in CORE_DELIVERY_SET:
            pending_speech_tags.append(tok)
        else:
            if not pending_custom:
                pending_custom = tok
            else:
                pending_speech_tags.append(tok)
        pos = m.end()

    tail = raw[pos:].strip()
    if tail:
        segments.append(
            {
                "kind": "speech",
                "text": tail,
                "tags": pending_speech_tags,
                "custom_tag": pending_custom,
            }
        )
    elif pending_speech_tags or pending_custom:
        # Trailing standalone tag treated as event
        segments.append(
            {
                "kind": "event",
                "text": "",
                "tags": pending_speech_tags,
                "custom_tag": pending_custom,
            }
        )
    return segments


def plain_transcript(annotated_text: str) -> str:
    return BRACKET_TOKEN_RE.sub("", annotated_text).strip()


def speech_status(status, speaker, cut):
    """Apply explicit listening decisions, without interpreting text or confidence."""
    if status not in VALID_STATUS:
        raise ValueError("Invalid speech status")
    if speaker in ("mixed", "other") or cut in ("head", "tail", "both"):
        return "drop"
    if status != "drop" and (speaker == "uncertain" or cut == "uncertain"):
        return "review"
    return status


def flat_annotation(row, tag_lang: Optional[str] = None):
    """Validate and keep the canonical 9-field flat annotation. Derive ASR locally."""
    if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in TTS_FIELDS):
        raise ValueError("TTS requires 9-field joint audio annotation (id, description, intensity, annotated_text, status, speaker, cut, confidence, note)")
    result = {k: row[k] for k in TTS_FIELDS}
    result["status"] = speech_status(result["status"], result["speaker"], result["cut"])
    errors = validate_record(result, tag_lang=tag_lang)
    if errors:
        raise ValueError(f"Invalid TTS annotation: {errors[0]}")
    result["asr"] = plain_transcript(result["annotated_text"])
    return result


def mapped_unit(unit, mapping, drops=None):
    """Preserve inline text verbatim except for mapped or dropped labels."""
    def replace(match):
        tag = match[1].strip()
        target = mapping.get(tag, tag)
        if not target or (drops and target in drops):
            return ""
        return match[0] if target == tag else f"[{target}]"

    ann = BRACKET_TOKEN_RE.sub(replace, unit["annotated_text"])
    return dict(unit, annotated_text=ann, asr=plain_transcript(ann))


def _check_balanced_brackets(text: str) -> Optional[str]:
    depth = 0
    for ch in text:
        if ch == "[":
            depth += 1
            if depth > 1:
                return "nested '[' in annotated_text"
        elif ch == "]":
            depth -= 1
            if depth < 0:
                return "unmatched ']' in annotated_text"
    if depth != 0:
        return "unclosed '[' in annotated_text"
    return None


def _tag_language_error(tag: str, tag_lang: Optional[str]) -> Optional[str]:
    if not tag_lang:
        return None
    if tag_lang not in VALID_TAG_LANGS:
        return f"invalid tag_lang: {tag_lang!r}"
    t = tag.strip()
    if not t:
        return None
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in t)
    if tag_lang == "en":
        if has_cjk or t in CORE_ZH_ALL_SET:
            return f"tag language mismatch (expected 'en'): {t!r}"
    elif tag_lang == "zh":
        if t in CORE_EN_ALL_SET or not has_cjk:
            return f"tag language mismatch (expected 'zh'): {t!r}"
    return None


def _is_valid_custom_tag(tag: str, tag_lang: Optional[str] = None) -> Optional[str]:
    t = tag.strip()
    if not t:
        return None
    if any(q in t for q in QUOTE_CHARS):
        return f"quotes forbidden in custom_tag: {t!r}"
    if t.lower() in CORE_EMOTION_SET:
        return "use tags for core emotions"
    if t.lower() in BANNED_TAGS:
        return f"banned tag in custom_tag: {t!r}"
    lang_err = _tag_language_error(t, tag_lang)
    if lang_err:
        return lang_err
    if CUSTOM_TAG_RE.match(t):
        words = t.split()
        if not (1 <= len(words) <= 4):
            return f"custom_tag exceeds 4 words ({len(words)}): {t!r}"
        return None
    if any("\u4e00" <= ch <= "\u9fff" for ch in t) and CUSTOM_ZH_TAG_RE.match(t):
        return None
    return f"custom_tag must be 1-4 lowercase English words or a concise Chinese tag: {t!r}"


def validate_record(rec: Dict[str, Any], tag_lang: Optional[str] = None) -> List[str]:
    """Validate a single canonical flat `annotated_text` annotation record."""
    errs: List[str] = []
    cid = rec.get("id", "<missing_id>")
    if not rec.get("id"):
        errs.append("missing 'id'")

    status = rec.get("status")
    speaker = rec.get("speaker")
    cut = rec.get("cut")
    confidence = rec.get("confidence")
    intensity = rec.get("intensity")

    if status is not None and status not in VALID_STATUS:
        errs.append(f"invalid status: {status!r}")
    if speaker is not None and speaker not in VALID_SPEAKER:
        errs.append(f"invalid speaker: {speaker!r}")
    if cut is not None and cut not in VALID_CUT:
        errs.append(f"invalid cut: {cut!r}")
    if confidence is not None and confidence not in VALID_CONFIDENCE:
        errs.append(f"invalid confidence: {confidence!r}")
    if intensity is not None and intensity not in VALID_INTENSITY:
        errs.append(f"invalid intensity: {intensity!r}")

    if status == "drop":
        return errs

    if status == "keep":
        if speaker != "target" or cut != "clean":
            errs.append(f"status=keep requires speaker=target & cut=clean (got speaker={speaker!r}, cut={cut!r})")
    elif status == "singing":
        if speaker != "target":
            errs.append(f"status=singing requires speaker=target (got speaker={speaker!r})")

    raw_ann = rec.get("annotated_text")
    if raw_ann is None:
        if status == "singing":
            return [f"{cid}: {e}" for e in errs]
        errs.append("main: missing 'annotated_text'")
        return [f"{cid}: {e}" for e in errs]

    b_err = _check_balanced_brackets(raw_ann)
    if b_err:
        errs.append(f"main: {b_err}")
        return [f"{cid}: {e}" for e in errs]

    for m in BRACKET_TOKEN_RE.finditer(raw_ann):
        inner = m.group(1).strip()
        if not inner:
            errs.append("main: empty [] tag")
        elif inner.lower() in BANNED_TAGS:
            errs.append(f"main: banned tag [{inner}]")
        elif any(q in inner for q in QUOTE_CHARS):
            errs.append(f"main: quotes inside [{inner}]")
        else:
            l_err = _tag_language_error(inner, tag_lang)
            if l_err:
                errs.append(f"main: {l_err}")
        if inner not in CORE_VOCALIZATION_SET:
            pos = m.start()
            if pos > 0 and raw_ann[pos - 1] not in CLAUSE_BOUNDARY_CHARS:
                errs.append(f"main: mid-word style tag [{inner}] at pos {pos}")

    segs = parse_annotated_text_to_segments(raw_ann)
    if not segs and status == "keep":
        errs.append("main: empty text for status=keep")
        return [f"{cid}: {e}" for e in errs]

    for s_idx, seg in enumerate(segs):
        kind = seg.get("kind", "speech")
        tags = list(seg.get("tags") or [])
        custom = (seg.get("custom_tag") or "").strip()
        text = (seg.get("text") or "").strip()

        if kind == "event":
            if text:
                errs.append(f"main.seg[{s_idx}]: event segment must have empty text")
            if len(tags) + (1 if custom else 0) != 1:
                errs.append(f"main.seg[{s_idx}]: event segment must have exactly 1 tag")
            for t in tags:
                if t not in CORE_VOCALIZATION_SET:
                    errs.append(f"main.seg[{s_idx}]: invalid core vocalization tag {t!r}")
                else:
                    l_err = _tag_language_error(t, tag_lang)
                    if l_err:
                        errs.append(f"main.seg[{s_idx}]: {l_err}")
            if custom:
                c_err = _is_valid_custom_tag(custom, tag_lang=tag_lang)
                if c_err:
                    errs.append(f"main.seg[{s_idx}]: {c_err}")
        elif kind == "speech":
            if "[" in text or "]" in text:
                errs.append(f"main.seg[{s_idx}]: brackets forbidden inside speech text")
            if not text:
                errs.append(f"main.seg[{s_idx}]: speech segment has empty text")
            emo_cnt = 0
            dlv_cnt = 0
            for t in tags:
                if t in CORE_EMOTION_SET:
                    emo_cnt += 1
                elif t in CORE_DELIVERY_SET:
                    dlv_cnt += 1
                else:
                    errs.append(f"main.seg[{s_idx}]: non-core tag {t!r} in 'tags' (use custom_tag)")
                l_err = _tag_language_error(t, tag_lang)
                if l_err:
                    errs.append(f"main.seg[{s_idx}]: {l_err}")
            if emo_cnt > 1 or dlv_cnt > 1:
                errs.append(f"main.seg[{s_idx}]: at most 1 emotion & 1 delivery allowed (got emo={emo_cnt}, dlv={dlv_cnt})")
            if custom:
                c_err = _is_valid_custom_tag(custom, tag_lang=tag_lang)
                if c_err:
                    errs.append(f"main.seg[{s_idx}]: {c_err}")
                elif len(custom) >= 2 and text.lower().startswith(custom.lower()):
                    errs.append(f"main.seg[{s_idx}]: custom_tag repeats transcript text {custom!r}")
            if len(tags) + (1 if custom else 0) > 2:
                errs.append(f"main.seg[{s_idx}]: at most 2 total tags per speech segment")
        else:
            errs.append(f"main.seg[{s_idx}]: unknown kind {kind!r}")

    return [f"{cid}: {e}" for e in errs]


def load_records(input_path: Path) -> List[Dict[str, Any]]:
    p = input_path.resolve()
    if p.is_file():
        if p.suffix.lower() == ".jsonl":
            rows = []
            with p.open("r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            return rows
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, list) else data.get("items", [data])
        if p.suffix.lower() == ".lab":
            return [{"id": p.stem, "annotated_text": p.read_text(encoding="utf-8-sig").strip()}]
        raise ValueError(f"Unsupported file type: {p}")

    if p.is_dir():
        rows = []
        jsons = sorted(p.rglob("*.json"))
        labs = sorted(p.rglob("*.lab"))
        if jsons:
            for jp in jsons:
                data = json.loads(jp.read_text(encoding="utf-8-sig"))
                if isinstance(data, list):
                    rows.extend(data)
                elif isinstance(data, dict) and "items" in data:
                    rows.extend(data["items"])
                else:
                    rows.append(data)
            return rows
        for lp in labs:
            rows.append({"id": lp.stem, "annotated_text": lp.read_text(encoding="utf-8-sig").strip()})
        return rows
    raise FileNotFoundError(p)


def cmd_prescan(args: argparse.Namespace) -> None:
    import numpy as np
    import soundfile as sf

    wav_dir = args.wav_dir.resolve()
    wavs = sorted(wav_dir.glob("*.wav"))
    if not wavs:
        raise SystemExit(f"No .wav files found in {wav_dir}")

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    min_gap = float(args.min_gap_sec)

    written = 0
    with_valleys = 0
    with out_path.open("w", encoding="utf-8") as f:
        for wp in wavs:
            data, sr = sf.read(str(wp), dtype="float32", always_2d=False)
            wav = data.mean(axis=1) if data.ndim > 1 else data
            dur = len(wav) / float(sr) if sr > 0 else 0.0
            peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
            rms = float(np.sqrt(np.mean(wav * wav))) if len(wav) else 0.0

            hop = max(1, int(round(sr * 0.010)))
            win = max(hop, int(round(sr * 0.025)))
            n_frames = max(1, (len(wav) - win) // hop + 1)
            frame_rms = np.empty(n_frames, dtype=np.float32)
            for i in range(n_frames):
                seg = wav[i * hop : i * hop + win]
                frame_rms[i] = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0

            active = frame_rms[frame_rms > 0.01]
            med_rms = float(np.median(active)) if len(active) else rms
            thresh = max(0.008, med_rms * 0.12)
            is_sil = frame_rms < thresh

            valleys: List[Dict[str, float]] = []
            min_frames = max(1, int(round(min_gap / 0.010)))
            i = 0
            while i < n_frames:
                if not is_sil[i]:
                    i += 1
                    continue
                j = i
                while j < n_frames and is_sil[j]:
                    j += 1
                if (j - i) >= min_frames:
                    t_start = (i * hop) / float(sr)
                    t_end = min(dur, ((j - 1) * hop + win) / float(sr))
                    if t_start >= 1.2 and (dur - t_end) >= 1.2 and (t_end - t_start) >= min_gap:
                        inner_i = i + max(0, (j - i) // 5)
                        inner_j = j - max(0, (j - i) // 5)
                        if inner_j <= inner_i:
                            inner_i, inner_j = i, j
                        best_f = inner_i + int(np.argmin(frame_rms[inner_i:inner_j]))
                        c_samp = min(len(wav) - 1, best_f * hop + win // 2)
                        rad = int(round(sr * 0.015))
                        lo, hi = max(1, c_samp - rad), min(len(wav) - 1, c_samp + rad)
                        seg_w = wav[lo:hi]
                        zc = np.where(np.signbit(seg_w[:-1]) != np.signbit(seg_w[1:]))[0]
                        split_samp = lo + int(zc[np.argmin(np.abs(zc - (c_samp - lo)))]) if len(zc) else c_samp
                        valleys.append(
                            {
                                "start": round(t_start, 3),
                                "end": round(t_end, 3),
                                "split_sec": round(split_samp / float(sr), 3),
                                "dur": round(t_end - t_start, 3),
                            }
                        )
                i = j

            if valleys:
                with_valleys += 1
            rec = {
                "id": wp.stem,
                "wav_path": str(wp),
                "duration_sec": round(dur, 3),
                "sample_rate": int(sr),
                "peak": round(peak, 4),
                "rms_db": round(20.0 * float(np.log10(max(rms, 1e-8))), 2),
                "silence_valleys": valleys,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(json.dumps({"prescanned": written, "with_silence_valleys": with_valleys, "output": str(out_path)}, ensure_ascii=False, indent=2))


def cmd_validate(args: argparse.Namespace) -> None:
    records = load_records(args.input)
    tag_lang = getattr(args, "tag_lang", None)
    all_errors: List[str] = []
    invalid_records = 0
    for rec in records:
        errs = validate_record(rec, tag_lang=tag_lang)
        if errs:
            invalid_records += 1
            all_errors.extend(errs)
    summary = {
        "total": len(records),
        "valid": len(records) - invalid_records,
        "invalid": invalid_records,
        "error_count": len(all_errors),
        "errors": all_errors[:100],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if invalid_records > 0:
        raise SystemExit(1)


def _iter_record_segments(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    if rec.get("annotated_text"):
        return parse_annotated_text_to_segments(rec["annotated_text"])
    return []


def cmd_extract_custom(args: argparse.Namespace) -> None:
    records = load_records(args.input)
    occ = Counter()
    files = Counter()
    examples: Dict[str, List[Dict[str, str]]] = {}

    for rec in records:
        if rec.get("status") == "drop":
            continue
        cid = rec.get("id", "")
        seen_in_file = set()
        for seg in _iter_record_segments(rec):
            c = (seg.get("custom_tag") or "").strip().lower()
            candidates = [c] if c else []
            for t in seg.get("tags") or []:
                tl = (t or "").strip().lower()
                if tl and tl not in CORE_ALL_SET:
                    candidates.append(tl)
            for tag in candidates:
                occ[tag] += 1
                seen_in_file.add(tag)
                ex_list = examples.setdefault(tag, [])
                if len(ex_list) < 3:
                    ex_list.append({"id": cid, "text": (seg.get("text") or "")[:40]})
        for tag in seen_in_file:
            files[tag] += 1

    items = [
        {"tag": tag, "files": files[tag], "occurrences": count, "examples": examples.get(tag, [])}
        for tag, count in occ.most_common()
    ]
    report = {
        "scanned_records": len(records),
        "unique_custom_tags": len(items),
        "total_custom_occurrences": sum(occ.values()),
        "items": items,
    }
    if args.output:
        out = args.output.resolve()
        save_json(out, report)
        md_lines = [
            "# 溢出 custom_tag 频次表",
            "",
            f"- 扫描条目：{len(records)} | 唯一溢出词：{len(items)} | 总出现次数：{sum(occ.values())}",
            "",
            "| custom_tag | 文件数 | 出现次数 | 示例 |",
            "| :--- | ---: | ---: | :--- |",
        ]
        for it in items:
            ex_s = "；".join(f"`{e['id']}` {e['text']}" for e in it["examples"]).replace("|", "\\|")
            md_lines.append(f"| `{it['tag']}` | {it['files']} | {it['occurrences']} | {ex_s} |")
        out.with_suffix(".md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _index_source_wavs(src_wav_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    candidates = [*sorted(src_wav_dir.glob("*.wav")), *sorted(src_wav_dir.glob("*/clips/*.wav"))]
    for wp in candidates:
        stem = wp.stem
        prev = index.get(stem)
        if prev is not None and prev.resolve() != wp.resolve():
            raise ValueError(f"Duplicate source WAV stem {stem!r}: {prev} vs {wp}")
        index[stem] = wp
    return index


def cmd_apply_map(args: argparse.Namespace, *, sources=None) -> None:
    records = load_records(args.input)
    for rec in records:
        if validate_record(rec):
            raise ValueError(f"Invalid annotation, run validate first: {rec.get('id')}")
    tag_map: Dict[str, str] = {}
    if args.map:
        tag_map = json.loads(args.map.resolve().read_text(encoding="utf-8-sig"))

    for raw, target in tag_map.items():
        if (target or "").strip().lower() in CORE_EMOTION_SET and raw != target:
            raise ValueError("Tag mapping cannot introduce an emotion")

    drop_custom: set = set()
    if args.drop_below_min and args.min_count > 1:
        occ = Counter()
        for rec in records:
            if rec.get("status") == "drop":
                continue
            for seg in _iter_record_segments(rec):
                c = (seg.get("custom_tag") or "").strip().lower()
                if c:
                    mapped = tag_map.get(c, c).strip().lower()
                    if mapped and mapped not in CORE_ALL_SET:
                        occ[mapped] += 1
        drop_custom = {t for t, cnt in occ.items() if cnt < args.min_count}

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_wav_dir = args.source_wav_dir.resolve() if args.source_wav_dir else None
    export_wavs = (sources is not None or src_wav_dir is not None) and args.copy_wavs
    wav_index = sources if sources is not None else (_index_source_wavs(src_wav_dir) if export_wavs else {})
    if export_wavs:
        import soundfile as sf
        for record in records:
            src = wav_index.get(record["id"])
            if src:
                info = sf.info(str(src))
                if info.frames < info.samplerate * MIN_ANNOTATION_SECONDS:
                    raise ValueError(f"Input shorter than 2 seconds: {record['id']}")
    labs_dir = out_dir / "labs"
    wavs_dir = out_dir / "wavs"
    if export_wavs:
        wavs_dir.mkdir(parents=True, exist_ok=True)
    else:
        labs_dir.mkdir(parents=True, exist_ok=True)

    exported_rows: List[Dict[str, Any]] = []
    labs_written = 0
    wavs_copied = 0

    for rec in records:
        status = rec.get("status", "keep")
        if status == "drop":
            exported_rows.append(rec)
            continue

        emit_lab = (status == "keep") or (args.include_review and status == "review")
        row_out = mapped_unit(rec, tag_map, drop_custom)
        ann = row_out["annotated_text"]
        if emit_lab and ann:
            if export_wavs:
                src_w = wav_index.get(rec["id"])
                if src_w is None or not src_w.is_file():
                    raise FileNotFoundError(f"Missing source wav: {rec['id']}.wav under {src_wav_dir}")
                shutil.copy2(src_w, wavs_dir / f"{rec['id']}.wav")
                (wavs_dir / f"{rec['id']}.lab").write_text(ann, encoding="utf-8")
                row_out["audio"] = f"wavs/{rec['id']}.wav"
                row_out["lab"] = f"wavs/{rec['id']}.lab"
                wavs_copied += 1
                labs_written += 1
            else:
                (labs_dir / f"{rec['id']}.lab").write_text(ann, encoding="utf-8")
                row_out["lab"] = f"labs/{rec['id']}.lab"
                labs_written += 1
        exported_rows.append(row_out)

    summary_path = out_dir / "summary.jsonl"
    with summary_path.open("w", encoding="utf-8") as f:
        for r in exported_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    result_summary: Dict[str, Any] = {
        "exported_records": len(exported_rows),
        "labs_written": labs_written,
        "wavs_copied": wavs_copied,
        "dropped_rare_custom_tags": sorted(drop_custom),
        "summary_jsonl": str(summary_path),
    }
    if export_wavs:
        result_summary["wavs_dir"] = str(wavs_dir)
    else:
        result_summary["labs_dir"] = str(labs_dir)
    print(json.dumps(result_summary, ensure_ascii=False, indent=2))


def _load_speech_clip_lookup(preprocessed: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return (clip_id -> meta, stem -> source_meta) from speech clips_index.json files."""
    index_paths = sorted(
        {
            p.resolve()
            for p in [preprocessed / "clips_index.json", *preprocessed.glob("*/clips_index.json")]
            if p.is_file()
        }
    )
    if not index_paths:
        raise SystemExit(f"No speech clips_index.json found under: {preprocessed}")

    clip_lookup: Dict[str, Dict[str, Any]] = {}
    source_lookup: Dict[str, Dict[str, Any]] = {}
    for idx_path in index_paths:
        data = json.loads(idx_path.read_text(encoding="utf-8-sig"))
        if data.get("mode") == "singing":
            continue
        for src in data.get("sources", []):
            vocal_master = Path(src["source"])
            sr = int(src.get("sample_rate", 44100))
            source_frames = int(src["source_frames"])
            ident = src.get("source_identity") or {}
            stem = ident.get("output_stem") or vocal_master.stem.removesuffix("_vocal")
            group_name = ident.get("output_group") or vocal_master.parent.name
            excluded = sorted((int(r["begin_frame"]), int(r["end_frame"])) for r in src.get("excluded_source_intervals", []))
            source_lookup[stem] = {
                "stem": stem,
                "group": group_name,
                "vocal_master": vocal_master,
                "sr": sr,
                "source_frames": source_frames,
                "excluded": excluded,
            }
            for clip in src.get("clips", []):
                cid = Path(clip["path"]).stem
                clip_lookup[cid] = {
                    "stem": stem,
                    "group": group_name,
                    "vocal_master": vocal_master,
                    "sr": sr,
                    "source_frames": source_frames,
                    "begin_frame": int(clip["begin_frame"]),
                    "end_frame": int(clip["end_frame"]),
                    "excluded": excluded,
                }
    return clip_lookup, source_lookup


def _resolve_raw_audio_map(preprocessed: Path, raw_dir_arg: Optional[Path], source_lookup: Dict[str, Dict[str, Any]]) -> Dict[str, Path]:
    raw_map: Dict[str, Path] = {}
    for cand in (preprocessed / "preprocess_manifest.json", preprocessed.parent / "preprocess_manifest.json"):
        if cand.is_file():
            manifest = json.loads(cand.read_text(encoding="utf-8-sig"))
            for stem, row in (manifest.get("files") or {}).items():
                for key in ("audio", "source"):
                    val = row.get(key)
                    if val and Path(val).is_file():
                        raw_map[stem] = Path(val).resolve()
                        break
            break

    raw_dir = raw_dir_arg.resolve() if raw_dir_arg else (preprocessed.parent / "RAW")
    if raw_dir.is_dir():
        ext_priority = [".wav", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".aac", ".mp4", ".mkv", ".mov", ".webm"]
        for stem, meta in source_lookup.items():
            if stem in raw_map:
                continue
            search_dirs = [raw_dir / meta["group"], raw_dir]
            found = None
            for sdir in search_dirs:
                if not sdir.is_dir():
                    continue
                for ext in ext_priority:
                    cand = sdir / f"{stem}{ext}"
                    if cand.is_file():
                        found = cand.resolve()
                        break
                if found:
                    break
            if found:
                raw_map[stem] = found
    return raw_map


def _slice_raw_span(raw_path: Path, dst_wav: Path, begin_frame: int, end_frame: int, sr: int) -> None:
    import soundfile as sf

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_wav.with_suffix(".partial.wav")
    try:
        info = sf.info(str(raw_path))
        if info.samplerate == sr and end_frame <= info.frames:
            with sf.SoundFile(str(raw_path)) as handle:
                handle.seek(begin_frame)
                seg = handle.read(end_frame - begin_frame, dtype="float32", always_2d=False)
            sf.write(str(tmp), seg, sr, format="WAV", subtype="FLOAT")
            tmp.replace(dst_wav)
            return
    except Exception:
        pass

    start_sec = begin_frame / float(sr)
    dur_sec = max(0.05, (end_frame - begin_frame) / float(sr))
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{start_sec:.6f}", "-t", f"{dur_sec:.6f}",
            "-i", str(raw_path), "-map", "0:a:0", "-vn",
            "-ar", str(sr), "-c:a", "pcm_f32le", str(tmp),
        ],
        check=True,
        capture_output=True,
        timeout=300,
    )
    tmp.replace(dst_wav)


def _overlaps_any(a: int, b: int, intervals: List[Tuple[int, int]]) -> bool:
    return any(a < y and b > x for x, y in intervals)


def cmd_locate_singing(args: argparse.Namespace) -> None:
    """Localize status=singing detections onto the original timeline, merge consecutive passages,
    and extract lossless RAW + vocal master spans for the Singing pipeline."""
    import soundfile as sf

    records = load_records(args.input)
    preprocessed = args.preprocessed.resolve()
    clip_lookup, source_lookup = _load_speech_clip_lookup(preprocessed)
    raw_map = _resolve_raw_audio_map(preprocessed, args.raw_dir, source_lookup)

    singing_by_stem: Dict[str, List[Dict[str, Any]]] = {}
    blocked_by_stem: Dict[str, List[Tuple[int, int]]] = {}
    master_cache: Dict[Path, Any] = {}

    def extract_text(item: Dict[str, Any]) -> str:
        if item.get("asr"):
            return str(item["asr"]).strip()
        if item.get("annotated_text"):
            return plain_transcript(item["annotated_text"])
        return ""

    for rec in records:
        top_status = rec.get("status", "keep")
        cid = rec.get("id", "")
        meta = clip_lookup.get(cid)
        if not meta:
            continue
        b_frame, e_frame = meta["begin_frame"], meta["end_frame"]
        if e_frame <= b_frame:
            continue
        if top_status == "singing":
            singing_by_stem.setdefault(meta["stem"], []).append(
                {
                    "begin_frame": b_frame,
                    "end_frame": e_frame,
                    "clip_id": cid,
                    "draft_lyric": extract_text(rec),
                }
            )
        else:
            blocked_by_stem.setdefault(meta["stem"], []).append((b_frame, e_frame))

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_spans_dir = out_dir / "raw_spans"
    vocal_masters_dir = out_dir / "vocal_masters"

    exported_spans: List[Dict[str, Any]] = []
    skipped_short: List[Dict[str, Any]] = []

    for stem, items in sorted(singing_by_stem.items()):
        smeta = source_lookup[stem]
        sr = smeta["sr"]
        total_frames = smeta["source_frames"]
        excluded = smeta["excluded"]
        non_singing = sorted(blocked_by_stem.get(stem, []))
        barriers = sorted(excluded + non_singing)
        merge_gap_frames = round(max(0.0, args.merge_gap_sec) * sr)
        lead_pad = round(max(0, args.lead_pad_ms) * sr / 1000.0)
        trail_pad = round(max(0, args.trail_pad_ms) * sr / 1000.0)
        min_frames = round(max(0.0, args.min_duration_sec) * sr)

        items.sort(key=lambda x: (x["begin_frame"], x["end_frame"]))
        merged_groups: List[Dict[str, Any]] = []
        for it in items:
            if merged_groups:
                prev = merged_groups[-1]
                gap = it["begin_frame"] - prev["end_frame"]
                if gap <= merge_gap_frames and not _overlaps_any(prev["end_frame"], it["begin_frame"], barriers):
                    prev["end_frame"] = max(prev["end_frame"], it["end_frame"])
                    prev["clips"].append(it["clip_id"])
                    if it["draft_lyric"]:
                        prev["lyrics"].append(it["draft_lyric"])
                    continue
            merged_groups.append(
                {
                    "begin_frame": it["begin_frame"],
                    "end_frame": it["end_frame"],
                    "clips": [it["clip_id"]],
                    "lyrics": [it["draft_lyric"]] if it["draft_lyric"] else [],
                }
            )

        raw_path = raw_map.get(stem)
        vocal_master = smeta["vocal_master"]
        span_counter = 0

        for g_idx, grp in enumerate(merged_groups):
            b0, e0 = grp["begin_frame"], grp["end_frame"]
            left_limit = 0
            if g_idx > 0:
                left_limit = max(left_limit, (merged_groups[g_idx - 1]["end_frame"] + b0) // 2)
            for bx, by in barriers:
                if by <= b0:
                    left_limit = max(left_limit, by)
            right_limit = total_frames
            if g_idx + 1 < len(merged_groups):
                right_limit = min(right_limit, (e0 + merged_groups[g_idx + 1]["begin_frame"]) // 2)
            for bx, by in barriers:
                if bx >= e0:
                    right_limit = min(right_limit, bx)

            b_final = max(left_limit, b0 - lead_pad)
            e_final = min(right_limit, e0 + trail_pad)
            if e_final - b_final < min_frames:
                skipped_short.append(
                    {
                        "source_stem": stem,
                        "begin_frame": b_final,
                        "end_frame": e_final,
                        "duration_seconds": round((e_final - b_final) / float(sr), 3),
                        "source_clips": grp["clips"],
                    }
                )
                continue

            span_counter += 1
            span_id = f"{stem}_sing{span_counter:03d}"
            vocal_rel = None
            raw_rel = None

            if not args.no_audio:
                if vocal_master.is_file():
                    vocal_masters_dir.mkdir(parents=True, exist_ok=True)
                    v_dst = vocal_masters_dir / f"{span_id}_vocal.wav"
                    v_seg = read_master_clip(vocal_master, b_final, e_final)
                    v_tmp = v_dst.with_suffix(".partial.wav")
                    sf.write(str(v_tmp), v_seg, sr, format="WAV", subtype="FLOAT")
                    v_tmp.replace(v_dst)
                    vocal_rel = f"vocal_masters/{v_dst.name}"
                if raw_path and raw_path.is_file():
                    raw_spans_dir.mkdir(parents=True, exist_ok=True)
                    r_dst = raw_spans_dir / f"{span_id}.wav"
                    _slice_raw_span(raw_path, r_dst, b_final, e_final, sr)
                    raw_rel = f"raw_spans/{r_dst.name}"

            exported_spans.append(
                {
                    "span_id": span_id,
                    "source_stem": stem,
                    "source_group": smeta["group"],
                    "sample_rate": sr,
                    "begin_frame": b_final,
                    "end_frame": e_final,
                    "start_seconds": round(b_final / float(sr), 3),
                    "end_seconds": round(e_final / float(sr), 3),
                    "duration_seconds": round((e_final - b_final) / float(sr), 3),
                    "merged_clip_count": len(grp["clips"]),
                    "source_clips": grp["clips"],
                    "draft_lyrics": " ".join(grp["lyrics"]).strip(),
                    "raw_audio_source": str(raw_path) if raw_path else None,
                    "vocal_master_source": str(vocal_master),
                    "raw_span_wav": raw_rel,
                    "vocal_master_wav": vocal_rel,
                }
            )

    spans_path = out_dir / "spans.json"
    save_json(
        spans_path,
        {
            "stage": "singing_from_tts_localization",
            "merge_gap_seconds": args.merge_gap_sec,
            "lead_pad_ms": args.lead_pad_ms,
            "trail_pad_ms": args.trail_pad_ms,
            "min_duration_seconds": args.min_duration_sec,
            "spans": exported_spans,
            "skipped_short": skipped_short,
        },
    )
    summary = {
        "spans_exported": len(exported_spans),
        "skipped_short": len(skipped_short),
        "spans_json": str(spans_path),
        "raw_spans_dir": str(raw_spans_dir) if (not args.no_audio and raw_spans_dir.is_dir()) else None,
        "vocal_masters_dir": str(vocal_masters_dir) if (not args.no_audio and vocal_masters_dir.is_dir()) else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_stats(args: argparse.Namespace) -> None:
    import soundfile as sf

    directory = args.input.resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    vocabulary = json.loads(args.vocabulary.read_text("utf-8-sig")) if args.vocabulary else {
        k: (
            CORE_VOCABULARY[k]
            + EXTENDED_VOCABULARY[k]
            + CORE_VOCABULARY_ZH[k]
            + EXTENDED_VOCABULARY_ZH[k]
        )
        for k in ("emotion", "delivery", "vocalization")
    }
    vocalization_set = set(vocabulary.get("vocalization", []))
    occurrences, files, categories = Counter(), Counter(), Counter()
    paired = tagged = 0
    seconds = 0.0
    errors: List[str] = []
    warnings: List[str] = []
    for lab in sorted(directory.rglob("*.lab")):
        rel_lab = lab.relative_to(directory).as_posix()
        audio = lab.with_suffix(".wav")
        if not audio.is_file():
            errors.append(f"Orphan LAB: {rel_lab}")
            continue
        text = lab.read_text("utf-8-sig").strip()
        if not text:
            errors.append(f"Empty LAB: {rel_lab}")
        tags = re.findall(r"\[([^\[\]\r\n]+)\]", text)
        for m in re.finditer(r"\[([^\[\]\r\n]+)\]", text):
            inner = m.group(1).strip()
            if inner.lower() == "pause":
                warnings.append(f"Banned [pause] tag in {rel_lab}")
            elif inner not in vocalization_set:
                pos = m.start()
                if pos > 0 and text[pos - 1] not in CLAUSE_BOUNDARY_CHARS:
                    warnings.append(f"Mid-word style tag [{inner}] in {rel_lab}")
        paired += 1
        tagged += bool(tags)
        occurrences.update(tags)
        files.update(set(tags))
        categories[lab.parent.relative_to(directory).as_posix()] += 1
        seconds += sf.info(str(audio)).duration
    for audio in directory.rglob("*.wav"):
        if not audio.with_suffix(".lab").is_file():
            errors.append(f"Orphan WAV: {audio.relative_to(directory).as_posix()}")
    groups = {}
    known = set().union(*(set(vocabulary.get(g, [])) for g in ["emotion", "delivery", "vocalization"]))
    for group in ["emotion", "delivery", "vocalization", "custom"]:
        candidates = set(files) - known if group == "custom" else set(vocabulary.get(group, []))
        groups[group] = [
            {"tag": tag, "files": count, "occurrences": occurrences[tag]}
            for tag, count in files.most_common()
            if tag in candidates
        ]
    stats = {
        "paired_files": paired,
        "tagged_files": tagged,
        "untagged_files": paired - tagged,
        "duration_hours": seconds / 3600.0,
        "unique_tags": len(files),
        "groups": groups,
        "category_counts": dict(categories),
        "paired_files_check_passed": not errors,
        "errors": errors,
        "warning_count": len(warnings),
        "warnings": warnings[:50],
        "human_review_completed": False,
    }
    output = args.output.resolve() if args.output else directory / "tag_statistics.json"
    save_json(output, stats)
    lines = ["# 标签统计", "", "| 标签 | 文件数 | 出现次数 |", "|---|---:|---:|"]
    lines += [f"| {tag} | {count} | {occurrences[tag]} |" for tag, count in files.most_common()]
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


def _organize_digest(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _organize_category(tags: List[str], review_event: bool):
    emotions = sorted(set(tags) & set(EMOTION_ZH_NAMES))
    if review_event:
        return Path("待复核音效_review_event"), emotions
    if len(emotions) > 1:
        return Path("多情绪_mixed") / "+".join(f"{EMOTION_ZH_NAMES[t]}_{t}" for t in emotions), emotions
    if emotions:
        t = emotions[0]
        return Path(f"{EMOTION_ZH_NAMES[t]}_{t}"), emotions
    return Path("仅语气或发声_voice_style" if tags else "正常_normal"), emotions


def _organize_checked_files(value: Dict[str, Any]):
    source_root = Path(value["source_directory"]).resolve()
    target_root = Path(value["destination_directory"]).resolve()
    for item in value["items"]:
        for file in item["files"]:
            source, target = Path(file["source"]).resolve(), Path(file["destination"]).resolve()
            if not source.is_relative_to(source_root) or not target.is_relative_to(target_root):
                raise ValueError("Relocation path escaped the selected directories")
            yield file, source, target


def _organize_sync_summary(value: Dict[str, Any]) -> Optional[Path]:
    source_root = Path(value["source_directory"]).resolve()
    target_root = Path(value["destination_directory"]).resolve()
    src_summary = source_root.parent / "summary.jsonl"
    if not src_summary.is_file():
        return None
    category_by_stem = {item["stem"]: item["category"] for item in value["items"]}
    updated_lines: List[str] = []
    for raw_line in src_summary.read_text(encoding="utf-8-sig").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        stem = str(row.get("id") or "")
        cat = category_by_stem.get(stem)
        if cat:
            audio_name = Path(str(row.get("audio") or f"{stem}.wav")).name
            lab_name = Path(str(row.get("lab") or f"{stem}.lab")).name
            row["audio"] = f"{cat}/{audio_name}"
            row["lab"] = f"{cat}/{lab_name}"
            updated_lines.append(json.dumps(row, ensure_ascii=False))
    if not updated_lines:
        return None
    dst_summary = target_root / "summary.jsonl"
    tmp = dst_summary.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    tmp.replace(dst_summary)
    return dst_summary


def _organize_verify(manifest_path: Path) -> None:
    value = json.loads(manifest_path.read_text("utf-8"))
    mode = value.get("mode", "copy")
    target_root = Path(value["destination_directory"]).resolve()
    errors, mapping = [], {}
    for file, source, target in _organize_checked_files(value):
        if mode == "copy":
            if not source.is_file() or not target.is_file():
                errors.append(f"{source.name}: source or copied destination missing")
            elif source.stat().st_size != file["bytes"] or _organize_digest(source) != file["sha256"]:
                errors.append(f"{source.name}: source size/hash differs")
            elif target.stat().st_size != file["bytes"] or _organize_digest(target) != file["sha256"]:
                errors.append(f"{target.name}: destination size/hash differs")
            else:
                mapping[str(source)] = str(target)
        else:
            if source.exists() or not target.is_file():
                errors.append(f"{source.name}: source remains or destination missing")
            elif target.stat().st_size != file["bytes"] or _organize_digest(target) != file["sha256"]:
                errors.append(f"{target.name}: destination size/hash differs")
            else:
                mapping[str(source)] = str(target)
    for path in value["unlabeled_audio_left_in_source"]:
        if not Path(path).is_file():
            errors.append(f"Unlabeled source disappeared: {path}")
    dst_summary = target_root / "summary.jsonl"
    if dst_summary.is_file():
        for raw_line in dst_summary.read_text(encoding="utf-8-sig").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            for key in ("audio", "lab"):
                rel = row.get(key)
                if rel and not (target_root / rel).is_file():
                    errors.append(f"Manifest {key} missing: {rel}")
    if not errors:
        value["state"] = "copied_and_verified" if mode == "copy" else "moved_and_verified"
        save_json(manifest_path, value)
    report = {
        "passed": not errors,
        "mode": mode,
        "organized_pairs": len(value["items"]),
        "moved_pairs": len(value["items"]) if mode == "move" else 0,
        "copied_pairs": len(value["items"]) if mode == "copy" else 0,
        "category_counts": value["category_counts"],
        "errors": errors,
    }
    save_json(manifest_path.with_name(manifest_path.stem + "_qa.json"), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise ValueError(errors)


def cmd_organize(args: argparse.Namespace) -> None:
    manifest = args.manifest.resolve()
    if args.verify:
        _organize_verify(manifest)
        return
    if not manifest.exists():
        if not args.source or not args.destination:
            raise SystemExit("A new plan requires --source and --destination")
        source, destination = args.source.resolve(), args.destination.resolve()
        if not source.is_dir() or destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError("Choose separate source and destination directory trees")
        mode = "move" if getattr(args, "move", False) else "copy"
        eligible = sorted(source.glob("*.wav"))
        items = []
        for audio in eligible:
            lab = audio.with_suffix(".lab")
            if not lab.exists():
                continue
            text = lab.read_text("utf-8-sig").strip()
            if not text:
                raise ValueError(f"Empty LAB: {lab}")
            tags = re.findall(r"\[([^\[\]\r\n]+)\]", text)
            folder, emotions = _organize_category(tags, False)
            files = []
            for original in (audio, lab):
                target = destination / folder / original.name
                if target.exists():
                    raise FileExistsError(f"Target collision: {target}")
                files.append(
                    {
                        "source": str(original),
                        "destination": str(target),
                        "bytes": original.stat().st_size,
                        "sha256": _organize_digest(original),
                    }
                )
            items.append(
                {
                    "stem": lab.stem,
                    "category": folder.as_posix(),
                    "emotion_tags": emotions,
                    "all_tags": tags,
                    "review_event": False,
                    "files": files,
                }
            )
        if not items:
            raise ValueError("No paired LAB files to organize")
        unlabeled = [str(p) for p in eligible if not p.with_suffix(".lab").exists()]
        value = {
            "state": "planned",
            "mode": mode,
            "source_directory": str(source),
            "destination_directory": str(destination),
            "items": items,
            "unlabeled_audio_left_in_source": unlabeled,
            "category_counts": dict(Counter(i["category"] for i in items)),
            "audio_and_lab_content_changed": False,
        }
        save_json(manifest, value)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "pairs": len(items),
                    "unlabeled_left": len(unlabeled),
                    "category_counts": value["category_counts"],
                    "manifest": str(manifest),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif not args.apply:
        raise FileExistsError("Plan exists; use --apply or --verify")

    if args.apply:
        value = json.loads(manifest.read_text("utf-8"))
        mode = value.get("mode", "copy")
        entries = list(_organize_checked_files(value))
        for file, source, target in entries:
            if mode == "move" and source.exists() and target.exists():
                raise FileExistsError(target)
            if mode == "copy":
                if not source.is_file() or source.stat().st_size != file["bytes"] or _organize_digest(source) != file["sha256"]:
                    raise ValueError(f"Source differs from the plan: {source}")
                if target.exists():
                    if not target.is_file() or target.stat().st_size != file["bytes"] or _organize_digest(target) != file["sha256"]:
                        raise FileExistsError(target)
            else:
                existing = source if source.is_file() else target
                if not existing.is_file() or existing.stat().st_size != file["bytes"] or _organize_digest(existing) != file["sha256"]:
                    raise ValueError(f"Source or resumed target differs from the plan: {existing}")
        for file, source, target in entries:
            if mode == "copy":
                if not target.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(target.name + ".tmp")
                    shutil.copyfile(str(source), str(tmp))
                    tmp.replace(target)
            else:
                if source.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(source), str(target))
        _organize_sync_summary(value)
        _organize_verify(manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("prescan", help="Detect >=min-gap-sec internal silence valleys in WAV dir")
    p_pre.add_argument("wav_dir", type=Path)
    p_pre.add_argument("--output", type=Path, required=True)
    p_pre.add_argument("--min-gap-sec", type=float, default=0.50)
    p_pre.set_defaults(func=cmd_prescan)

    p_val = sub.add_parser("validate", help="Validate annotation JSON/JSONL/LAB records")
    p_val.add_argument("input", type=Path)
    p_val.add_argument("--tag-lang", choices=VALID_TAG_LANGS, default=None, help="Optional strict tag language check (en or zh)")
    p_val.set_defaults(func=cmd_validate)

    p_ext = sub.add_parser("extract-custom", help="Extract overflow custom_tag frequency table")
    p_ext.add_argument("input", type=Path)
    p_ext.add_argument("--output", type=Path, default=None)
    p_ext.set_defaults(func=cmd_extract_custom)

    p_app = sub.add_parser("apply-map", help="Apply custom_tag mapping and export .lab")
    p_app.add_argument("input", type=Path)
    p_app.add_argument("--output-dir", type=Path, required=True)
    p_app.add_argument("--map", type=Path, default=None, help="JSON mapping {custom_tag: new_tag_or_empty}")
    p_app.add_argument("--min-count", type=int, default=1)
    p_app.add_argument("--drop-below-min", action="store_true")
    p_app.add_argument("--include-review", action="store_true")
    p_app.add_argument("--source-wav-dir", type=Path, default=None, help="Source clips/ dir or preprocessed/ root")
    p_app.add_argument("--copy-wavs", action="store_true", help="Copy kept WAVs alongside .lab into wavs/ for a self-contained dataset")
    p_app.set_defaults(func=cmd_apply_map)

    p_loc = sub.add_parser("locate-singing", help="Localize status=singing spans onto original timeline and extract RAW + vocal master spans")
    p_loc.add_argument("input", type=Path, help="Annotation results.jsonl or summary.jsonl")
    p_loc.add_argument("--preprocessed", type=Path, required=True, help="preprocessed/ root or one source group folder")
    p_loc.add_argument("--output-dir", type=Path, required=True, help="Output dir (e.g. <PROJECT>/work/singing_from_tts)")
    p_loc.add_argument("--raw-dir", type=Path, default=None, help="Optional RAW/ root override (auto-resolved from preprocess_manifest.json)")
    p_loc.add_argument("--merge-gap-sec", type=float, default=3.0, help="Merge consecutive singing detections separated by <= this gap (s)")
    p_loc.add_argument("--lead-pad-ms", type=int, default=150, help="Leading singing margin (ms) clamped to safe corridor")
    p_loc.add_argument("--trail-pad-ms", type=int, default=300, help="Trailing singing margin (ms) clamped to safe corridor")
    p_loc.add_argument("--min-duration-sec", type=float, default=2.0, help="Skip merged singing spans shorter than this duration (s)")
    p_loc.add_argument("--no-audio", action="store_true", help="Write spans.json coordinates only without slicing WAVs")
    p_loc.set_defaults(func=cmd_locate_singing)

    p_st = sub.add_parser("stats", help="Summarize 1:1 paired WAV/LAB tag statistics under a dataset directory")
    p_st.add_argument("input", type=Path)
    p_st.add_argument("--output", type=Path, help="Statistics JSON; defaults to INPUT/tag_statistics.json")
    p_st.add_argument("--vocabulary", type=Path, default=None, help="Optional custom vocabulary JSON for grouping")
    p_st.set_defaults(func=cmd_stats)

    p_org = sub.add_parser("organize", help="Plan and verify reversible paired WAV/LAB organization into emotion directories (copy by default)")
    p_org.add_argument("--source", type=Path)
    p_org.add_argument("--destination", type=Path)
    p_org.add_argument("--manifest", type=Path, required=True)
    p_org.add_argument("--move", action="store_true", help="Move files instead of copying (default copies so source manifests stay intact)")
    org_mode = p_org.add_mutually_exclusive_group()
    org_mode.add_argument("--apply", action="store_true", help="Execute/resume the saved pair organization plan")
    org_mode.add_argument("--verify", action="store_true")
    p_org.set_defaults(func=cmd_organize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
