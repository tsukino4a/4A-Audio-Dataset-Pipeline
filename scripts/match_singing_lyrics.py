#!/usr/bin/env python3
"""SVS ASR pre-screening for singing datasets (pure Python stdlib).

Subcommands:
  prescreen-asr    Filter empty, boilerplate-hallucinated, vocable, or low-density ASR
                   clips before multimodal acoustic QA.

Exit codes:
  0  Completed cleanly with no flagged/review/drop items.
  2  Completed and wrote outputs, with one or more sample-level review/drop items.
  1  Fatal input or configuration error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

_INLINE_TAG = re.compile(r"\[[^\[\]\r\n]*\]")
_HALLUCINATION_RE = re.compile(
    r"(?:请不吝点赞|点赞订阅|订阅转发|打赏支持|感谢观看|感谢收看|字幕由|字幕制作|字幕提供|"
    r"amara\.org|优优独播剧场|明镜与点点|thank\s+you\s+for\s+watching|subtitles\s+by|"
    r"subscribe\s+to\s+the\s+channel)",
    re.IGNORECASE,
)
_VOCABLES = {
    "啊", "啦", "喔", "哦", "嗯", "呜", "哼", "哈", "呀", "呐", "唉", "诶", "欸", "噢", "呦", "哟", "咦", "呵",
    "la", "na", "da", "ah", "oh", "oo", "ooh", "mm", "mmm", "hm", "hmm", "uh", "woo", "woah", "yeah", "ha",
}
_TOKEN_SCAN = re.compile(
    r"([\u4e00-\u9fff\u3400-\u4dbf]+)|"
    r"([\u3040-\u30ff\uff66-\uff9f])|"
    r"([A-Za-z0-9]+(?:'[A-Za-z0-9]+)?)"
)


@dataclass(frozen=True)
class Unit:
    surface: str
    kind: str  # "cjk" | "kana" | "latin"
    start: int
    end: int


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _normalize_kana(ch: str) -> str:
    norm = unicodedata.normalize("NFKC", ch)
    out = []
    for c in norm:
        code = ord(c)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(c)
    return "".join(out)


def tokenize_units(text: str) -> list[Unit]:
    """Tokenize mixed CJK/Kana/Latin text into lexical units."""
    units: list[Unit] = []
    for match in _TOKEN_SCAN.finditer(text):
        cjk_span, kana_ch, latin_word = match.groups()
        if cjk_span:
            base = match.start(1)
            for offset, ch in enumerate(cjk_span):
                units.append(Unit(unicodedata.normalize("NFKC", ch), "cjk", base + offset, base + offset + 1))
        elif kana_ch:
            units.append(Unit(_normalize_kana(kana_ch), "kana", match.start(2), match.end(2)))
        elif latin_word:
            units.append(Unit(latin_word.lower(), "latin", match.start(3), match.end(3)))
    return units


def _load_durations(clips_index_path: Path | None) -> tuple[dict[str, float], list[str]]:
    durations: dict[str, float] = {}
    order: list[str] = []
    if not clips_index_path or not clips_index_path.is_file():
        return durations, order
    data = json.loads(clips_index_path.read_text(encoding="utf-8-sig"))
    for source in data.get("sources", []):
        for clip in source.get("clips", []):
            cid = str(clip["id"])
            durations[cid] = float(clip.get("duration_seconds", 0.0))
            order.append(cid)
    return durations, order


def _load_asr_inputs(path: Path) -> dict[str, str]:
    if path.is_dir():
        items: dict[str, str] = {}
        for ext in (".lab", ".txt"):
            for file in sorted(path.glob(f"*{ext}")):
                items.setdefault(file.stem, file.read_text(encoding="utf-8-sig").strip())
        if not items:
            raise SystemExit(f"No .lab or .txt files found in ASR directory: {path}")
        return items

    if not path.is_file():
        raise SystemExit(f"ASR input path not found: {path}")

    raw_text = path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        raise SystemExit(f"ASR input file is empty: {path}")

    if path.suffix.lower() == ".jsonl":
        items = {}
        for line_no, line in enumerate(raw_text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = str(row.get("id") or row.get("clip_id") or "")
            if not cid:
                raise SystemExit(f"Missing id on JSONL line {line_no}")
            items[cid] = str(row.get("text") if "text" in row else row.get("asr", "")).strip()
        return items

    payload = json.loads(raw_text)
    if isinstance(payload, dict) and payload.get("stage") == "singing_asr_prescreen":
        return {str(row["id"]): str(row.get("text", "")).strip() for row in payload.get("clips", [])}

    if isinstance(payload, dict) and isinstance(payload.get("clips"), dict):
        items = {}
        for cid, entry in payload["clips"].items():
            text = entry.get("text", "") if isinstance(entry, dict) else str(entry)
            items[str(cid)] = str(text).strip()
        return items

    if isinstance(payload, dict):
        return {str(k): str(v.get("text", "") if isinstance(v, dict) else v).strip() for k, v in payload.items()}

    if isinstance(payload, list):
        items = {}
        for row in payload:
            cid = str(row["id"])
            items[cid] = str(row.get("text") if "text" in row else row.get("asr", "")).strip()
        return items

    raise SystemExit(f"Unsupported ASR JSON format: {path}")


def cmd_prescreen(args: argparse.Namespace) -> None:
    asr_map = _load_asr_inputs(args.asr)
    durations, order = _load_durations(args.clips_index)
    ordered_ids = [cid for cid in order if cid in asr_map] + [cid for cid in sorted(asr_map) if cid not in set(order)]

    report = prescreen(asr_map, durations, ordered_ids, args.min_chars_per_sec, args.long_clip_seconds)
    counts = report["counts"]
    save_json(args.output, report)
    print(
        f"PRESCREEN total={counts['total']} pass={counts['pass_lyric']} "
        f"review_hum={counts['review_hum']} drop={counts['drop_non_lyric']} -> {args.output}",
        flush=True,
    )
    flagged = counts["review_hum"] + counts["drop_non_lyric"]
    sys.exit(0 if (args.zero_exit or flagged == 0) else 2)


def prescreen(asr_map, durations, ordered_ids, min_chars_per_sec=0.35, long_clip_seconds=5.0):
    """Classify ASR results without changing the original transcript."""
    rows = []
    counts = {"total": 0, "pass_lyric": 0, "review_hum": 0, "drop_non_lyric": 0}
    for cid in ordered_ids:
        raw = asr_map[cid]
        cleaned = _INLINE_TAG.sub(" ", raw).strip()
        units = tokenize_units(cleaned)
        n_units = len(units)
        dur = durations.get(cid)
        rate = round(n_units / dur, 3) if dur and dur > 0 else None

        if n_units == 0:
            decision, reason = "drop_non_lyric", "empty_or_punct_only"
        elif _HALLUCINATION_RE.search(cleaned):
            decision, reason = "drop_non_lyric", "asr_hallucination_boilerplate"
        else:
            surfaces = [u.surface for u in units]
            unique_ratio = len(set(surfaces)) / n_units
            all_vocables = all(s in _VOCABLES for s in surfaces)
            if (n_units >= 3 and all_vocables) or (n_units >= 6 and unique_ratio <= 0.25):
                decision, reason = "review_hum", "vocable_or_repetition"
            elif dur is not None and (
                (dur >= long_clip_seconds and n_units <= 1)
                or (dur >= 3.0 and (n_units / dur) < min_chars_per_sec)
            ):
                decision, reason = "review_hum", "low_lexical_density"
            else:
                decision, reason = "pass_lyric", "ok"

        counts["total"] += 1
        counts[decision] += 1
        rows.append(
            {
                "id": cid,
                "duration_seconds": dur,
                "unit_count": n_units,
                "units_per_second": rate,
                "decision": decision,
                "reason": reason,
                "text": raw,
            }
        )

    report = {
        "stage": "singing_asr_prescreen",
        "thresholds": {
            "min_chars_per_sec": min_chars_per_sec,
            "long_clip_seconds": long_clip_seconds,
        },
        "counts": counts,
        "clips": rows,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("prescreen-asr", help="Pre-screen ASR results to drop empty/hallucinated and flag humming clips")
    p_pre.add_argument("--asr", type=Path, required=True, help="ASR JSON/JSONL file or directory of .lab/.txt files")
    p_pre.add_argument("--output", type=Path, required=True, help="Output asr_prescreen.json path")
    p_pre.add_argument("--clips-index", type=Path, help="Optional singing clips_index.json for clip durations")
    p_pre.add_argument("--min-chars-per-sec", type=float, default=0.35, help="Min lexical units per second for >=3s clips")
    p_pre.add_argument("--long-clip-seconds", type=float, default=5.0, help="Duration threshold where <=1 unit flags review_hum")
    p_pre.add_argument("--zero-exit", action="store_true", help="Exit 0 even when review/drop items exist")
    p_pre.set_defaults(func=cmd_prescreen)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
