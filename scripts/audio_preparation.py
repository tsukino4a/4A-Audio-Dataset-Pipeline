"""Shared source-preserving names, universal diarization parsing, and residual silence cleanup."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Any


def brief(title: str, aliases: list[list[str]] | tuple = ()) -> str:
    """Build a short human-readable prefix from a source title."""
    for text, name in aliases:
        if text in title:
            return name
    value = re.sub(r"【[^】]*】|^\d+\s*-\s*|20\d{2}年\d+月\d+日.*", "", title)
    value = re.sub(r"[^\w\u4e00-\u9fff]", "", value)
    return value[:8] or "音源"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for retry in range(6):
        try:
            temp.replace(target)
            return
        except PermissionError:
            if retry == 5:
                raise
            time.sleep(0.05 * (2**retry))


def parse_diarization_file(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse speaker segments from standard NIST .rttm or generic diarization JSON/JSONL."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".rttm":
        segments: list[dict[str, Any]] = []
        file_id = None
        for raw_line in file_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith(";"):
                continue
            parts = line.split()
            if parts[0].upper() != "SPEAKER" or len(parts) < 8:
                continue
            file_id = file_id or parts[1]
            start = float(parts[3])
            dur = float(parts[4])
            spk = str(parts[7])
            end = start + dur
            if math.isfinite(start) and math.isfinite(end) and end > start:
                segments.append({"start": start, "end": end, "speaker": spk})
        segments.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
        meta = {
            "format": "rttm",
            "audio": file_id or file_path.stem,
            "model_id": "external_rttm",
        }
        return segments, meta

    text = file_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return [], {"format": "empty", "audio": file_path.stem}

    if suffix == ".jsonl":
        raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
        meta = {"format": "jsonl", "audio": file_path.stem}
    else:
        payload = json.loads(text)
        if isinstance(payload, list):
            raw_items = payload
            meta = {"format": "json_list", "audio": file_path.stem}
        elif isinstance(payload, dict):
            raw_items = payload.get("segments")
            if raw_items is None:
                raw_items = payload.get("speaker_segments")
            if raw_items is None:
                raw_items = payload.get("turns") or []
            meta = payload
        else:
            raise ValueError(f"Unsupported diarization payload in {file_path}")

    segments = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        start_val = item.get("start", item.get("begin"))
        end_val = item.get("end", item.get("stop"))
        if end_val is None and start_val is not None and item.get("duration") is not None:
            end_val = float(start_val) + float(item["duration"])
        if start_val is None or end_val is None:
            continue
        start = float(start_val)
        end = float(end_val)
        spk = str(item.get("speaker", item.get("label", item.get("spk", "speaker_0"))))
        if math.isfinite(start) and math.isfinite(end) and end > start:
            segments.append({"start": start, "end": end, "speaker": spk})
    segments.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
    return segments, meta


def safe_stem(value, max_length=64):
    name = unicodedata.normalize("NFKC", str(value))
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"\s+", "_", name).strip(" ._")
    name = re.sub(r"_+", "_", name)[:max_length].rstrip(" ._")
    if not name:
        raise ValueError("Empty source name")
    if re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", name):
        name = "source_" + name
    return name


def source_names(sources, map_path=None):
    data = json.loads(map_path.read_text("utf-8-sig")) if map_path else {}
    entries = data.get("sources", data)
    result = {}
    seen = {}
    for source in sources:
        entry = entries.get(source.stem, entries.get(source.name))
        if not entry:
            for parent in list(source.resolve().parents)[:2]:
                catalog_path = parent / "source.json"
                if not catalog_path.is_file():
                    continue
                catalog = json.loads(catalog_path.read_text("utf-8-sig"))
                for group in catalog.get("groups", []):
                    for row in group["files"]:
                        if (parent / row["path"]).resolve() == source.resolve():
                            entry = {
                                "output_stem": source.stem,
                                "output_group": group["name"],
                                "clip_prefix": source.stem,
                                "original_source": str(source.resolve()),
                                "original_filename": row["original_name"],
                                "source_group_id": group["id"],
                                "source_part": row["part"],
                            }
                break
        if isinstance(entry, str):
            entry = {"output_stem": entry}
        if entry:
            if source.stem.isdigit() and not entry.get("original_source"):
                raise ValueError(f"{source.name}: numeric name mapping must include original_source")
            name = safe_stem(entry["output_stem"])
            identity = {**entry, "output_stem": name}
        else:
            if source.stem.isdigit():
                raise ValueError(f"{source.name}: numeric-only source needs --name-map to preserve its original identity")

            compact = (
                source.stem
                if re.fullmatch(r".+_[0-9a-f]{6}(?:_p\d+)?(?:_s\d+)?", source.stem)
                else brief(source.stem) + "_" + hashlib.sha256(source.stem.encode("utf-8")).hexdigest()[:6]
            )
            name = safe_stem(compact)
            identity = {"output_stem": name, "original_source": str(source.resolve())}
        if name.casefold() in seen:
            raise ValueError(f"Simplified source names collide: {source} and {seen[name.casefold()]}")
        seen[name.casefold()] = source
        result[source.stem] = identity
    return result


def trim_long_silence(audio, sr, bounds, threshold=-40, min_gap_ms=600, edge_ms=250, edges_only=False):
    """Remove energy-defined long gaps from each source interval; never concatenate."""
    import librosa
    import numpy as np

    hop = round(sr * 0.01)
    output = []
    for begin, end in bounds:
        region = audio[begin:end]
        rms = librosa.feature.rms(y=region, frame_length=4 * hop, hop_length=hop)[0]
        silent = rms < 10 ** (threshold / 20)
        edges = np.diff(np.r_[False, silent, False].astype(np.int8))
        cursor = begin
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            is_edge = a == 0 or b == len(silent)
            if edges_only and not is_edge:
                continue
            if (b - a) * 10 < (edge_ms if is_edge else min_gap_ms):
                continue
            left = max(begin, min(end, begin + int(a) * hop))
            right = max(begin, min(end, begin + int(b) * hop))
            if left > cursor:
                output.append((cursor, left))
            cursor = max(cursor, right)
        if cursor < end:
            output.append((cursor, end))
    return output
