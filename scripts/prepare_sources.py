#!/usr/bin/env python3
"""Prepare RAW sources, extract lossless full tracks, and standardize dry vocals into 44.1 kHz mono FLOAT masters.

Subcommands:
  compact        Preview or atomically compact RAW source folder/file names with source.json and SHA256 checks.
  extract        Losslessly extract full audio tracks via FFmpeg (stream copy or FLOAT WAV) without editing timeline.
  import-vocals  Validate and standardize pre-separated dry vocals (--vocals-dir) or clean raw audio (--clean-raw)
                 into 44.1 kHz mono 32-bit FLOAT WAV vocal masters matching the full RAW timeline.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_preparation import brief, save_json, sha256_file, source_names  # noqa: E402

ROOT = Path.cwd()
RATE = 44100
AUDIO_EXTS = {".m4a", ".wav", ".flac", ".mp3", ".ogg", ".aac", ".opus"}
MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".m4a", ".wav", ".flac", ".mp3", ".ogg", ".aac", ".opus"}


# ---------------------------------------------------------------------------
# Subcommand 1: compact (RAW source naming + source.json)
# ---------------------------------------------------------------------------


def _compact_inventory(root: Path, folders: list[str] | None = None, aliases: list[list[str]] = ()):
    if folders:
        folder_set = set(folders)
        for folder in folder_set:
            if Path(folder).name != folder or not (root / folder).is_dir():
                raise ValueError("Invalid source folder: " + folder)
    else:
        folder_set = None

    catalogs = [
        p
        for p in [root / "source.json", *(d / "source.json" for d in root.iterdir() if d.is_dir())]
        if p.is_file()
    ]
    if folder_set:
        catalogs = [p for p in catalogs if p.parent.name in folder_set and p.parent != root]
        if catalogs and {p.parent.name for p in catalogs} != folder_set:
            raise ValueError("Process registered and new source folders separately")

    if catalogs:
        groups = []
        for path in catalogs:
            prior = json.loads(path.read_text("utf-8"))
            if prior.get("state") != "complete":
                raise ValueError("Catalog describes an incomplete rename: " + str(path))
            for group in prior["groups"]:
                row = json.loads(json.dumps(group))
                row["folder"] = str(path.parent.relative_to(root)) if path.parent != root else ""
                for file in row["files"]:
                    target = path.parent / file["path"]
                    if not target.is_file():
                        raise FileNotFoundError(target)
                    file["path"] = str(target.relative_to(root))
                groups.append(row)
        return {"version": 2, "state": "complete", "groups": groups}, []

    if (root / "sources.json").exists():
        raise ValueError("Legacy/incomplete root catalog exists; inspect before renaming")

    media = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".mp4", ".m4a", ".mp3", ".flac", ".wav", ".mkv", ".mov", ".webm", ".ogg", ".opus"}
        and not any(x in {"noSecond", "hasSecond"} for x in p.relative_to(root).parts)
    ]
    if folder_set:
        media = [p for p in media if p.relative_to(root).parts[0] in folder_set]

    grouped: dict[str, list[Path]] = {}
    for p in media:
        key = (
            p.parent.name
            if p.parent != root
            else re.split(r"(?:^|[_\s-])p\d+(?:$|[_\s.-])", re.sub(r"^\d+\s*-\s*", "", p.stem), maxsplit=1)[0].strip(" _-")
        )
        grouped.setdefault(key, []).append(p)

    groups, moves, dirs, targets = [], [], [], set()
    for title, files in sorted(grouped.items()):
        existing = re.fullmatch(r"(.+)_([0-9a-f]{6})", title)
        if existing:
            short, identifier = existing.group(1), existing.group(2)
        else:
            identifier = hashlib.sha256(title.encode("utf-8")).hexdigest()[:6]
            short = brief(title, aliases)
        stem = f"{short}_{identifier}"
        if stem.casefold() in targets:
            raise ValueError("Hash/name collision; increase hash length")
        targets.add(stem.casefold())
        original_folder = files[0].parent if files[0].parent != root else None
        if original_folder and original_folder.parent != root:
            raise ValueError("Original sources must be at RAW root or one group level")
        folder = stem
        if folder and (root / folder).exists():
            raise FileExistsError(root / folder)
        if original_folder:
            dirs.append({"old": str(original_folder.relative_to(root)), "new": folder})
        row = {
            "id": identifier,
            "short_name": short,
            "name": stem,
            "original_title": title,
            "folder": folder,
            "original_folder": str(original_folder.relative_to(root)) if original_folder else None,
            "files": [],
        }
        for p in sorted(files):
            part = re.search(r"(?:^|[_\s-])p(\d+)(?=$|[_\s.-])", p.stem, re.I)
            suffix = f"_p{int(part.group(1)):02d}" if part else ""
            filename = stem + suffix + p.suffix.lower()
            new = (Path(folder) / filename) if folder else Path(filename)
            if (root / new).exists():
                raise FileExistsError(root / new)
            old = str(p.relative_to(root))
            dest = str(new)
            row["files"].append(
                {
                    "part": int(part.group(1)) if part else None,
                    "path": dest,
                    "original_name": p.name,
                    "original_path": old,
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
            interim = str(p.parent.relative_to(root) / filename) if original_folder else dest
            moves.append({"old": old, "new": interim, "final": dest})
        groups.append(row)

    catalog = {
        "version": 1,
        "state": "planned",
        "hash_basis": "SHA256 of original group title, first six hexadecimal characters; shared by all P files",
        "groups": groups,
        "folder_renames": dirs,
    }
    return catalog, moves


def _write_folder_catalogs(root: Path, catalog: dict) -> list[Path]:
    by_folder: dict[Path, list[dict]] = {}
    for group in catalog["groups"]:
        folder = root / group["folder"] if group["folder"] else root
        row = json.loads(json.dumps(group))
        row["folder"] = ""
        for file in row["files"]:
            if (root / file["path"]).parent != folder:
                raise ValueError("File outside local source catalog")
            file["path"] = Path(file["path"]).name
        by_folder.setdefault(folder, []).append(row)
    for folder, groups in by_folder.items():
        value = {
            "version": 2,
            "state": "complete",
            "hash_basis": catalog.get("hash_basis", "original source title SHA256 prefix"),
            "groups": groups,
            "prepared_inputs": {},
        }
        save_json(folder / "source.json", value)
    return list(by_folder)


def _compact_apply(root: Path, catalog: dict, moves: list[dict]) -> None:
    if not moves:
        return
    for row in moves:
        for key in ("old", "new", "final"):
            if root not in (root / row[key]).resolve().parents:
                raise ValueError("Path outside RAW")
    for row in catalog["folder_renames"]:
        if root not in (root / row["new"]).resolve().parents:
            raise ValueError("Folder outside RAW")
    save_json(root / "sources.json", catalog)
    completed: list[tuple[Path, Path]] = []
    created: list[Path] = []
    try:
        for row in moves:
            a, b = root / row["old"], root / row["new"]
            if not b.parent.exists():
                b.parent.mkdir()
                created.append(b.parent)
            a.rename(b)
            completed.append((a, b))
        for row in catalog["folder_renames"]:
            a, b = root / row["old"], root / row["new"]
            a.rename(b)
            completed.append((a, b))
        for group in catalog["groups"]:
            for row in group["files"]:
                if sha256_file(root / row["path"]) != row["sha256"]:
                    raise ValueError("Source content changed during rename")
        catalog["state"] = "complete"
        _write_folder_catalogs(root, catalog)
        (root / "sources.json").unlink()
    except Exception:
        for a, b in reversed(completed):
            b.rename(a)
        for p in reversed(created):
            p.rmdir()
        catalog["state"] = "rolled_back"
        save_json(root / "sources.json", catalog)
        raise


def cmd_compact(args: argparse.Namespace) -> None:
    root = args.input.resolve()
    aliases: list[list[str]] = []
    if args.aliases:
        parsed = json.loads(args.aliases.read_text("utf-8-sig"))
        if not isinstance(parsed, list) or not all(
            isinstance(row, list)
            and len(row) == 2
            and all(isinstance(x, str) and x for x in row)
            and re.fullmatch(r"[\w\u4e00-\u9fff]{1,12}", row[1])
            for row in parsed
        ):
            raise ValueError("Invalid title aliases")
        aliases = parsed
    if not root.is_dir():
        raise NotADirectoryError(root)
    catalog, moves = _compact_inventory(root, args.folders, aliases)
    for g in catalog["groups"]:
        print(g["name"], len(g["files"]), "parts", flush=True)
    if args.apply:
        _compact_apply(root, catalog, moves)
    print(
        "COMPLETE" if catalog["state"] == "complete" else "PREVIEW",
        len(catalog["groups"]),
        "groups",
        sum(len(g["files"]) for g in catalog["groups"]),
        "source files",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommands 2 & 3: extract & import-vocals
# ---------------------------------------------------------------------------


def probe(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,sample_rate,channels,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )
    data = json.loads(result.stdout)
    streams = [s for s in data["streams"] if s["codec_type"] == "audio"]
    if len(streams) != 1:
        raise ValueError(f"Expected exactly one audio stream: {path}")
    stream = streams[0]
    return {
        "duration_seconds": float(stream.get("duration", data["format"]["duration"])),
        "sample_rate": int(stream["sample_rate"]),
        "channels": stream["channels"],
        "codec": stream["codec_name"],
        "bytes": path.stat().st_size,
    }


def _decode_mono_f32(path: Path, sample_rate: int = RATE):
    import numpy as np

    decoded = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=1800,
    )
    return np.frombuffer(decoded.stdout, dtype="<f4").copy()


def _find_imported_vocal(import_dir: Path, stem: str) -> Path:
    exact_candidates = []
    for suffix in (".wav", ".flac", ".m4a", ".mp3", ".ogg", ".opus"):
        for pattern in (f"{stem}_vocal{suffix}", f"{stem}_vocals{suffix}", f"{stem}{suffix}"):
            cand = import_dir / pattern
            if cand.is_file():
                exact_candidates.append(cand)
    if exact_candidates:
        return exact_candidates[0]
    fuzzy = sorted(
        p
        for p in import_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in AUDIO_EXTS
        and p.stem.startswith(stem)
        and ("vocal" in p.stem.lower() or p.stem == stem)
    )
    if len(fuzzy) == 1:
        return fuzzy[0]
    if len(fuzzy) > 1:
        raise ValueError(f"Multiple imported vocal candidates matched {stem}: {[p.name for p in fuzzy]}")
    raise FileNotFoundError(f"No pre-separated vocal file found for {stem} under {import_dir}")


def _write_validated_master(vocal, target: Path, expected_samples: int, input_rms: float) -> tuple[float, float]:
    import numpy as np
    import soundfile as sf

    arr = np.asarray(vocal, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, 0] if arr.shape[1] == 1 else np.mean(arr, axis=1, dtype=np.float32)
    diff = abs(len(arr) - expected_samples)
    if diff > round(0.1 * RATE):
        raise ValueError(f"Separated vocal duration differs by {diff / RATE:.3f}s (>0.1s) from full extracted audio")
    if diff > 0:
        if diff > round(0.05 * RATE):
            raise ValueError(f"Separated vocal frame count differs by {diff} frames (>50ms)")
        if len(arr) < expected_samples:
            arr = np.pad(arr, (0, expected_samples - len(arr)), mode="constant")
        else:
            arr = arr[:expected_samples]

    if not np.isfinite(arr).all():
        raise ValueError("Output contains non-finite values.")
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64)))) if len(arr) else 0.0
    if input_rms > 1e-5 and rms < 1e-7:
        raise ValueError("Unexpected silent vocal output.")

    temp = target.with_name(target.stem + ".partial.wav")
    sf.write(str(temp), arr, RATE, format="WAV", subtype="FLOAT")
    info = sf.info(str(temp))
    if info.frames != expected_samples or info.channels != 1 or info.subtype != "FLOAT":
        raise ValueError("Written WAV validation failed.")
    temp.replace(target)
    return peak, rms


def _discover_sources(input_dir: Path, files: list[str] | None, name_map: Path | None, manifest: dict):
    sources = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTS
    )
    catalog_paths = [
        p
        for p in [input_dir / "source.json", *(d / "source.json" for d in input_dir.iterdir() if d.is_dir())]
        if p.is_file()
    ]
    if catalog_paths:
        sources = []
        for catalog_path in catalog_paths:
            source_catalog = json.loads(catalog_path.read_text("utf-8-sig"))
            for group in source_catalog["groups"]:
                for file in group["files"]:
                    source = (catalog_path.parent / file["path"]).resolve()
                    if source.parent != catalog_path.parent.resolve():
                        raise ValueError("source.json can only list original files in its own folder")
                    sources.append(source)
        sources = sorted(sources)
    if len({p.stem for p in sources}) != len(sources):
        raise ValueError("Duplicate source stems; use distinct names before preprocessing.")
    if files:
        sources = [p for p in sources if p.stem in files]
        if set(files) != {p.stem for p in sources}:
            raise ValueError("Some requested source stems were not found.")
    identities = source_names(sources, name_map)
    for source in sources:
        prior = manifest["files"].get(source.stem)
        if prior and prior.get("source_identity") != identities[source.stem]:
            raise ValueError("Existing preprocessing uses different source names; select a new --output directory")
    return sources, identities


def _run_extract(sources: list[Path], identities: dict, manifest: dict, manifest_path: Path) -> list[dict]:
    errors: list[dict] = []

    def extract_one(source: Path):
        original = probe(source)
        fingerprint = {"bytes": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}
        existing = manifest["files"].get(source.stem, {})
        is_audio = source.suffix.lower() in AUDIO_EXTS
        suffix = {
            "aac": ".m4a",
            "alac": ".m4a",
            "mp3": ".mp3",
            "flac": ".flac",
            "opus": ".ogg",
            "vorbis": ".ogg",
        }.get(original["codec"], ".wav")
        target = source.resolve() if is_audio else source.with_suffix(suffix).resolve()
        if (
            existing.get("source_fingerprint") == fingerprint
            and existing.get("source_identity") == identities[source.stem]
            and existing.get("extraction") == "done"
            and target.exists()
        ):
            if existing.get("audio_sha256") != sha256_file(target):
                raise ValueError(f"Extracted audio changed: {target}")
            return source.stem, existing
        if not is_audio:
            if target.exists():
                raise FileExistsError(f"Untracked or changed-source extraction exists: {target}")
            temp = target.with_name(target.stem + ".partial" + suffix)
            codec = "pcm_f32le" if suffix == ".wav" else "copy"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-n",
                    "-i",
                    str(source),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-c:a",
                    codec,
                    str(temp),
                ],
                capture_output=True,
                check=True,
                timeout=1800,
            )
            extracted = probe(temp)
            if abs(original["duration_seconds"] - extracted["duration_seconds"]) > 0.1:
                raise ValueError(f"Extracted duration differs: {source}")
            temp.replace(target)
        extracted = probe(target)
        return source.stem, {
            **existing,
            "source": str(source.resolve()),
            "source_fingerprint": fingerprint,
            "source_identity": identities[source.stem],
            "audio": str(target),
            "audio_info": extracted,
            "audio_sha256": sha256_file(target),
            "audio_kind": "original" if is_audio else "extracted_full_track",
            "extraction": "done",
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(extract_one, source): source for source in sources}
        for index, future in enumerate(concurrent.futures.as_completed(jobs), 1):
            source = jobs[future]
            try:
                stem, row = future.result()
                manifest["files"][stem] = row
                save_json(manifest_path, manifest)
                catalog_path = source.parent / "source.json"
                if catalog_path.exists():
                    catalog = json.loads(catalog_path.read_text("utf-8-sig"))
                    for group in catalog["groups"]:
                        for entry in group["files"]:
                            if entry["path"] == source.name:
                                entry["audio"] = {
                                    "path": Path(row["audio"]).name,
                                    "sha256": row["audio_sha256"],
                                    "kind": row["audio_kind"],
                                    **row["audio_info"],
                                }
                    save_json(catalog_path, catalog)
                print(f"EXTRACT {index}/{len(sources)} {stem}", flush=True)
            except Exception as exc:
                errors.append({"source": str(source), "stage": "extract", "error": str(exc)})
                print(f"EXTRACT ERROR {source.name}: {exc}", flush=True)
    return errors


def cmd_extract(args: argparse.Namespace) -> None:
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "preprocess_manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {"files": {}}
    sources, identities = _discover_sources(args.input.resolve(), args.files, args.name_map, manifest)
    errors = _run_extract(sources, identities, manifest, manifest_path)
    manifest["last_errors"] = errors
    save_json(manifest_path, manifest)
    print(f"FINISHED requested={len(sources)} errors={len(errors)}", flush=True)
    if errors:
        raise SystemExit(1)


def cmd_import_vocals(args: argparse.Namespace) -> None:
    import numpy as np

    if not args.clean_raw and (not args.vocals_dir or not args.vocals_dir.is_dir()):
        raise SystemExit("Specify an existing --vocals-dir or pass --clean-raw")

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "preprocess_manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {"files": {}}
    sources, identities = _discover_sources(args.input.resolve(), args.files, args.name_map, manifest)

    # Auto-extract any unextracted sources first so import-vocals works cleanly in 1 or 2 steps.
    missing_extract = [s for s in sources if manifest["files"].get(s.stem, {}).get("extraction") != "done"]
    errors: list[dict] = []
    if missing_extract:
        errors.extend(_run_extract(missing_extract, identities, manifest, manifest_path))

    settings = {
        "backend": "clean-raw" if args.clean_raw else "import-vocals",
        "vocals_dir": None if args.clean_raw else str(args.vocals_dir.resolve()),
        "sample_rate": RATE,
        "output": "mono WAV FLOAT",
    }
    manifest["settings"] = settings
    save_json(manifest_path, manifest)

    rows = [(source, manifest["files"].get(source.stem, {})) for source in sources]
    rows.sort(key=lambda item: item[1].get("audio_info", {}).get("duration_seconds", float("inf")))

    for index, (source, row) in enumerate(rows, 1):
        target = (
            out_dir
            / identities[source.stem].get("output_group", identities[source.stem]["output_stem"])
            / (identities[source.stem]["output_stem"] + "_vocal.wav")
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if row.get("extraction") != "done":
            errors.append({"source": str(source), "stage": "import-vocals", "error": "Audio extraction missing"})
            continue
        current_fingerprint = {"bytes": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}
        if row.get("source_fingerprint") != current_fingerprint or sha256_file(Path(row["audio"])) != row.get("audio_sha256"):
            raise ValueError(f"Source/audio changed before import-vocals: {source}")
        if row.get("separation") == "done" and row.get("separation_settings") == settings and target.exists():
            print(f"SKIP {index}/{len(rows)} {source.stem}", flush=True)
            continue
        if target.exists():
            raise FileExistsError(f"Untracked or different-settings output exists: {target}")

        started = time.monotonic()
        try:
            mix = _decode_mono_f32(Path(row["audio"]), RATE)
            input_samples = mix.size
            input_rms = float(np.sqrt(np.mean(np.square(mix, dtype=np.float64)))) if input_samples else 0.0
            if args.clean_raw:
                vocal = mix
                source_vocal_path = str(Path(row["audio"]).resolve())
            else:
                imported = _find_imported_vocal(args.vocals_dir.resolve(), source.stem)
                vocal = _decode_mono_f32(imported, RATE)
                source_vocal_path = str(imported.resolve())

            peak, rms = _write_validated_master(vocal, target, input_samples, input_rms)
            row.update(
                {
                    "separation": "done",
                    "separation_settings": settings,
                    "vocals": str(target),
                    "vocal_source": source_vocal_path,
                    "vocal_info": {
                        "frames": input_samples,
                        "sample_rate": RATE,
                        "channels": 1,
                        "subtype": "FLOAT",
                        "duration_seconds": input_samples / RATE,
                        "peak": peak,
                        "rms": rms,
                        "input_rms": input_rms,
                        "elapsed_seconds": time.monotonic() - started,
                        "bytes": target.stat().st_size,
                        "sha256": sha256_file(target),
                    },
                    "reviewed": False,
                }
            )
            manifest["files"][source.stem] = row
            save_json(manifest_path, manifest)
            print(
                f"IMPORT {index}/{len(rows)} {source.stem} elapsed={time.monotonic()-started:.1f}s "
                f"peak={peak:.5f} rms={rms:.5f}",
                flush=True,
            )
        except Exception as exc:
            errors.append({"source": str(source), "stage": "import-vocals", "error": str(exc)})
            print(f"IMPORT ERROR {source.name}: {exc}", flush=True)

    manifest["last_errors"] = errors
    save_json(manifest_path, manifest)
    print(f"FINISHED requested={len(sources)} errors={len(errors)}", flush=True)
    if errors:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compact", help="Preview or apply reversible compact RAW source naming + source.json")
    p_cmp.add_argument("input", type=Path, help="RAW directory")
    p_cmp.add_argument("--apply", action="store_true", help="Apply renames (default: preview only)")
    p_cmp.add_argument("--aliases", type=Path, help="Optional JSON list of [title substring, short name] pairs")
    p_cmp.add_argument("--folders", nargs="+", help="Only process these source folder names within RAW")
    p_cmp.set_defaults(func=cmd_compact)

    p_ext = sub.add_parser("extract", help="Losslessly extract full audio tracks into RAW and update manifest")
    p_ext.add_argument("--input", type=Path, default=ROOT / "RAW", help="RAW directory")
    p_ext.add_argument("--output", type=Path, default=ROOT / "preprocessed", help="preprocessed output directory")
    p_ext.add_argument("--files", nargs="*", help="Filter specific source stems")
    p_ext.add_argument("--name-map", type=Path, help="Identity map for numeric input names")
    p_ext.set_defaults(func=cmd_extract)

    p_imp = sub.add_parser(
        "import-vocals",
        help="Validate and standardize external dry vocals (or clean raw audio) into 44.1 kHz mono FLOAT masters",
    )
    p_imp.add_argument("--input", type=Path, default=ROOT / "RAW", help="RAW directory")
    p_imp.add_argument("--output", type=Path, default=ROOT / "preprocessed", help="preprocessed output directory")
    src_grp = p_imp.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--vocals-dir", type=Path, help="Directory of pre-separated dry vocal files from any tool")
    src_grp.add_argument("--clean-raw", action="store_true", help="Source audio is already clean solo speech/singing")
    p_imp.add_argument("--files", nargs="*", help="Filter specific source stems")
    p_imp.add_argument("--name-map", type=Path, help="Identity map for numeric input names")
    p_imp.set_defaults(func=cmd_import_vocals)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
