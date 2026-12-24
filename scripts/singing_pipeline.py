"""Deterministic singing master import, QA preparation, offline review and release."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audio_preparation import sha256_file
from match_singing_lyrics import prescreen

ROOT = HERE.parent
PASS = {"keep", "keep_needs_karaoke"}
ISSUES = {"clean", "bleed", "cut_bad", "artifact", "non_singing"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        check(key not in obj, f"Duplicate key: {key}")
        obj[key] = value
    return obj


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def digest(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def save(path, obj):
    write(path, dump(obj) + "\n")


def identifier(value):
    check(isinstance(value, str) and value.strip(" .") and
          not re.search(r'[<>:"/\\|?*\x00-\x1f]', value) and not value.endswith((" ", ".")),
          f"Invalid ID: {value!r}")
    return value


def wav_check(path, *, frames=None, master=False):
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(path) as f:
        check(f.format in {"WAV", "WAVEX", "RF64"} and f.samplerate == 44100 and f.channels == 1
              and f.frames > 0 and f.subtype in ({"FLOAT"} if master else {"FLOAT", "PCM_16"}),
              f"Unexpected WAV format: {path}")
        check(frames is None or f.frames == frames, f"Frame mismatch: {path}")
        peak = 0.
        for chunk in f.blocks(blocksize=262144, dtype="float32"):
            check(np.isfinite(chunk).all(), f"Invalid samples: {path}")
            peak = max(peak, float(np.max(np.abs(chunk))))
        check(peak > 0, f"Silent WAV: {path}")
        return f.frames


def publish(temp, target):
    check(not target.exists(), f"Choose a new destination: {target}")
    temp.rename(target)


def approved(screen):
    rows = load(screen)["tracks"]
    selected, known = {}, set()
    for row in rows:
        stem = identifier(row["stem"])
        decision = row.get("decision")
        check(decision in PASS | {None, "reject_duet", "reject_original_vocal", "reject_noisy"},
              f"Unexpected S2 decision: {stem}")
        check(stem.casefold() not in known, f"Ambiguous stem: {stem}")
        known.add(stem.casefold())
        if decision in PASS:
            selected[stem] = decision
    check(selected, "No S2-approved items")
    return selected


def base_masters(args):
    """Filter the extraction manifest before delegating separation and import."""
    manifest = args.preprocessed / "preprocess_manifest.json"
    files = load(manifest)["files"]
    selected = {}
    for stem in approved(args.screen):
        row = files[stem]
        check(Path(row["source"]).resolve().is_relative_to(args.raw.resolve()), f"Source outside RAW: {stem}")
        check(row["extraction"] == "done" and sha256_file(Path(row["audio"])) == row["audio_sha256"],
              f"Missing or changed extraction: {stem}")
        check(not row.get("vocals") or not Path(row["vocals"]).exists(), f"Master exists: {stem}")
        selected[stem] = row
        print(stem, "vocal")
    if not args.apply:
        print("Preview only. Use --apply for separation and import.")
        return
    args.work.mkdir(parents=True)
    filtered = args.work / "approved.json"
    save(filtered, {"files": selected})
    vocal = args.work / "vocals"
    subprocess.run([args.python, args.separator, filtered, "--output-dir", vocal,
                    "--models-dir", args.models_dir, "--preset", "vocal"], check=True)
    cmd = [sys.executable, HERE / "prepare_sources.py", "import-vocals", "--input", args.raw,
           "--output", args.preprocessed, "--vocals-dir", vocal, "--files", *selected]
    if args.name_map:
        cmd.extend(["--name-map", args.name_map])
    subprocess.run(cmd, check=True)
    files = load(manifest)["files"]
    mapping = {}
    for stem in selected:
        row = files[stem]
        check(row["separation"] == "done" and sha256_file(Path(row["vocals"])) == row["vocal_info"]["sha256"],
              f"Unverified import: {stem}")
        mapping[stem] = dict(path=row["vocals"], sha256=row["vocal_info"]["sha256"])
    save(args.work / "base.json", mapping)


def refine(args):
    tasks = []
    mapping = load(args.base_manifest) if args.base_manifest else None
    for stem, decision in approved(args.screen).items():
        if mapping is not None:
            path = Path(mapping[stem]["path"])
            check(sha256_file(path) == mapping[stem]["sha256"], f"Base master changed: {stem}")
            candidates = [path]
        else:
            candidates = [d / (stem + "_vocal.wav") for d in args.masters]
        matches = [p for p in candidates if p.is_file()]
        check(len(matches) == 1, f"Expected one base master: {stem}")
        base = matches[0].resolve()
        frames = wav_check(base, master=True)
        check(base.name.endswith("_vocal.wav"), f"Unexpected base master: {base}")
        dst = base.with_name(base.name.removesuffix("_vocal.wav") + "_singing_clean.wav")
        check(not dst.exists(), f"Master exists: {dst}")
        lead = decision == "keep_needs_karaoke"
        tasks.append((base, dst, frames, lead))
        print(stem, "karaoke -> dereverb" if lead else "dereverb")
    check(len({t[0].stem.casefold() for t in tasks}) == len(tasks), "Duplicate master names")
    if not args.apply:
        print("Preview only. Use --apply to import or run the planned jobs.")
        return
    check(not args.work.exists(), "Use a fresh work directory for S3")
    args.work.mkdir(parents=True)
    processed = args.processed_dir or args.work / "processed"
    settings = dict(description=args.parameters, mode="import")
    if args.models_dir:
        settings.update(mode="pymss", models_dir=str(args.models_dir.resolve()),
                        adapter=str(args.separator.resolve()), adapter_sha256=sha256_file(args.separator))
        if args.separator.resolve() == (ROOT / "adapters/separate_vocals.py").resolve():
            sys.path.insert(0, str(ROOT / "adapters"))
            from separate_vocals import PRESETS
            settings["checkpoints"] = {k: str(PRESETS[k]["ckpt"]) for k in ("karaoke", "dereverb")}
        lead_inputs = [base for base, _, _, lead in tasks if lead]
        for preset, inputs in [
            ("karaoke", lead_inputs),
            ("dereverb", [processed / (base.stem + "_lead.wav") if lead else base
                          for base, _, _, lead in tasks]),
        ]:
            if inputs:
                subprocess.run([args.python, args.separator, *inputs, "--output-dir", processed,
                                "--models-dir", args.models_dir, "--preset", preset], check=True)
    reports = []
    for base, dst, frames, lead in tasks:
        src = processed / (base.stem + ("_lead" if lead else "") + "_dereverb.wav")
        wav_check(src, frames=frames, master=True)
        reports.append(dict(input=str(base), input_sha256=sha256_file(base), lead=lead,
                            presets=["karaoke", "dereverb"] if lead else ["dereverb"],
                            dereverb=str(src.resolve()), sha256=sha256_file(src), frames=frames,
                            output=str(dst), parameters=settings))
    for row in reports:
        dst = Path(row["output"])
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            copy = Path(tmp) / dst.name
            shutil.copyfile(row["dereverb"], copy)
            check(sha256_file(copy) == row["sha256"], "Master changed during import")
            publish(copy, dst)
    save(args.work / "masters.json", reports)
    print(f"Imported {len(reports)} masters. Log: {args.work / 'masters.json'}")


def check_exact(expected, actual):
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    check(not missing and not extra, f"ID mismatch: missing={sorted(missing)[:8]}, extra={sorted(extra)[:8]}")


def records(path):
    if path.suffix.lower() != ".jsonl":
        return load(path)
    return [json.loads(line, object_pairs_hook=unique)
            for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def keyed(rows):
    check(isinstance(rows, list), "Expected a JSON array or JSONL")
    result = {}
    for row in rows:
        cid = identifier(row["id"])
        check(cid not in result, f"Duplicate ID: {cid}")
        result[cid] = row
    return result


def transcript(text):
    check(isinstance(text, str), "Expected transcript text")
    return " ".join(text.split())


def lyric(text):
    value = transcript(text)
    check(value and not re.search(r"[\[\]\x00]", value) and any(c.isalnum() for c in value),
          "Expected plain, nonempty lyrics")
    return value


def make_jobs(folder, manifest, texts=None):
    items = manifest["clips"]
    if texts is not None:
        check_exact(items, texts)
        durations = {id_: row["frames"] / 44100 for id_, row in items.items()}
        report = prescreen(texts, durations, list(items))
        save(folder / "lyrics/asr_prescreen.json", report)
        allowed = {r["id"] for r in report["clips"] if r["decision"] == "pass_lyric"}
    else:
        allowed = set(items)
    jobs = []
    for cid, row in items.items():
        if cid not in allowed:
            continue
        job = dict(id=cid, audio=row["cache"])
        if texts is not None:
            job["lyrics"] = lyric(texts[cid])
            write(folder / "lyrics/labs" / (cid + ".lab"), job["lyrics"] + "\n")
        jobs.append(job)
    for i in range(0, len(jobs), manifest["pack_size"]):
        save(folder / "packs" / f"{i // manifest['pack_size'] + 1:05}.json",
             jobs[i:i + manifest["pack_size"]])
    save(folder / "jobs.json", jobs)
    save(folder / "batch.json", {"digest": digest([manifest, jobs])})
    print(f"QA jobs: {len(jobs)} of {len(items)}")


def prepare(args):
    import soundfile as sf
    from scipy.signal import resample_poly

    work = args.work.resolve()
    check(not work.exists(), "Use a fresh work directory")
    check(args.pack_size > 0, "Invalid pack size")
    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        folder = Path(tmp) / "batch"
        cache = folder / "cache_16k"
        cache.mkdir(parents=True)
        items, seen, indexes = {}, set(), {}
        for index in args.index:
            index = index.resolve()
            doc = load(index)
            check(doc["mode"] == "singing", f"Not a singing index: {index}")
            indexes[str(index)] = sha256_file(index)
            for source in doc["sources"]:
                for clip in source["clips"]:
                    cid = identifier(clip["id"])
                    check(cid.casefold() not in seen, f"Duplicate clip: {cid}")
                    seen.add(cid.casefold())
                    audio = (index.parent / clip["path"]).resolve()
                    check(audio == index.parent / "clips" / (cid + ".wav"), f"Unexpected clip path: {cid}")
                    frames = wav_check(audio, frames=clip["end_frame"] - clip["begin_frame"])
                    buf, _ = sf.read(audio, dtype="float32")
                    dest = cache / (cid + ".wav")
                    sf.write(dest, resample_poly(buf, 160, 441), 16000, subtype="PCM_16")
                    items[cid] = dict(wav=str(audio), frames=frames, sha256=sha256_file(audio),
                                      cache="cache_16k/" + dest.name, cache_sha256=sha256_file(dest),
                                      category=clip["category"], risk=bool(clip.get("voiceprint_warning")))
        check(items, "No clips in index")
        manifest = dict(mode=args.mode, clips=items, indexes=indexes, pack_size=args.pack_size)
        save(folder / "manifest.json", manifest)
        if args.mode == "svc":
            make_jobs(folder / "qa", manifest)
        publish(folder, work)
    print(f"Prepared {len(items)} clips in {work}")


def verify(work):
    manifest = load(work / "manifest.json")
    for path, expected in manifest["indexes"].items():
        check(sha256_file(Path(path)) == expected, "Index changed; prepare a new batch")
    for cid, row in manifest["clips"].items():
        check(sha256_file(Path(row["wav"])) == row["sha256"], f"Clip changed: {cid}")
        check(sha256_file(work / row["cache"]) == row["cache_sha256"], f"Cache changed: {cid}")
    return manifest


def lyrics(args):
    work = args.work.resolve()
    manifest = verify(work)
    check(manifest["mode"] == "svs", "Lyrics are only used for SVS")
    data = records(args.asr)
    check(isinstance(data, (dict, list)), "Expected ASR mapping or array")
    if isinstance(data, list):
        data = {k: v.get("asr", v.get("text")) for k, v in keyed(data).items()}
    texts = {k: transcript(v) for k, v in data.items()}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp) / "qa"
        make_jobs(folder, manifest, texts)
        publish(folder, work / "qa")


def load_qa(work):
    manifest = verify(work)
    raw_jobs = load(work / "qa/jobs.json")
    check(digest([manifest, raw_jobs]) == load(work / "qa/batch.json")["digest"], "QA batch changed")
    jobs = keyed(raw_jobs)
    check(jobs, "No eligible clips")
    for cid in jobs:
        if manifest["mode"] == "svs":
            lab = work / "qa/lyrics/labs" / (cid + ".lab")
            check(jobs[cid]["lyrics"] == lyric(lab.read_text(encoding="utf-8-sig")), f"Draft changed: {cid}")
    return manifest, jobs


def validate_qa_row(cid, r):
    check(set(r) == {"id", "issue", "status", "confidence", "note"} and
          all(isinstance(v, str) for v in r.values()), f"Invalid QA fields: {cid}")
    check(r["status"] in {"keep", "review", "drop"} and r["issue"] in ISSUES and
          r["confidence"] in {"high", "medium", "low"}, f"Invalid QA values: {cid}")
    check(r["status"] != "keep" or r["issue"] == "clean", f"Unclean keep: {cid}")
    if r["status"] == "keep" and r["confidence"] == "high":
        check(not r["note"], f"Unexpected note on high-confidence keep: {cid}")
    if r["status"] != "keep":
        check(r["note"].strip(), f"Missing review/drop reason: {cid}")


def validated(work, results):
    manifest, jobs = load_qa(work)
    rows = keyed([row for result in results for row in records(result)])
    check_exact(jobs, rows)
    for cid, r in rows.items():
        validate_qa_row(cid, r)
    return manifest, jobs, rows, digest([manifest, jobs, rows])


def review(args):
    work = args.work.resolve()
    manifest, jobs, rows, token = validated(work, args.results)
    listing = []
    for cid, job in jobs.items():
        clip = manifest["clips"][cid]
        try:
            url = quote(Path(os.path.relpath(clip["wav"], work)).as_posix())
        except ValueError:  # different Windows volumes
            url = Path(clip["wav"]).as_uri()
        listing.append(dict(**rows[cid], url=url, seconds=round(clip["frames"]/44100, 2),
                            category=clip["category"], lyrics=job.get("lyrics")))
    template = (ROOT / "assets/singing_review.html").read_text(encoding="utf8")
    payload = dump(dict(mode=manifest["mode"], batch=token, items=listing)).replace("<", "\\u003c")
    page = template.replace("__BATCH_DATA__", payload)
    out = work / "review.html"
    if out.exists():
        check(out.read_text(encoding="utf8") == page, "Review already exists; use a separate batch")
    else:
        write(out, page)
    print(f"Validated {len(rows)} rows. {out}")


def export(args):
    import soundfile as sf

    work = args.work.resolve()
    manifest, jobs, rows, token = validated(work, args.results)
    decisions = {}
    if args.decisions:
        submitted = load(args.decisions)
        check(submitted["batch"] == token, "Stale or unrelated review")
        decisions = keyed(submitted["items"])
        check_exact(jobs, decisions)
    target = args.output.resolve()
    check(not target.exists(), "Output already exists; use a fresh release directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    kept, excluded = [], []
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        release = Path(tmp) / "release"
        wavs = release / "wavs"
        wavs.mkdir(parents=True)
        for cid, row in rows.items():
            decision = decisions.get(cid, row)
            status = decision["status"]
            starred = bool(decision.get("starred", False)) and status == "keep"
            check(status in {"keep", "review", "drop"}, f"Invalid final status: {cid}")
            if status != "keep" or (args.starred_only and not starred):
                excluded.append(dict(id=cid, status=status))
                continue
            clip = manifest["clips"][cid]
            src = Path(clip["wav"])
            dst = wavs / (cid + ".wav")
            if sf.info(src).subtype == "PCM_16":
                shutil.copyfile(src, dst)
            else:
                samples, _ = sf.read(src)
                sf.write(dst, samples, 44100, subtype="PCM_16")
            wav_check(dst, frames=clip["frames"])
            record = dict(id=cid, audio="wavs/" + dst.name, frames=clip["frames"],
                          sha256=sha256_file(dst), original_status=row["status"], starred=starred)
            if manifest["mode"] == "svs":
                text = lyric(decision.get("lyrics", jobs[cid]["lyrics"]))
                write(dst.with_suffix(".lab"), text + "\n")
                record["lab"] = "wavs/" + cid + ".lab"
            kept.append(record)
        check(kept, "No approved clips to export" if not args.starred_only else "No starred clips to export")
        summary = dict(mode=manifest["mode"], sample_rate=44100, count=len(kept),
                       duration_seconds=sum(r["frames"] for r in kept)/44100, batch=token,
                       starred_exported=sum(1 for r in kept if r["starred"]),
                       clips=kept, excluded=excluded, prescreened=len(manifest["clips"])-len(jobs))
        if args.starred_only:
            summary["starred_only"] = True
        save(release / "summary.json", summary)
        publish(release, target)
    print(f"Exported {len(kept)} clips to {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)

    def command(name, fn, desc):
        p = sub.add_parser(name, help=desc)
        p.set_defaults(fn=fn)
        p.add_argument("--work", required=True, type=Path, help="Batch directory")
        return p

    p = command("base", base_masters, "Separate and import only S2-approved extractions")
    p.add_argument("--screen", required=True, type=Path)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--preprocessed", required=True, type=Path)
    p.add_argument("--name-map", type=Path, help="Reuse the identity map supplied during extraction")
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--separator", type=Path, default=ROOT / "adapters/separate_vocals.py")
    p.add_argument("--apply", action="store_true")
    p = command("refine", refine, "Preview or apply S2-approved refinement and import")
    p.add_argument("--screen", required=True, type=Path)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--masters", nargs="+", type=Path, help="Folders containing *_vocal.wav")
    sources.add_argument("--base-manifest", type=Path, help="base.json written by base")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--processed-dir", type=Path, help="Existing adapter outputs, no inference")
    group.add_argument("--models-dir", type=Path, help="Run the Pymss adapter on --apply")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--separator", type=Path, default=ROOT / "adapters/separate_vocals.py")
    p.add_argument("--parameters", default="", help="Model and settings used for these files")
    p.add_argument("--apply", action="store_true")
    p = command("prepare", prepare, "Index clips, cache audio and create SVC QA packs")
    p.add_argument("--mode", choices=("svc", "svs"), required=True)
    p.add_argument("--index", nargs="+", type=Path, required=True)
    p.add_argument("--pack-size", type=int, default=35)
    p = command("lyrics", lyrics, "Screen SVS transcripts, write LAB drafts and QA packs")
    p.add_argument("--asr", required=True, type=Path)
    for name, fn, desc in [("review", review, "Validate QA and render review.html"),
                           ("export", export, "Release approved clips into a new folder")]:
        p = command(name, fn, desc)
        p.add_argument("--results", nargs="+", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--starred-only", action="store_true", help="Export only human-starred authoritative clips (starred=true)")
    approval = p.add_mutually_exclusive_group(required=True)
    approval.add_argument("--decisions", type=Path, help="Reviewed decisions.json")
    approval.add_argument("--confirm-keeps", action="store_true", help="Explicitly accept clean keeps only")
    args = parser.parse_args()
    try:
        args.fn(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
