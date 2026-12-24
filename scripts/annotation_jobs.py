"""Local inputs, output contracts and comparison for independent listening jobs."""
from __future__ import annotations

from collections import Counter
import contextlib
import copy
import csv
import io
import shutil
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unicodedata

import converge_tags as tags
from singing_pipeline import (check, check_exact, digest, dump, identifier, keyed, load, load_qa,
                              records, sha256_file, validate_qa_row, wav_check, write)

DECISIONS = {"keep", "keep_needs_karaoke", "reject_duet", "reject_original_vocal", "reject_noisy", None}
STRONG = {"angry", "excited", "fearful", "shouting", "screaming", "crying voice", "sobbing"}


def lines(rows):
    return "".join(dump(row) + "\n" for row in rows)


def audio_file(path):
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def verified(file):
    path = Path(file["path"])
    check(sha256_file(path) == file["sha256"], "Input changed. Prepare a new queue.")
    return path


def counts(items):
    durations = [v["seconds"] for v in items.values()]
    return dict(total=len(items), seconds=round(sum(durations), 2),
                under_1=sum(t < 1 for t in durations), from_1_to_2=sum(1 <= t < 2 for t in durations),
                from_2_to_3=sum(2 <= t < 3 for t in durations), over_16=sum(t > 16 for t in durations))


def speech_items(args, work, snapshots, skipped):
    import soundfile as sf
    from scipy.signal import resample_poly

    items, seen, keys = {}, set(), set()
    cache = work / "cache_16k"
    cache.mkdir()
    for index in args.index:
        index = index.resolve()
        snapshots.append(audio_file(index))
        doc = load(index)
        check(doc.get("mode") != "singing", "Use singing mode with a prepared S5 batch")
        for source in doc["sources"]:
            check(source["sample_rate"] == 44100, "Expected 44.1 kHz index")
            for clip in source["clips"]:
                rel = Path(clip["path"].replace("\\", "/"))
                cid = identifier(rel.stem)
                wav = (index.parent / rel).resolve()
                check(wav == index.parent / "clips" / (cid + ".wav"), "Invalid clip path")
                check(cid.casefold() not in seen, f"Duplicate clip ID: {cid}")
                seen.add(cid.casefold())
                begin, end = clip["begin_frame"], clip["end_frame"]
                check(0 <= begin < end <= source["source_frames"], "Invalid source range")
                identity = (source["source_sha256"], begin, end)
                if clip.get("reviewed") or wav.with_suffix(".lab").exists():
                    skipped[cid] = "protected"
                    keys.add(identity)
                    continue
                if identity in keys:
                    skipped[cid] = "duplicate"
                    continue
                keys.add(identity)
                if end - begin < math.ceil(44100 * max(args.min_seconds, tags.MIN_ANNOTATION_SECONDS)):
                    skipped[cid] = "duration"
                    continue
                frames = wav_check(wav, frames=end-begin)
                data, _ = sf.read(wav, dtype="float32")
                dest = cache / wav.name
                sf.write(dest, resample_poly(data, 160, 441), 16000, subtype="PCM_16")
                items[cid] = dict(seconds=frames/44100, audio=[audio_file(dest)], original=audio_file(wav),
                                  begin=begin, end=end, category=clip.get("category"))
    if items and args.mode == "tts":
        out = work / "prescan_valleys.jsonl"
        with contextlib.redirect_stdout(io.StringIO()):
            tags.cmd_prescan(SimpleNamespace(wav_dir=cache, output=out, min_gap_sec=.50))
        for row in records(out):
            items[row["id"]]["valleys"] = row["silence_valleys"]
    return items


def singing_items(batch, snapshots, *, transcription=False):
    if transcription:
        from singing_pipeline import verify
        manifest = verify(batch)
        check(manifest["mode"] == "svs", "SVS batch required for lyric transcription")
        jobs = {cid: {} for cid in manifest["clips"]}
        names = ["manifest.json"]
    else:
        manifest, jobs = load_qa(batch)
        names = ["manifest.json", "qa/jobs.json", "qa/batch.json"]
    for name in names:
        snapshots.append(audio_file(batch / name))
    items = {}
    for cid, job in jobs.items():
        clip = manifest["clips"][cid]
        if "lyrics" in job:
            snapshots.append(audio_file(batch / "qa/lyrics/labs" / (cid + ".lab")))
        items[cid] = dict(seconds=clip["frames"]/44100, audio=[audio_file(batch / clip["cache"])],
                          original=dict(path=clip["wav"], sha256=clip["sha256"]),
                          category=clip["category"], lyrics=job.get("lyrics"),
                          risk=clip["category"] != "ready" or clip.get("risk", False))
    return items


def screen_items(manifest, work, snapshots):
    import soundfile as sf

    snapshots.append(audio_file(manifest))
    cache = work / "cache_16k"
    cache.mkdir(exist_ok=True)
    items = {}
    for track in load(manifest)["tracks"]:
        cid = identifier(track["stem"])
        check(cid not in items and track["probes"], "Duplicate or empty probe group")
        audio, seconds = [], 0.
        for idx, probe in enumerate(track["probes"], 1):
            path = (manifest.parent / probe["file"]).resolve()
            check(path.parent == manifest.parent.resolve() and path.suffix.lower() == ".wav", "Invalid probe")
            info = sf.info(path)
            check((info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16"), "Invalid probe format")
            # Re-encode into a fresh PCM16 WAV inside queue cache so legacy/external probes carry zero metadata.
            samples, sr = sf.read(path, dtype="float32", always_2d=False)
            check(sr == 16000 and len(samples) == info.frames, "Invalid probe audio data")
            dest = cache / f"{cid}_p{idx:02d}.wav"
            sf.write(dest, samples, 16000, subtype="PCM_16")
            seconds += info.duration
            audio.append(audio_file(dest))
        items[cid] = dict(seconds=seconds, audio=audio, source=track["source"])
    return items


def validate(mode, row, seconds, *, tag_lang=None, reviewed=None):
    """Validate a single result and return its canonical, exportable fields."""
    cid = identifier(row["id"])
    if mode == "singing":
        validate_qa_row(cid, row)
        return row
    if mode == "screen":
        check(row["decision"] in DECISIONS and isinstance(row["note"], str)
              and row["confidence"] in tags.VALID_CONFIDENCE, "Invalid screening decision")
        return {k: row[k] for k in ("id", "decision", "confidence", "note")}
    if mode == "asr":
        check(isinstance(row["asr"], str), "Expected ASR text")
        confidence = row.get("confidence", "medium")
        check(confidence in tags.VALID_CONFIDENCE, "Invalid confidence")
        text = row["asr"].strip()
        explicit_review = (
            ("reviewed" in row and bool(row["reviewed"]))
            or ("status" in row and row.get("reviewed") is not False)
        )
        is_reviewed = True if reviewed is True else bool(explicit_review)
        status = row.get("status", "keep" if normalize(text) else "review")
        check(status in tags.VALID_STATUS and (status != "keep" or normalize(text))
              and isinstance(row.get("note", ""), str), "Invalid ASR status")
        result = dict(id=cid, asr=text, status=status, note=row.get("note", ""), reviewed=is_reviewed)
        if "confidence" in row:
            result["confidence"] = confidence
        return result
    return tags.flat_annotation(row, tag_lang=tag_lang)


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def signature(mode, row, aliases):
    if mode == "screen":
        return row["decision"]
    if mode == "singing":
        return row["status"], row["issue"]
    if mode == "asr":
        return row["status"], normalize(row["asr"])
    spans = []
    for seg in tags._iter_record_segments(row):
        labels = tuple(sorted(aliases.get(t, t) for t in [*seg["tags"], seg["custom_tag"]]
                              if t and aliases.get(t, t)))
        text = normalize(seg["text"])
        if seg["kind"] == "speech" and spans and spans[-1][:2] == ("speech", labels):
            spans[-1] = ("speech", labels, spans[-1][2] + text)
        else:
            spans.append((seg["kind"], labels, text))
    return row["status"], row["speaker"], row["cut"], spans


def conflict(mode, a, b, aliases):
    return signature(mode, a, aliases) != signature(mode, b, aliases)


def risk(mode, item, row):
    if item.get("risk") or row.get("confidence") == "low":
        return True
    if mode == "screen":
        return row["decision"] is None
    if mode == "asr":
        return row["status"] == "review" or len(normalize(row["asr"])) < item["seconds"]*.35 or "�" in row["asr"]
    if row["status"] == "review" or row.get("speaker") in {"uncertain", "mixed"}:
        return True
    if mode == "tts":
        return any(STRONG.intersection(s["tags"]) for s in tags._iter_record_segments(row))
    return bool(row["note"])


def speech_batch_token(state):
    originals = {cid: item["original"]["sha256"] for cid, item in sorted(state["items"].items()) if "original" in item}
    return digest([
        state["mode"],
        state.get("tag_lang"),
        originals,
        state["final"],
    ])


def compile_output(state, target):
    mode, items = state["mode"], state["items"]
    final = state["final"]
    tag_lang = state.get("tag_lang")
    check_exact(items, final)
    for file in state["snapshots"]:
        verified(file)
    for cid, item in items.items():
        for file in item["audio"]:
            verified(file)
        if "original" in item:
            verified(item["original"])
        validate(mode, final[cid], item["seconds"], tag_lang=tag_lang,
                 reviewed=final[cid].get("reviewed", True) if mode == "asr" else None)
    rows = [final[cid] for cid in items]
    if mode == "screen":
        tracks = [dict(stem=r["id"], audio=items[r["id"]]["source"], decision=r["decision"],
                       note=r["note"], confidence=r["confidence"]) for r in rows]
        write(target / "singing_screen.json", dump(dict(tracks=tracks)))
    else:
        write(target / "results.jsonl", lines(rows))
    if state.get("lyrics_asr"):
        write(target / "raw_asr.json", dump({r["id"]: r["asr"] for r in rows}))
    elif mode in {"asr", "tts"}:
        speech_review(state, target)
    status = Counter(str(r.get("status", r.get("decision", "asr"))) for r in rows)
    report = dict(mode=mode, durations=counts(items), status=status, excluded=Counter(state["skipped"].values()),
                  blind=len(state["blind"]), conflicts=len(state["arbitrate"]),
                  expanded=state["expanded"], held=len(state["locked"]))
    if mode in {"asr", "tts"} and not state.get("lyrics_asr"):
        report["batch"] = speech_batch_token(state)
    if mode == "tts":
        report["tag_lang"] = tag_lang or tags.DEFAULT_TAG_LANG
    if mode == "asr" and not state.get("lyrics_asr"):
        report["reviewed"] = sum(1 for r in rows if r.get("reviewed", True))
        report["unreviewed"] = sum(1 for r in rows if not r.get("reviewed", True))
    write(target / "summary.json", dump(report))
    return report


def speech_review(state, target, *, resolved_rows=None):
    rows_map = resolved_rows if resolved_rows is not None else state["final"]
    listing = []
    for cid, item in state["items"].items():
        r = rows_map[cid]
        text = r["annotated_text"] if state["mode"] == "tts" else r["asr"]
        entry = dict(id=cid, status=r["status"], starred=bool(r.get("starred", False)) and r["status"] == "keep",
                     text=text, description=r.get("description", ""),
                     confidence=r.get("confidence", ""), speaker=r.get("speaker", ""),
                     cut=r.get("cut", ""), note=r.get("note", ""), seconds=round(item["seconds"], 3),
                     url=Path(item["original"]["path"]).as_uri())
        if state["mode"] == "asr":
            entry["reviewed"] = bool(r.get("reviewed", True))
        listing.append(entry)
    tables = {"summary": listing}
    for label in sorted(tags.VALID_STATUS):
        tables[label] = [r for r in listing if r["status"] == label]
    for label, entries in tables.items():
        with (target / (label + ".csv")).open("x", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(listing[0]))
            writer.writeheader()
            for row in entries:
                writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                                 else v for k, v in row.items()})
    page = Path(__file__).resolve().parents[1] / "assets/speech_review.html"
    payload = dict(
        schema_version=1,
        batch=speech_batch_token(state),
        version=digest(rows_map),
        mode=state["mode"],
        tag_lang=state.get("tag_lang") or tags.DEFAULT_TAG_LANG,
        items=listing,
    )
    write(target / "review.html", page.read_text("utf8").replace("__ROWS__", dump(payload).replace("<", "\\u003c")))


def merge_speech_decisions(state, decisions_path):
    """Validate batch-scoped human review decisions and merge only edited fields onto a copy of state['final']."""
    check(not state.get("lyrics_asr") and state["mode"] in {"tts", "asr"}, "Decisions import is for speech queues only")
    submitted = load(decisions_path)
    check(isinstance(submitted, dict), "Invalid speech decisions JSON")
    expected_batch = speech_batch_token(state)
    check(submitted.get("batch") == expected_batch, "Stale or unrelated speech review (batch mismatch)")
    check(not submitted.get("conflicts"), "Resolve all review conflicts before importing decisions")

    raw_list = submitted.get("changed")
    check(isinstance(raw_list, list), "Decisions JSON must contain a 'changed' list")

    merged = copy.deepcopy(state["final"])
    tag_lang = state.get("tag_lang")
    seen = set()
    applied = 0

    for entry in raw_list:
        check(isinstance(entry, dict) and isinstance(entry.get("id"), str), "Invalid decision row")
        cid = entry["id"]
        check(cid in merged, f"Unknown clip ID in decisions: {cid}")
        check(cid not in seen, f"Duplicate clip ID in decisions: {cid}")
        seen.add(cid)
        row = merged[cid]
        orig = state["final"][cid]
        fields = entry.get("changed_fields")
        if not isinstance(fields, list):
            fields = []
            if entry.get("status") and entry["status"] != orig.get("status"):
                fields.append("status")
            if bool(entry.get("starred", False)) != bool(orig.get("starred", False)):
                fields.append("starred")
            orig_text = orig["annotated_text"] if state["mode"] == "tts" else orig.get("asr", "")
            if isinstance(entry.get("text"), str) and entry["text"].strip() != orig_text.strip():
                fields.append("text")
            u_note = (entry.get("user_note") or "").strip()
            if u_note:
                fields.append("user_note")
        if not fields:
            continue

        row_changed = False
        if "status" in fields:
            new_status = entry.get("status")
            check(new_status in tags.VALID_STATUS, f"Invalid decision status for {cid}: {new_status!r}")
            if new_status != row.get("status"):
                row["status"] = new_status
                row_changed = True
                if new_status != "keep" and row.get("starred"):
                    row["starred"] = False
                if state["mode"] == "tts" and new_status == "keep":
                    row["speaker"] = "target"
                    row["cut"] = "clean"

        if "starred" in fields:
            new_star = bool(entry.get("starred", False))
            if new_star != bool(row.get("starred", False)):
                row["starred"] = new_star
                row_changed = True
            if new_star and row.get("status") != "keep":
                row["status"] = "keep"
                row_changed = True
                if state["mode"] == "tts":
                    row["speaker"] = "target"
                    row["cut"] = "clean"

        if "text" in fields:
            check(isinstance(entry.get("text"), str), f"Invalid decision text for {cid}")
            new_text = entry["text"].strip()
            if state["mode"] == "tts":
                row["annotated_text"] = new_text
                row["asr"] = tags.plain_transcript(new_text)
            else:
                row["asr"] = new_text
            row_changed = True

        if "user_note" in fields:
            u_note = (entry.get("user_note") if isinstance(entry.get("user_note"), str) else entry.get("note", "")).strip()
            if u_note:
                row["note"] = u_note
                row_changed = True

        if row_changed:
            if state["mode"] == "tts":
                errs = tags.validate_record(row, tag_lang=tag_lang)
                check(not errs, f"Invalid reviewed TTS record {cid}: {errs[0] if errs else ''}")
            else:
                check(row["status"] in tags.VALID_STATUS and (row["status"] != "keep" or normalize(row["asr"])),
                      f"Invalid reviewed ASR record {cid}")
            applied += 1

    if state["mode"] == "asr":
        for row in merged.values():
            row["reviewed"] = True
    return merged, applied


def apply_speech_decisions(state, final, decisions_path, target):
    """Keep work/final immutable and materialize merged review page, CSVs, and results.jsonl into target."""
    rows = keyed(records(final / "results.jsonl"))
    check(rows == state["final"], "Final results changed")
    merged, applied = merge_speech_decisions(state, decisions_path)
    target.mkdir(parents=True, exist_ok=True)
    ordered = [merged[cid] for cid in state["items"]]
    write(target / "results.jsonl", lines(ordered))
    speech_review(state, target, resolved_rows=merged)
    status = Counter(str(r["status"]) for r in ordered)
    report = dict(
        mode=state["mode"],
        batch=speech_batch_token(state),
        durations=counts(state["items"]),
        status=status,
        decisions_applied=applied,
    )
    if state["mode"] == "tts":
        report["tag_lang"] = state.get("tag_lang") or tags.DEFAULT_TAG_LANG
    else:
        report["reviewed"] = len(ordered)
        report["unreviewed"] = 0
    write(target / "summary.json", dump(report))
    return report


def export_speech(state, final, target, *, decisions=None, allow_unreviewed=False, starred_only=False):
    """Read only the verified input selection. Publish paired keep items separately."""
    import soundfile as sf

    check(not state.get("lyrics_asr") and state["mode"] in {"tts", "asr"}, "Use the singing pipeline to release singing clips")
    rows = keyed(records(final / "results.jsonl"))
    check(rows == state["final"], "Final results changed")
    applied_decisions = 0
    if decisions is not None:
        rows, applied_decisions = merge_speech_decisions(state, decisions)
    if starred_only:
        export_ids = [cid for cid in state["items"] if rows[cid]["status"] == "keep" and rows[cid].get("starred")]
        check(export_ids, "No starred clips found; mark ★ 精选 in review.html and pass --decisions first")
    else:
        export_ids = list(state["items"])
    files = {cid: verified(state["items"][cid]["original"]) for cid in export_ids}
    target.mkdir()
    if state["mode"] == "tts":
        with tempfile.TemporaryDirectory(dir=target) as scratch:
            if decisions is not None or starred_only:
                input_jsonl = Path(scratch) / "merged_results.jsonl"
                write(input_jsonl, lines([rows[cid] for cid in export_ids]))
            else:
                input_jsonl = final / "results.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                tags.cmd_apply_map(SimpleNamespace(input=input_jsonl, map=None,
                                    output_dir=target, source_wav_dir=None, drop_below_min=False,
                                    copy_wavs=True, include_review=False),
                                    sources=files)
        output = [row for row in records(target / "summary.jsonl") if row.get("audio")]
        (target / "summary.jsonl").write_text(lines(output), encoding="utf8")
        with contextlib.redirect_stdout(io.StringIO()):
            tags.cmd_stats(SimpleNamespace(input=target, output=None, vocabulary=None))
    else:
        unreviewed = [cid for cid in export_ids if rows[cid]["status"] == "keep" and not rows[cid].get("reviewed", True)]
        check(
            not unreviewed or allow_unreviewed,
            f"{len(unreviewed)} ASR clip(s) were transcribed only and not audio-reviewed; "
            "pass --decisions after review or --allow-unreviewed to export transcripts without audio QA",
        )
        output = []
        (target / "wavs").mkdir()
        for cid in export_ids:
            row = rows[cid]
            if row["status"] != "keep":
                continue
            dst = target / "wavs" / (cid + ".wav")
            shutil.copyfile(files[cid], dst)
            write(dst.with_suffix(".lab"), row["asr"] + "\n")
            output.append(dict(row, audio="wavs/" + dst.name, lab="wavs/" + cid + ".lab"))
        write(target / "summary.jsonl", lines(output))
    check(output, "No approved clips")
    starred_exported = sum(1 for row in output if row.get("starred"))
    if decisions is not None:
        write(
            target / "decisions_applied.json",
            dump(dict(batch=speech_batch_token(state), applied_changes=applied_decisions,
                      starred_only=bool(starred_only), starred_exported=starred_exported)),
        )
    times = {}
    for row in output:
        path = target / row["audio"]
        check(path.is_file() and (target / row["lab"]).is_file(), "Missing WAV or LAB")
        info = sf.info(path)
        check(info.frames >= info.samplerate * tags.MIN_ANNOTATION_SECONDS, "Short file in release")
        times[row["id"]] = dict(seconds=info.duration)
    result = counts(times)
    if starred_exported or starred_only:
        result["starred_exported"] = starred_exported
    if starred_only:
        result["starred_only"] = True
    if decisions is not None:
        result["decisions_applied"] = applied_decisions
    return result
