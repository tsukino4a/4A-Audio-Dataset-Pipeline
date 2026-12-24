"""Persistent work queue for one fresh listening agent per assignment."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import random
import shutil
import sqlite3
import sys
import tempfile
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotation_jobs as jobs
from singing_pipeline import check, check_exact, dump, keyed, load, publish, records, sha256_file, unique, write

SIZES = {"tts": 12, "asr": 20, "singing": 35, "screen": 3}
LIMITS = {"tts": 75, "asr": 180}
PHASES = ("first", "blind", "arbitrate")


def batches(ids, items, size, limit=None):
    """Balance the tail while respecting the hard item cap and soft time budget."""
    remaining = list(ids)
    start = 0
    while start < len(remaining):
        todo = len(remaining) - start
        n = math.ceil(todo / math.ceil(todo / size))
        end, duration = start, 0.
        while end < start + n:
            delta = items[remaining[end]]["seconds"] if limit else 0.
            if end > start and limit and duration + delta > limit:
                break
            duration += delta
            end += 1
        yield remaining[start:end]
        start = end


def enqueue(state, phase, groups):
    state["phase"] = phase
    for ids in groups:
        state["packs"].append(dict(phase=phase, ids=ids, status="pending"))


def imported(path, items, mode, *, tag_lang=None, reviewed=None):
    if not path:
        return {}
    rows = keyed(records(path))
    check(rows.keys() <= items.keys(), "Unexpected IDs in imported results")
    return {cid: jobs.validate(mode, row, items[cid]["seconds"], tag_lang=tag_lang, reviewed=reviewed)
            for cid, row in rows.items()}


def init(args):
    work = args.work.resolve()
    check(not work.exists(), "Choose a new queue directory")
    check(args.slots >= 1 and 0 <= args.rate <= 1 and math.isfinite(args.min_seconds)
          and args.min_seconds >= 0, "Invalid queue settings")
    check(args.mode in ("tts", "asr") or not args.min_seconds, "Duration gate is for speech")
    work.parent.mkdir(parents=True, exist_ok=True)
    # Cache paths are recorded relative to their final location when preparing speech.
    with tempfile.TemporaryDirectory(dir=work.parent) as scratch:
        folder = Path(scratch) / "queue"
        folder.mkdir()
        snapshots, skipped = [], {}
        lyrics_asr = args.mode == "asr" and bool(args.batch)
        if lyrics_asr:
            check(not args.index and not args.probes and not args.min_seconds, "Use --batch alone for SVS ASR")
            items = jobs.singing_items(args.batch.resolve(), snapshots, transcription=True)
        elif args.mode in ("tts", "asr"):
            check(args.index and not args.batch and not args.probes, "Provide speech --index file(s)")
            args.min_seconds = max(jobs.tags.MIN_ANNOTATION_SECONDS, args.min_seconds)
            items = jobs.speech_items(args, folder, snapshots, skipped)
            for item in items.values():
                file = item["audio"][0]
                file["path"] = str(work / Path(file["path"]).relative_to(folder))
        elif args.mode == "singing":
            check(args.batch and not args.index and not args.probes, "Provide --batch for S5")
            items = jobs.singing_items(args.batch.resolve(), snapshots)
        else:
            check(args.probes and not args.batch and not args.index, "Provide S2 --probes manifest")
            items = jobs.screen_items(args.probes.resolve(), folder, snapshots)
            for item in items.values():
                for file in item["audio"]:
                    file["path"] = str(work / Path(file["path"]).relative_to(folder))
        check(items, "No eligible items")
        if args.risk and (lyrics_asr or args.mode in ("screen", "singing")):
            risk_ids = load(args.risk)
            check(isinstance(risk_ids, list) and set(risk_ids) <= items.keys(), "Unknown risk IDs")
            for cid in risk_ids:
                items[cid]["risk"] = True
        aliases = load(args.aliases) if args.aliases else {}
        check(isinstance(aliases, dict) and all(isinstance(v, str) for v in aliases.values()), "Invalid aliases")
        tag_lang = getattr(args, "tag_lang", jobs.tags.DEFAULT_TAG_LANG) if args.mode == "tts" else None
        if tag_lang is not None:
            check(tag_lang in jobs.tags.VALID_TAG_LANGS, f"Invalid tag language: {tag_lang!r}")
        locked = imported(args.locked, items, args.mode, tag_lang=tag_lang, reviewed=True)
        first = imported(args.initial, items, args.mode, tag_lang=tag_lang, reviewed=False)
        check(not first.keys() & locked.keys(), "Initial and locked results overlap")
        ids = [cid for cid in items if cid not in locked]
        groups = list(batches(ids, items, SIZES[args.mode], LIMITS.get(args.mode)))
        # Speech uses a single pass. SVS transcription still follows singing QA.
        single_pass = args.mode in ("tts", "asr") and not lyrics_asr
        state = dict(mode=args.mode, tag_lang=tag_lang, lyrics_asr=lyrics_asr, single_pass=single_pass,
                     calibration=not single_pass and len(groups) > 2,
                     slots=args.slots, seed=args.seed, rate=0 if single_pass else args.rate, items=items,
                     packs=[], first=first, blind={}, arbitrate={}, groups=groups,
                     snapshots=snapshots, skipped=skipped, locked=locked, final={}, aliases=aliases,
                     expanded=0, context=load(args.context) if args.context and args.mode != "tts" else {})
        wave = groups if single_pass else groups[:2]
        enqueue(state, "first", ([i for i in g if i not in first] for g in wave
                                 if any(i not in first for i in g)))
        write(folder / "manifest.jsonl", jobs.lines(dict(id=k, **v) for k, v in items.items()))
        write(folder / "skipped.json", dump(skipped))
        task_cfg = {k: state[k] for k in ("mode", "slots", "single_pass", "seed", "rate", "context")} | {
            "min_seconds": args.min_seconds
        }
        if tag_lang is not None:
            task_cfg["tag_lang"] = tag_lang
        write(folder / "task_config.json", dump(task_cfg))
        advance(state)
        with closing(sqlite3.connect(folder / "queue.sqlite3")) as db, db:
            db.execute("CREATE TABLE queue (id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("INSERT INTO queue VALUES (1, ?)", (encode(state),))
        publish(folder, work)
    return summary(state) | {"durations": jobs.counts(items), "skipped": Counter(skipped.values())}


def audits(state):
    rng = random.Random(state["seed"])
    groups = state["groups"]
    sample = set()
    for group in groups[:2]:
        sample.update(rng.sample(group, min(2, len(group))))
    rest = [cid for group in groups[2:] for cid in group]
    sample.update(rng.sample(rest, math.ceil(len(rest) * state["rate"])))
    state["sample"] = sorted(sample)
    wave = groups[:2] if state["calibration"] else groups
    ids = [cid for group in wave for cid in group if cid not in state["blind"]
           if cid in sample or jobs.risk(state["mode"], state["items"][cid], state["first"][cid])]
    rng.shuffle(ids)
    return ids


def advance(s):
    """Advance only after every assigned ID in the current round has a valid result."""
    while not any(p["status"] in ("pending", "reserved", "running") for p in s["packs"]):
        phase = s["phase"]
        if phase == "complete":
            return
        items = s["items"]
        size = 3 if s["mode"] == "screen" else 15
        if phase == "first":
            if not s["calibration"]:
                check_exact(items, set(s["first"]) | set(s["locked"]))
            if s.get("single_pass"):
                s["final"] = {**s["first"], **s["locked"]}
                s["phase"] = "complete"
                return
            enqueue(s, "blind", batches(audits(s), items, size, 180))
        elif phase == "blind":
            conflicts = [cid for cid, r in s["blind"].items()
                         if jobs.conflict(s["mode"], s["first"][cid], r, s["aliases"])]
            # Audit the rest of any first-pass pack with a failed random check.
            failed = set(conflicts).intersection(s["sample"])
            extra = [cid for group in s["groups"] if failed.intersection(group)
                     for cid in group if cid not in s["blind"]]
            if extra:
                s["expanded"] += len(extra)
                enqueue(s, "blind", batches(extra, items, size, 180))
            else:
                todo = [cid for cid in conflicts if cid not in s["arbitrate"]]
                enqueue(s, "arbitrate", batches(todo, items, min(size, 8), 180))
        elif phase == "arbitrate":
            if s["calibration"]:
                s["calibration"] = False
                enqueue(s, "first", ([cid for cid in group if cid not in s["first"]]
                                    for group in s["groups"][2:] if any(cid not in s["first"] for cid in group)))
                continue
            s["final"] = {**s["first"], **s["arbitrate"], **s["locked"]}
            s["phase"] = "complete"


def summary(s):
    running = [{"pack": p["key"], "worker": p.get("worker")} for p in s["packs"]
               if p["status"] in ("reserved", "running")]
    return dict(mode=s["mode"], phase=s["phase"], single_pass=s.get("single_pass", False),
                calibration=s["calibration"], slots=s["slots"], active=running,
                packs=Counter(p["status"] for p in s["packs"]), total=len(s["items"]),
                locked=len(s["locked"]), accepted={p: len(s[p]) for p in PHASES},
                expanded=s["expanded"])


def materialize(s, pack, work):
    # Workers receive only local aliases and this assignment's files.
    key = uuid.uuid4().hex
    directory = work / "packs" / key
    directory.mkdir(parents=True)
    phase = pack["phase"]
    entries = []
    for n, cid in enumerate(pack["ids"], 1):
        alias = f"c{n:04}"
        item = s["items"][cid]
        if s["mode"] in ("tts", "asr") and not s.get("lyrics_asr"):
            check(item["seconds"] >= jobs.tags.MIN_ANNOTATION_SECONDS,
                  "Clip shorter than 2 seconds")
        entry = dict(id=alias, seconds=round(item["seconds"], 5), audio=[])
        for idx, file in enumerate(item["audio"], 1):
            path = directory / f"{alias}_{idx}.wav"
            shutil.copyfile(jobs.verified(file), path)
            check(sha256_file(path) == file["sha256"], "Cache changed")
            entry["audio"].append(path.name)
        if item.get("valleys"):
            entry["silence_valleys"] = item["valleys"]
        if phase != "blind" and item.get("lyrics"):
            entry["lyrics"] = item["lyrics"]
        if phase == "arbitrate" and s["mode"] != "tts":
            entry["candidates"] = [dict(s[k][cid], id=alias) for k in ("first", "blind")]
            if item.get("lyrics"):
                entry["lyrics"] = item["lyrics"]
        entries.append(entry)
    spec = dict(mode=s["mode"], phase=phase, items=entries, output="results.jsonl")
    if s["mode"] == "tts":
        tag_lang = s.get("tag_lang") or jobs.tags.DEFAULT_TAG_LANG
        spec["tag_lang"] = tag_lang
        spec["emotion_rule"] = jobs.tags.emotion_rule(tag_lang)
        spec["quality_rule"] = jobs.tags.quality_rule(tag_lang)
        spec["output_fields"] = jobs.tags.TTS_FIELDS
    elif phase == "first" and s["context"]:
        spec["context"] = s["context"]
    write(directory / "task.json", dump(spec))
    pack.update(key=key, status="reserved", task_hash=sha256_file(directory / "task.json"))
    return dict(pack=key, phase=phase, count=len(entries), task=str(directory / "task.json"))


def reserve(s, work):
    check(len(summary(s)["active"]) < s["slots"], "All slots occupied")
    for pack in s["packs"]:
        if pack["status"] == "pending":
            return materialize(s, pack, work)
    return summary(s)


def assigned(s, key):
    for pack in s["packs"]:
        if pack.get("key") == key and pack["status"] in ("reserved", "running"):
            return pack
    raise ValueError("Unknown or retired assignment")


def bind(s, key, worker):
    pack = assigned(s, key)
    worker = worker.strip()
    check(pack["status"] == "reserved" and worker, "Not a new assignment")
    check(all(p.get("worker") != worker for p in s["packs"]), "Worker already used; spawn a fresh agent")
    pack.update(worker=worker, status="running")
    return dict(pack=key, status="running")


def submit(s, work, key, *, retry=False):
    pack = assigned(s, key)
    phase = pack["phase"]
    directory = work / "packs" / key
    output = directory / "results.jsonl"
    accepted = {}
    check(retry or pack["status"] == "running", "Bind the new agent ID before acceptance")
    if pack["status"] == "running" and (not retry or output.is_file()):
        aliases = {f"c{i:04}": cid for i, cid in enumerate(pack["ids"], 1)}
        task = directory / "task.json"
        intact = task.is_file() and sha256_file(task) == pack["task_hash"]
        check(retry or intact, "Changed task")
        rows = {}
        duplicates = set()
        content = output.read_text(encoding="utf-8-sig", errors="replace" if retry else "strict") if intact else ""
        for line in content.splitlines():
            if not line.strip() or (retry and "\ufffd" in line):
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique)
                alias = row["id"]
                check(alias in aliases, "Unknown alias")
                if alias in rows:
                    duplicates.add(alias)
                rows[alias] = row
            except (TypeError, ValueError, KeyError):
                if not retry:
                    raise ValueError("Invalid JSONL or unexpected ID") from None
        if not retry:
            check(not duplicates, "Duplicate result IDs")
            check_exact(aliases, rows)
        for alias, row in rows.items():
            if alias in duplicates:
                continue
            cid = aliases[alias]
            try:
                item = s["items"][cid]
                for i, file in enumerate(item["audio"], 1):
                    check(sha256_file(directory / f"{alias}_{i}.wav") == file["sha256"], "Changed audio")
                result = jobs.validate(s["mode"], dict(row, id=cid), item["seconds"],
                                       tag_lang=s.get("tag_lang"), reviewed=True)
                accepted[cid] = result
            except (KeyError, TypeError, ValueError, AttributeError, OSError):
                if not retry:
                    raise ValueError(f"Invalid record {alias}") from None
    check(not accepted.keys() & s[phase].keys(), "Duplicate accepted ID")
    s[phase].update(accepted)
    missing = [cid for cid in pack["ids"] if cid not in accepted]
    pack.update(status="failed" if missing else "validated", accepted=len(accepted))
    if missing:
        s["packs"].append(dict(phase=phase, ids=missing, status="pending"))
    advance(s)
    return dict(pack=key, accepted=len(accepted), requeued=len(missing), phase=s["phase"],
                status=Counter(str(r.get("status", r.get("decision", phase))) for r in accepted.values()))


def encode(state):
    return json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def execute(args):
    if args.command == "init":
        return init(args)
    work = args.work.resolve()
    dbpath = work / "queue.sqlite3"
    check(dbpath.is_file(), "Queue not found")
    with closing(sqlite3.connect(dbpath, timeout=60)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        state = json.loads(db.execute("SELECT data FROM queue WHERE id=1").fetchone()[0])
        if args.command == "status":
            return summary(state)
        if args.command == "next":
            result = reserve(state, work)
        elif args.command == "bind":
            result = bind(state, args.pack, args.worker)
        elif args.command in ("accept", "retry"):
            result = submit(state, work, args.pack, retry=args.command == "retry")
        elif args.command == "export":
            check(state["phase"] == "complete", "Unfinished work")
            target = args.output.resolve()
            check(not target.exists(), "Use a new release directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            decisions = getattr(args, "decisions", None)
            if decisions is not None:
                decisions = decisions.resolve()
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                dest = Path(tmp) / "release"
                report = jobs.export_speech(
                    state,
                    work / "final",
                    dest,
                    decisions=decisions,
                    allow_unreviewed=bool(getattr(args, "allow_unreviewed", False)),
                    starred_only=bool(getattr(args, "starred_only", False)),
                )
                publish(dest, target)
            return report
        elif args.command == "apply-decisions":
            check(state["phase"] == "complete", "Unfinished work")
            check((work / "final").is_dir(), "Finalize the queue before applying review decisions")
            target = args.output.resolve()
            check(not target.exists(), "Use a new directory for merged review output")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                dest = Path(tmp) / "reviewed"
                report = jobs.apply_speech_decisions(state, work / "final", args.decisions.resolve(), dest)
                publish(dest, target)
            return report
        elif args.command == "finalize":
            check(state["phase"] == "complete", "Unfinished work")
            check(not (work / "final").exists(), "Already finalized")
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                dest = Path(tmp) / "final"
                report = jobs.compile_output(state, dest)
                publish(dest, work / "final")
            return report
        db.execute("UPDATE queue SET data=? WHERE id=1", (encode(state),))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "status", "next", "bind", "accept", "retry", "finalize", "apply-decisions", "export"):
        sub = commands.add_parser(name)
        sub.add_argument("--work", type=Path, required=True)
        if name in ("export", "apply-decisions"):
            sub.add_argument("--output", type=Path, required=True)
        if name == "export":
            sub.add_argument("--decisions", type=Path, default=None, help="Batch-checked speech review decisions.json")
            sub.add_argument("--starred-only", action="store_true",
                             help="Export only human-starred authoritative clips (starred=true)")
            sub.add_argument("--allow-unreviewed", action="store_true",
                             help="Allow exporting transcribed-only ASR rows without audio review")
        if name == "apply-decisions":
            sub.add_argument("--decisions", type=Path, required=True, help="Batch-checked speech review decisions.json")
        if name == "init":
            sub.add_argument("--mode", required=True, choices=SIZES)
            sub.add_argument("--slots", required=True, type=int)
            sub.add_argument("--index", type=Path, nargs="+")
            for flag in ("batch", "probes", "context", "risk", "aliases", "locked", "initial"):
                sub.add_argument("--" + flag, type=Path)
            sub.add_argument("--tag-lang", choices=jobs.tags.VALID_TAG_LANGS, default=jobs.tags.DEFAULT_TAG_LANG,
                             help="Locked inline tag language for TTS batch (default: en)")
            sub.add_argument("--min-seconds", type=float, default=0, help="Speech minimum in seconds, fixed floor 2")
            sub.add_argument("--rate", type=float, default=.04, help="Singing audit rate only")
            sub.add_argument("--seed", type=int, default=42)
        if name in ("bind", "accept", "retry"):
            sub.add_argument("--pack", required=True)
        if name == "bind":
            sub.add_argument("--worker", required=True)
    try:
        print(dump(execute(parser.parse_args())))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
