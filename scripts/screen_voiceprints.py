#!/usr/bin/env python3
"""Build a voiceprint bank or screen one completed source folder from precomputed .npz/.npy embeddings.

Unified Voiceprint Input Standard (dimension- and model-agnostic, pure numpy):
  --embeddings <FILE.npz|npy>
    - .npz: archive keyed by clip filename (e.g. "clip_00001.wav") or stem ("clip_00001"), each value a 1D float vector.
    - .npy: 2D float matrix of shape (N, D) with D >= 16, aligned with reference order (--build-bank) or clips_index.json order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path, PureWindowsPath

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    check(arr.ndim == 2 and np.isfinite(arr).all(), "Invalid embedding matrix")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    check(bool((norms > 1e-8).all()), "Zero-norm embedding encountered")
    return arr / norms


def _load_embeddings(path: Path, names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    path = path.resolve()
    check(path.is_file(), f"Embeddings file not found: {path}")
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if names is None:
                keys = sorted(archive.files)
                check(bool(keys), f"Empty .npz archive: {path}")
                rows = [np.asarray(archive[k], dtype=np.float32).reshape(-1) for k in keys]
                return np.stack(rows), keys
            rows = []
            for name in names:
                stem = Path(name).stem
                if name in archive.files:
                    rows.append(np.asarray(archive[name], dtype=np.float32).reshape(-1))
                elif stem in archive.files:
                    rows.append(np.asarray(archive[stem], dtype=np.float32).reshape(-1))
                else:
                    raise KeyError(f"Missing clip embedding in {path}: {name}")
            return np.stack(rows), list(names)

    arr = np.load(path, allow_pickle=False)
    check(arr.ndim == 2, f"Expected 2D embedding matrix in {path}, got shape {arr.shape}")
    resolved_names = list(names) if names is not None else [f"ref_{i + 1:04d}" for i in range(arr.shape[0])]
    check(len(resolved_names) == arr.shape[0], f"Name count ({len(resolved_names)}) != rows ({arr.shape[0]})")
    return arr, resolved_names


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(payload)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.save(tmp, array)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def classify(v, refs, clips, threshold=0.60):
    top_k = min(3, len(refs))
    scores = np.sort(v @ refs.T, axis=1)[:, -top_k:].mean(axis=1)
    check(len(scores) == len(clips) and np.isfinite(scores).all(), "Invalid scores")
    selected = {}
    for i, (clip, score) in enumerate(zip(clips, scores)):
        clip["top3_mean"] = float(score)
        if float(score) < threshold:
            selected[i] = {}
    return selected


def clip_name(c):
    path = PureWindowsPath(c["path"])
    check(path.parent == PureWindowsPath("clips") and path.suffix == ".wav" and ":" not in path.name, path)
    return path.name


def commit(folder, raw, data, selected, meta):
    index = folder / "clips_index.json"
    target = folder / "suspected_other"
    check(not target.is_symlink(), target)
    pairs = []
    i = 0
    for source in data["sources"]:
        keep = []
        for clip in source["clips"]:
            score = selected.get(i)
            i += 1
            if score is None:
                keep.append(clip)
                continue
            src = folder / "clips" / clip_name(clip)
            dst = target / src.name
            check(
                src.is_file()
                and not src.is_symlink()
                and not dst.exists()
                and not dst.is_symlink()
                and not src.with_suffix(".lab").exists()
                and not dst.with_suffix(".lab").exists(),
                src,
            )
            pairs.append((src, dst))
            reason = "suspected_other_speaker"
            source.setdefault("removed_clips", []).append(
                dict(clip, reason=reason, moved_to=str(PureWindowsPath(target.name, src.name)), **score)
            )
            a, b = clip["begin_frame"], clip["end_frame"]
            if "primary_kept_frames" in source:
                source["primary_kept_frames"] -= b - a
            if "removed_from_primary_clips" in source:
                source["removed_from_primary_clips"].append(dict(begin_frame=a, end_frame=b, reason=reason))
        source["clips"] = keep
        if "removed_from_primary_clips" in source:
            source["removed_from_primary_clips"].sort(key=lambda c: c["begin_frame"])
        if "primary_kept_frames" in source:
            check(
                sum(c["end_frame"] - c["begin_frame"] for c in keep) == source["primary_kept_frames"],
                "Frame accounting mismatch",
            )
    data["voiceprint_screening"] = meta
    done = []
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        tmp = Path(f.name)
        f.write(json.dumps(data, ensure_ascii=False, indent=2).encode())
    try:
        if pairs:
            target.mkdir(exist_ok=True)
        check(index.read_bytes() == raw, "Index changed")
        for src, dst in pairs:
            check(not dst.exists() and not dst.is_symlink(), dst)
            src.rename(dst)
            done.append((src, dst))
        check(index.read_bytes() == raw, "Index changed")
        tmp.replace(index)
    except BaseException:
        for src, dst in reversed(done):
            check(not src.exists(), src)
            dst.rename(src)
        raise
    finally:
        tmp.unlink(missing_ok=True)


def _build_bank(args: argparse.Namespace) -> None:
    bank_dir = args.bank.resolve()
    emb_path = bank_dir / "embeddings.npy"
    cfg_path = bank_dir / "config.json"
    refs_path = bank_dir / "references.json"
    if emb_path.exists() and not args.overwrite:
        raise ValueError(f"Voiceprint bank already exists at {bank_dir}; pass --overwrite to rebuild")

    explicit_names = None
    if args.names:
        explicit_names = json.loads(args.names.resolve().read_text(encoding="utf-8-sig"))
        check(isinstance(explicit_names, list) and all(isinstance(x, str) and x for x in explicit_names), "Invalid --names JSON list")

    raw_vectors, ref_names = _load_embeddings(args.embeddings, explicit_names)
    vectors = _l2_normalize(raw_vectors)
    check(
        vectors.ndim == 2 and vectors.shape[0] >= 3 and vectors.shape[1] >= 16,
        f"Need >=3 reference embeddings with dim >=16, got {vectors.shape}",
    )

    sim = vectors @ vectors.T
    triu = sim[np.triu_indices(vectors.shape[0], k=1)]
    min_cos = float(triu.min())
    mean_cos = float(triu.mean())

    cfg_out = {
        "model": args.model_name or "external",
        "embedding_dim": int(vectors.shape[1]),
        "references": int(vectors.shape[0]),
        "min_pairwise_cosine": round(min_cos, 4),
        "mean_pairwise_cosine": round(mean_cos, 4),
        "low_similarity_warning": bool(min_cos < 0.45),
    }
    refs_out = [{"index": i, "name": name} for i, name in enumerate(ref_names)]

    _atomic_write_npy(emb_path, vectors.astype(np.float32, copy=False))
    _atomic_write_bytes(cfg_path, json.dumps(cfg_out, ensure_ascii=False, indent=2).encode("utf-8"))
    _atomic_write_bytes(refs_path, json.dumps(refs_out, ensure_ascii=False, indent=2).encode("utf-8"))

    print(json.dumps({"bank_dir": str(bank_dir), "bank_sha256": digest(emb_path), **cfg_out}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=None, help="Completed source folder to screen (omit with --build-bank)")
    parser.add_argument("--bank", type=Path, required=True, help="Voiceprint bank directory (embeddings.npy + config.json)")
    parser.add_argument(
        "--embeddings",
        "--embeddings-npy",
        dest="embeddings",
        type=Path,
        required=True,
        help="Precomputed .npz (keyed by filename/stem) or (N, D) .npy embeddings from any voiceprint model",
    )
    parser.add_argument("--build-bank", action="store_true", help="Build voiceprint bank at --bank from --embeddings (need >=3 refs)")
    parser.add_argument("--names", type=Path, default=None, help="Optional JSON list of reference names for --build-bank")
    parser.add_argument("--model-name", type=str, default=None, help="Model label saved in bank config.json")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing bank when using --build-bank")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    if args.build_bank:
        check(args.folder is None, "Do not pass positional folder when using --build-bank")
        _build_bank(args)
        return

    check(args.folder is not None, "Positional folder is required unless --build-bank is specified")
    check(-1 <= args.threshold <= 1, "Invalid cosine threshold")

    folder = args.folder.resolve()
    raw = (folder / "clips_index.json").read_bytes()
    data = json.loads(raw)
    clips = [c for s in data["sources"] for c in s["clips"]]
    names = [clip_name(c) for c in clips]
    check(
        not (folder / "clips").is_symlink()
        and len(set(names)) == len(names)
        and set(names) == {f.name for f in (folder / "clips").glob("*.wav")},
        "Index differs from clips",
    )

    bank = args.bank / "embeddings.npy"
    cfg = json.loads((args.bank / "config.json").read_bytes())
    key = digest(bank)
    previous = data.get("voiceprint_screening")
    if previous and not previous.get("invalidated"):
        check(previous.get("bank_sha256", key) == key, "Different bank: review previous screening first")
        check(
            previous.get("top3_mean_lt") == args.threshold,
            "Previous screening used different rules; preserve and rebuild before changing rules",
        )
        print("Already screened; unchanged")
        return
    check(
        not any((folder / "clips").glob("*.lab")) and not data.get("settings", {}).get("recover_quiet"),
        "Only use on unlabelled default cuts",
    )
    if not clips:
        print("No clips to screen")
        return

    refs = np.load(bank, allow_pickle=False)
    check(refs.ndim == 2 and len(refs) >= 3, "Invalid reference bank shape (need >=3 references)")
    expected_dim = int(cfg.get("embedding_dim", refs.shape[1]))
    check(
        expected_dim >= 16 and refs.shape[1] == expected_dim and np.allclose(np.linalg.norm(refs, axis=1), 1, atol=1e-3),
        f"Invalid reference bank: expected normalized (*, {expected_dim}), got {refs.shape}",
    )

    raw_vectors, _ = _load_embeddings(args.embeddings, names)
    vectors = _l2_normalize(raw_vectors)
    check(
        vectors.shape == (len(names), expected_dim),
        f"Embedding dimension mismatch: expected ({len(names)}, {expected_dim}), got {vectors.shape}",
    )

    selected = classify(vectors, refs, clips, args.threshold)
    model_name = cfg.get("model") or args.model_name or "external"
    data["voiceprint_scores"] = dict(
        model=model_name,
        embedding_dim=expected_dim,
        bank_sha256=key,
        references=len(refs),
        metric="top3_mean_cosine",
        threshold=args.threshold,
    )
    meta = dict(data["voiceprint_scores"], top3_mean_lt=args.threshold, verified=False)
    print("Apply" if args.apply else "Preview", len(selected), "/", len(names))
    if args.apply:
        commit(folder, raw, data, selected, meta)


if __name__ == "__main__":
    main()
