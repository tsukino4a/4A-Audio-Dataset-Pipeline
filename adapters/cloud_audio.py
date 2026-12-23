"""Preview or submit a directory of WAV clips for ASR or joint TTS annotation."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import http.client
import io
from itertools import islice
import json
from math import gcd
import os
from pathlib import Path
import re
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from converge_tags import (
    DEFAULT_TAG_LANG,
    VALID_TAG_LANGS,
    eligible_wavs,
    emotion_rule,
    flat_annotation,
    joint_prompt,
    quality_rule,
)
from audio_preparation import sha256_file

PROVIDERS = {
    "qwen": ("qwen-audio-3.1-asr-flash", "DASHSCOPE_API_KEY"),
    "astra": ("gpt-6.3-astra", "OPENAI_API_KEY"),
    "neon": ("gemini-4-neon", "GEMINI_API_KEY"),
}


def system_prompt(task, tag_lang=DEFAULT_TAG_LANG):
    if task == "asr":
        return ('逐字转写音频中实际说出或唱出的内容，保留原语种、口误和重复。'
                '只返回 JSON 对象 {"asr":"纯文本"}。无字音时返回空字符串。')
    prompt = joint_prompt(tag_lang)
    if emotion_rule(tag_lang) not in prompt or quality_rule(tag_lang) not in prompt:
        raise ValueError("Incomplete annotation instructions")
    return prompt.strip() + '\n当前切片 ID 固定为 clip。'


def encode(path):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Empty or invalid audio")
    if len(samples) < rate * 2:
        raise ValueError("Input shorter than 2 seconds")
    mono = samples.mean(axis=1)
    if rate != 16000:
        factor = gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // factor, rate // factor)
    buf = io.BytesIO()
    sf.write(buf, mono, 16000, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def tts_response_schema():
    return {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "STRING"},
            "description": {"type": "STRING"},
            "intensity": {"type": "STRING", "enum": ["none", "mild", "clear", "strong"]},
            "annotated_text": {"type": "STRING"},
            "status": {"type": "STRING", "enum": ["keep", "review", "singing", "drop"]},
            "speaker": {"type": "STRING", "enum": ["target", "mixed", "other", "uncertain"]},
            "cut": {"type": "STRING", "enum": ["clean", "head", "tail", "both", "uncertain"]},
            "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
            "note": {"type": "STRING"},
        },
        "required": ["id", "description", "intensity", "annotated_text", "status", "speaker", "cut", "confidence", "note"],
        "propertyOrdering": ["id", "description", "intensity", "annotated_text", "status", "speaker", "cut", "confidence", "note"],
    }


def request_parts(args, audio, prompt, token):
    headers = {"Content-Type": "application/json"}
    uri = "data:audio/wav;base64," + audio
    if args.provider == "neon":
        host = "generativelanguage.googleapis.com"
        path = f"/v1beta/models/{args.model}:generateContent"
        headers["x-goog-api-key"] = token
        gen_cfg = {"responseMimeType": "application/json"}
        if getattr(args, "task", None) == "tts":
            gen_cfg["responseSchema"] = tts_response_schema()
        body = {
            "systemInstruction": {"parts": [{"text": prompt}]},
            "contents": [{"role": "user", "parts": [
                {"text": "切片ID：clip"}, {"inlineData": {"mimeType": "audio/wav", "data": audio}}]}],
            "generationConfig": gen_cfg,
        }
    else:
        headers["Authorization"] = "Bearer " + token
        if args.provider == "qwen":
            ws = os.environ.get("DASHSCOPE_WORKSPACE_ID", "")
            if not re.fullmatch("[a-zA-Z0-9-]+", ws):
                raise ValueError("Set DASHSCOPE_WORKSPACE_ID")
            host = f"{ws}.{args.region}.maas.aliyuncs.com"
            path = "/api/v1/services/aigc/multimodal-generation/generation"
            body = {"model": args.model, "parameters": {"format": "wav", "sample_rate": "16000"},
                    "input": {"messages": [{"role": "user", "content": [
                        {"type": "input_audio", "input_audio": {"data": uri}}]}]}}
        else:
            host = "api.openai.com"
            path = "/v1/responses"
            body = {"model": args.model, "store": False, "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt}, {"type": "input_audio", "audio_url": uri}]}]}
    return host, path, headers, body


def send(parts):
    host, path, headers, body = parts
    data = json.dumps(body, ensure_ascii=False).encode("utf8")
    for attempt in range(4):
        conn = http.client.HTTPSConnection(host, timeout=180)
        try:
            conn.request("POST", path, body=data, headers=headers)
            response = conn.getresponse()
            payload = response.read()
            if response.status == 200:
                return json.loads(payload)
            if response.status != 429 or attempt == 3:
                raise RuntimeError(f"HTTP {response.status}")
            delay = response.getheader("Retry-After", "")
        finally:
            conn.close()
        time.sleep(int(delay) if delay.isdigit() else 2 ** (attempt + 1))


def parse(provider, task, data, cid, tag_lang=DEFAULT_TAG_LANG):
    if provider == "qwen":
        out = data["output"]
        sentences = out["sentences"] if "sentences" in out else [out["sentence"]]
        if any(s.get("sentence_end") is False for s in sentences):
            raise ValueError("Incomplete ASR response")
        result = {"asr": "".join(s["text"] for s in sentences)}
    else:
        if provider == "astra":
            if data.get("status") != "completed":
                raise ValueError("Incomplete response")
            text = "".join(part["text"] for msg in data["output"] if msg["type"] == "message"
                           for part in msg["content"] if part["type"] == "output_text")
        else:
            candidate = data["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise ValueError("Incomplete response")
            text = "".join(p["text"] for p in candidate["content"]["parts"]
                           if "text" in p and not p.get("thought"))
        result = json.loads(text)
    if task == "asr":
        if not isinstance(result["asr"], str):
            raise ValueError("Expected transcript string")
        text = result["asr"].strip()
        return {"id": cid, "asr": text}
    result = flat_annotation(result, tag_lang=tag_lang)
    result["id"] = cid
    return result


def run(args):
    if args.task == "tts" and (args.provider == "qwen" or args.output.suffix != ".jsonl"):
        raise ValueError("tts requires astra/neon and JSONL output")
    if args.output.suffix not in {".json", ".jsonl"} or args.workers < 1:
        raise ValueError("Choose .json or .jsonl output and positive workers")
    tag_lang = getattr(args, "tag_lang", DEFAULT_TAG_LANG)
    if tag_lang not in VALID_TAG_LANGS:
        raise ValueError(f"Unsupported tag_lang: {tag_lang!r}")
    model, env = PROVIDERS[args.provider]
    args.model = args.model or model
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", args.model):
        raise ValueError("Invalid model ID")
    prompt = system_prompt(args.task, tag_lang=tag_lang) if args.provider != "qwen" else ""
    clips = sorted(p for p in args.clips_dir.iterdir() if p.suffix.lower() == ".wav" and p.is_file())
    if not clips or any(p.is_symlink() for p in clips):
        raise ValueError("Provide a nonempty batch of regular WAV files")
    if len({p.stem.casefold() for p in clips}) != len(clips):
        raise ValueError("Duplicate clip IDs")
    clips = eligible_wavs(clips)
    if args.output.exists():
        raise ValueError("Output already exists; choose another output file")
    checkpoint = args.output.with_name(args.output.name + ".parts")
    print(f"{args.task} | {args.provider} | {args.model} | {len(clips)} files | workers={args.workers}")
    if not args.send:
        print("Preview only. No audio sent.")
        return
    token = os.environ.get(env)
    if not token:
        raise ValueError(f"Set {env}")
    checkpoint.mkdir(parents=True, exist_ok=True)
    context = [args.task, args.provider, args.model, args.region, tag_lang, prompt]
    if args.provider == "qwen":
        context.append(os.environ.get("DASHSCOPE_WORKSPACE_ID"))
    fingerprint = hashlib.sha256(json.dumps(context).encode()).hexdigest()

    def process(path):
        cid = path.stem
        sha = sha256_file(path)
        key = hashlib.sha256((fingerprint + sha + cid).encode()).hexdigest()
        part = checkpoint / (key + ".json")
        if part.is_file():
            cached = json.loads(part.read_bytes())
            if args.task == "asr":
                return {"id": cid, "asr": cached["asr"]}
            return cached
        audio = encode(path)
        if sha256_file(path) != sha:
            raise ValueError("Clip changed before submission")
        response = send(request_parts(args, audio, prompt, token))
        row = parse(args.provider, args.task, response, cid, tag_lang=tag_lang)
        with tempfile.NamedTemporaryFile(dir=checkpoint, delete=False) as tmp:
            tmp.write(json.dumps(row, ensure_ascii=False).encode("utf8"))
        Path(tmp.name).replace(part)
        return row

    # Limit outstanding requests to the authorized concurrency, including on errors.
    results = {}
    todo = iter(clips)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(process, p) for p in islice(todo, args.workers)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                row = future.result()
                results[row["id"]] = row
            for _ in done:
                path = next(todo, None)
                if path is not None:
                    pending.add(pool.submit(process, path))
    rows = [results[p.stem] for p in clips]
    if args.output.suffix == ".jsonl":
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    else:
        text = json.dumps({r["id"]: r["asr"] for r in rows}, ensure_ascii=False)
    with args.output.open("x", encoding="utf8") as out:
        out.write(text)
    print(f"Completed {len(rows)} items")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["asr", "tts"], required=True)
    p.add_argument("--provider", choices=PROVIDERS, required=True)
    p.add_argument("--model", help="Compatible model ID override")
    p.add_argument("--tag-lang", choices=VALID_TAG_LANGS, default=DEFAULT_TAG_LANG,
                   help="Inline tag language for tts task (default: en)")
    p.add_argument("--region", choices=["cn-beijing", "ap-southeast-1"], default="cn-beijing")
    p.add_argument("--clips-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--send", action="store_true", help="Send this batch of WAV audio to the selected paid provider")
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, KeyError, TypeError, AttributeError, OSError, IndexError, RuntimeError, http.client.HTTPException) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
