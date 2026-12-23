#!/usr/bin/env python3
"""Extract normalized ERes2NetV2 embeddings as a WAV-keyed NPZ using sherpa-onnx or speakerlab."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch


def load_mono_16k(path: Path) -> np.ndarray:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = x[:, 0].copy()
    if int(sr) != 16000:
        g = math.gcd(16000, int(sr))
        mono = resample_poly(mono.astype(np.float64), 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    import numpy as np

    return 1127.0 * np.log(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    import numpy as np

    return 700.0 * (np.exp(mel / 1127.0) - 1.0)


def _kaldi_mel_bank(num_bins: int = 80, n_fft: int = 512, sr: int = 16000, low_freq: float = 20.0) -> np.ndarray:
    import numpy as np

    high_freq = sr / 2.0
    mels = np.linspace(_hz_to_mel(np.array(low_freq)), _hz_to_mel(np.array(high_freq)), num_bins + 2)
    hz = _mel_to_hz(mels)
    fft_freqs = np.linspace(0.0, high_freq, n_fft // 2 + 1)
    fb = np.zeros((num_bins, n_fft // 2 + 1), dtype=np.float32)
    for i in range(num_bins):
        left, center, right = hz[i], hz[i + 1], hz[i + 2]
        up = (fft_freqs - left) / max(center - left, 1e-8)
        down = (right - fft_freqs) / max(right - center, 1e-8)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


def _pure_torch_kaldi_fbank(wav_1d: np.ndarray, mel_fb: np.ndarray, device) -> "torch.Tensor":
    import torch

    sr = 16000
    win_len = 400
    hop_len = 160
    n_fft = 512
    x = torch.from_numpy(wav_1d).to(device=device, dtype=torch.float32)
    if x.numel() < win_len:
        x = torch.nn.functional.pad(x, (0, win_len - x.numel()))
    frames = x.unfold(0, win_len, hop_len)  # (T, 400)
    frames = frames - frames.mean(dim=1, keepdim=True)
    # Pre-emphasis 0.97 per frame (Kaldi default)
    prev = torch.cat([frames[:, :1], frames[:, :-1]], dim=1)
    frames = frames - 0.97 * prev
    # Povey window (Hann^0.85)
    n = torch.arange(win_len, device=device, dtype=torch.float32)
    povey = (0.5 - 0.5 * torch.cos(2.0 * math.pi * n / (win_len - 1))).pow(0.85)
    frames = frames * povey.unsqueeze(0)
    spec = torch.fft.rfft(frames, n=n_fft, dim=1)
    power = spec.real.pow(2) + spec.imag.pow(2)
    fb_t = torch.from_numpy(mel_fb.T).to(device=device, dtype=torch.float32)
    mel_e = torch.clamp(power @ fb_t, min=1e-10)
    fbank = torch.log(mel_e)
    return fbank - fbank.mean(dim=0, keepdim=True)


def run_onnx(wavs: list[Path], onnx_path: Path, threads: int) -> dict[str, np.ndarray]:
    import numpy as np
    import sherpa_onnx

    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(onnx_path),
        num_threads=threads,
        debug=False,
        provider="cpu",
    )
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    embs: dict[str, np.ndarray] = {}
    for i, w in enumerate(wavs, 1):
        audio = load_mono_16k(w)
        stream = extractor.create_stream()
        stream.accept_waveform(16000, audio)
        stream.input_finished()
        if not extractor.is_ready(stream):
            raise ValueError(f"Extractor not ready for {w}")
        vec = np.asarray(extractor.compute(stream), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(vec).all() or norm < 1e-8:
            raise ValueError(f"Invalid embedding for {w}")
        embs[w.name] = vec / norm
        if i % 200 == 0 or i == len(wavs):
            print(f"[voiceprint:onnx] {i}/{len(wavs)}", flush=True)
    return embs


def run_torch(wavs: list[Path], ckpt_path: Path, device_str: str, speakerlab_root: Path | None) -> dict[str, np.ndarray]:
    import torch

    if speakerlab_root is not None:
        sys.path.insert(0, str(speakerlab_root.resolve()))
    from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.50, 0)

    model = ERes2NetV2(feat_dim=80, embedding_size=192, baseWidth=26, scale=2)
    model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu", weights_only=True))
    model = model.eval().to(device)

    use_torchaudio = False
    try:
        import torchaudio  # noqa: F401
        use_torchaudio = True
    except ImportError:
        mel_fb = _kaldi_mel_bank(num_bins=80, n_fft=512, sr=16000)

    embs: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for i, w in enumerate(wavs, 1):
            audio = load_mono_16k(w)
            if use_torchaudio:
                import torchaudio

                wt = torch.from_numpy(audio)[None]
                f = torchaudio.compliance.kaldi.fbank(wt, num_mel_bins=80, sample_frequency=16000, dither=0)
                feat = (f - f.mean(0))[None].to(device)
            else:
                feat = _pure_torch_kaldi_fbank(audio, mel_fb, device)[None]
            z = model(feat)
            if not torch.isfinite(z).all() or z.norm() < 1e-8:
                raise ValueError(f"Invalid embedding for {w}")
            vec = torch.nn.functional.normalize(z, dim=1)[0].cpu().numpy().astype(np.float32)
            embs[w.name] = vec
            if device.type == "cuda" and i % 200 == 0:
                torch.cuda.empty_cache()
            if i % 200 == 0 or i == len(wavs):
                print(f"[voiceprint:torch] {i}/{len(wavs)}", flush=True)
    return embs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clips", nargs="*", type=Path, help="Optional positional WAV paths")
    ap.add_argument("--clips-dir", type=Path, help="Directory containing *.wav")
    ap.add_argument("--list-file", type=Path, help="UTF-8 text file with one WAV path per line")
    ap.add_argument("--output", type=Path, required=True, help="Output .npz path")
    ap.add_argument("--backend", choices=("onnx", "torch"), default="onnx")
    ap.add_argument("--model", type=Path, required=True, help="Local .onnx or .ckpt path")
    ap.add_argument("--speakerlab-root", type=Path, help="Optional trusted parent of the speakerlab package (torch backend)")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    wavs: list[Path] = list(args.clips)
    if args.list_file:
        wavs.extend(Path(l.strip()) for l in args.list_file.read_text(encoding="utf-8-sig").splitlines() if l.strip())
    if args.clips_dir:
        wavs.extend(sorted(args.clips_dir.glob("*.wav")))
    if not wavs:
        ap.error("Provide positional clips, --clips-dir, or --list-file")

    if not args.model.is_file():
        ap.error(f"Missing voiceprint model: {args.model}")
    if len({w.name for w in wavs}) != len(wavs):
        ap.error("Duplicate filenames cannot be used as embedding keys")
    import numpy as np

    t0 = time.perf_counter()
    if args.backend == "onnx":
        embs = run_onnx(wavs, args.model, args.threads)
    else:
        embs = run_torch(wavs, args.model, args.device, args.speakerlab_root)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(args.output), **embs)
    dim = next(iter(embs.values())).shape[0]
    print(f"[DONE] Saved {len(embs)} embeddings (dim={dim}) -> {args.output} ({time.perf_counter()-t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
