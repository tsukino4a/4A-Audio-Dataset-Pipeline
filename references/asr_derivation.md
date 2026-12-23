# 从已洗好的真人 TTS 数据集派生抗噪 ASR 训练集（轻量后置指南）

使用已校对的真人录音和对应文本（`datasets/tts/wavs/*.wav` 与同名 `.lab`）。Agent 根据训练目标编排 `plan.jsonl`，`derive_asr_dataset.py` 合成 `16 kHz mono PCM16` 干净和带噪样本，输出到 `<PROJECT>/datasets/asr/`。

---

## 一、Agent 编排 `plan.jsonl` 前的 4 项判断基准

在生成 `plan.jsonl` 前，Agent 先盘点现有 TTS 切片的时长分布、素材分组与用户目标 ASR 模型，自主决定数据配比：

1. **按目标 ASR 架构决定是否补 `15–28 s` 长样本**：
   - **按短片训练的离线或流式模型**：直接使用 TTS 现有的 `3–15 s` 短片（`kind="clip"`）。
   - **固定 30 秒窗的模型微调**：抽约 **20%–30%** 样本生成 `15–28 s` 多句长音频，防止微调后长语音提前吐 `<|endoftext|>` 截断。优先按 `clips_index.json` 与 `_exclusions.json` 找同一允许区间内相邻的 2–4 条 `keep` 句，用 **`kind="span"` 回母版/原音轨无损连段截取**（连中间呼吸与底噪天然连续）；若无母版则用 **`kind="concat"`** 带淡入淡出拼接。
2. **灵活筹备噪声源**：
   - **独立背景音**可选环境噪声、背景音乐或非目标说话人的语音（若做定向本人抗串音 ASR 且背景含人声，先用声纹筛除与目标人余弦相似度 `≥ 0.26` 的近似声线）。
   - **分离残差**可在完成人声分离后用 `extract-bg` 计算 `原音轨 - 人声母版`，得到同源背景残差，使用前检查残留人声：
     ```powershell
     & "<AUDIO_PYTHON>" "<SKILL>/scripts/derive_asr_dataset.py" extract-bg --raw "<PROJECT>/RAW/<group>/<stem>.m4a" --vocal "<PROJECT>/preprocessed/<group>/<stem>_vocal.wav" --output "<PROJECT>/work/asr_build/bg_residuals/<stem>_bg.wav"
     ```
3. **干净与带噪配比参考**：
   - **常规领域 / 抗噪 ASR**：约 `50%–70%` 干净片 + `30%–50%` 温和正信噪比混音（`snr_db: +3 ~ +15`）。
   - **定向本人强抗串音 ASR（如桌面外放抗干扰）**：除干净片外，按轻度（`+6 ~ +11 dB`）、中度（`+0.5 ~ +5 dB`）、重度/负信噪比（`-8.5 ~ -0.5 dB`，约半数设 `"phone_bandpass": true` 模拟 `320–6200 Hz` 手机/音箱外放并加 `bg_pad_ms: 150~250` 前后背景留白）混入干扰，并配 `5%–8%` 纯背景空文本负样本（`kind="pure_bg"`, `text=""`）抑制停顿幻觉。
   - 若手头有未过分离器的真实带噪目标语音，GT **严格只保留目标人实说词**。
4. **零泄漏划分与文本规范**：
   - 严格按素材组标识 `source_id`（即 `<短名称>_<6位hash>`）整组切分 `train` 与 `eval`（建议 `9:1`），脚本内置跨集 `source_id` 泄漏拦截。
   - 脚本剥离 `.lab` 中的 `[happy]`、`[inhale]` 等标签，保留完整逐字稿、原标点和中英混输。

---

## 二、`plan.jsonl` 格式示例与执行命令

Agent 评估完数据平衡后写出 `plan.jsonl`（每行一条样本，支持以下 4 种 `kind`；`lab`/`labs` 会自动去 `[tag]`，也可直接传 `text`；额外元数据如 `hotword_context`、`sample_weight` 原样透传）：

```jsonl
{"id": "asr_00001", "split": "train", "source_id": "多段素材_a1b2c3", "kind": "clip", "wav": ".../datasets/tts/wavs/多段素材_a1b2c3_p01_00001.wav", "lab": ".../datasets/tts/wavs/多段素材_a1b2c3_p01_00001.lab"}
{"id": "asr_00002", "split": "train", "source_id": "多段素材_a1b2c3", "kind": "span", "master_wav": ".../preprocessed/多段素材_a1b2c3/多段素材_a1b2c3_p01_vocal.wav", "begin_frame": 441000, "end_frame": 1323000, "labs": [".../datasets/tts/wavs/00012.lab", ".../datasets/tts/wavs/00013.lab"], "noise_wav": ".../work/asr_build/bg_residuals/多段素材_a1b2c3_p01_bg.wav", "snr_db": 5.0, "phone_bandpass": true, "bg_pad_ms": 150}
{"id": "asr_00003", "split": "train", "source_id": "多段素材_a1b2c3", "kind": "concat", "wavs": [".../datasets/tts/wavs/00020.wav", ".../datasets/tts/wavs/00021.wav"], "labs": [".../datasets/tts/wavs/00020.lab", ".../datasets/tts/wavs/00021.lab"], "gap_ms": 450, "noise_wav": ".../work/asr_build/bg_residuals/bg.wav", "snr_db": -2.5}
{"id": "asr_bg_01", "split": "train", "kind": "pure_bg", "noise_wav": ".../work/asr_build/bg_residuals/bg.wav", "duration_sec": 5.2, "text": ""}
```

执行合成，将噪声底与 `plan.jsonl` 留在 `work/asr_build/`，成品写入 `datasets/asr/`。

```powershell
& "<AUDIO_PYTHON>" "<SKILL>/scripts/derive_asr_dataset.py" build --plan "<PROJECT>/work/asr_build/plan.jsonl" --output-dir "<PROJECT>/datasets/asr" --write-labs
```

产出：`wavs/*.wav`（`16 kHz mono PCM16`，基于 20 ms 有声段局部 RMS 精确控信噪比与联合防削波）、可选 `wavs/*.lab`、`train.jsonl`、`eval.jsonl` 与 `summary.json`。
