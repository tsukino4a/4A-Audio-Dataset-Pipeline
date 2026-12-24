# 中间文件清理建议与留存规范

本流程涉及整场无损人声分离、多份 16 kHz 听审缓存与多版本成品导出，过程目录极易占满数十 GB 空间。遵循**默认不自动删除、仅在阶段收口时轻量提醒、获用户明确同意后再执行、删前删后做校验**四条原则。

## 一、触发时机（不打扰原则）

- **绝不默认清理**，也不在流水线中途频繁打断。
- 仅在以下 **3 个自然收口节点** 附带 1–2 句提示（给出实测可释放体积，待用户决定是否清理）：
  1. **预处理收口**：母版已导入 `preprocessed/<素材>/*_vocal.wav` 且切片完成时，提醒人声分离整场中间副本可回收；
  2. **打标 / 质检汇总收口**：队列 `finalize` 完成并生成 `final/review.html` 后，提醒 `cache_16k/` 与 `packs/` 临时缓存可回收；
  3. **交付收口**（或用户主动要求腾空间时）：列出上述未清项与可重导的旧版 `datasets/`，按用户勾选范围清理。

## 二、三档分类清单

| 档位 | 涉及路径与内容 | 处置原则 |
| --- | --- | --- |
| **红线区**（严禁主动提议删除） | `RAW/`（只读原素材）、`preprocessed/`（44.1 kHz 母版与候选切片池）、`voiceprints/`（声纹参考库）；正式复核资产（`review.html`、`decisions.json`、`results.jsonl`、`*.csv`、`summary.json`、`queue.sqlite3`、`task_config.json`、`prototypes.json`、根目录 `启动*.bat`）；无复核台来源或内含模型权重 `weights/` 的成品目录 | 默认永久保留；除非用户亲自点名删除 |
| **绿灯区**（阶段完成后 100% 安全） | ① 人声分离整场中间副本：`work/separated/`、`work/sep_vocals/`、`work/separation/`、`work/diagnostics/separated/`<br>② 已汇总批次的临时缓存与分包：`work/tts_annotation/**/cache_16k/`、`packs/`，`work/singing_qa/**/cache_16k/`、`packs/`，`work/numba_cache/`、`work/diagnostics/numba/`<br>③ 根目录与 `RAW/` 内文件完全重复的散落原音视频 | 可在收口节点报出体积询问，用户同意后即可安全删除 |
| **黄灯区**（仅大清理时列出并说明代价） | ① 已被新版取代、且复核库 + `preprocessed/` 随时可重导的旧版 `datasets/` 目录<br>② 调参试验切片与旧备份（如 `work/diagnostics/` 切分阈值对比切片、临时试听包、`backups/`）<br>③ 轻量留痕（`work/diarization/*.json`、`work/voiceprint*/` 候选、几 MB 级审计日志，默认建议保留以便溯源） | 仅在用户主动清理空间时列出，并逐项说明依赖与影响 |

> **关键防坑**：清理 `work/tts_annotation/` 临时缓存时，**只删 `cache_16k/` 和 `packs/`，必须保留 `queue.sqlite3`、`final/` 与 `task_config.json`**。`queue.sqlite3` 仅几百 KB，但它是后续执行 `annotation_queue.py export --decisions` 与 `apply-decisions` 的必需依赖。

## 三、删前校验与删后回归

1. **先报清单、再等确认**：列出每个待删目录的具体路径、实测体积与删除理由；只删用户明确同意的范围，不夹带未确认目录。
2. **删前强制前置校验**：
   - 删人声分离副本前：确认对应素材的 `preprocessed/<素材>/*_vocal.wav`（或歌声 `*_singing_clean.wav`）已存在且非空；
   - 删 `cache_16k/` 与 `packs/` 前：确认对应队列已 `complete`（无需再 `retry`），且 `final/review.html`、`final/results.jsonl` 完整存在；
   - 删根目录重复原文件前：校验 `RAW/` 内存在字节大小与哈希一致的副本；
   - 删旧版 `datasets/` 前：检查 `review.html`、`work/prototypes*/candidates.json`、`prototypes.json` 与根目录 `.bat` 是否仍引用该目录，若有则先重定向到 `preprocessed/`（或复核库目录）后再删。
3. **删后必做回归校验**：
   - 涉及 `work/` 或 `datasets/` 清理后，调用 `review_server._prepare_served_html()` 核验现存所有主复核台 `review.html` 的音频路径命中率为 **100%**；
   - 若项目含原型挑选台，核验其 `candidates.json` / `prototypes.json` 引用的 WAV 路径全部有效，确保复核台、原型挑选与随时重导零受损。
