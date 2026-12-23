# 新机首选方案 · 本地音频处理与付费 API

适合希望减少部署、提高批量处理速度且接受按量付费的用户。先复用已有配置。新部署从[推荐模板](../local_config.recommended.json)选取当前任务需要的能力，路径设置见[首次配置](setup.md)。只用一个兼容的 `audio` 环境即可完成下表中的脚本处理。基础工具和本地权重见 [README](../README.md#models)。

## 本地部分

| 工作 | 首选实现 |
| --- | --- |
| 运行环境 | 复用 Pymss Studio 的 Python 与 CUDA 包，按需补齐 NumPy、SciPy、SoundFile、librosa 与 FFmpeg 工具 |
| 基础分离 | Pymss 的 `Kim_MelBandRoformer` |
| 歌声精修 | 子 Agent 判定有和声的曲目先用 `bs_roformer_karaoke_frazer_becruily`，全部通过项再用 `dereverb_mel_band_roformer_mono_anvuew` |
| 说话人及重叠检测 | NVIDIA NeMo 系列 Nemotron-3-Diarization。Windows 模板用 Transformers 加载同一权重，Linux / WSL2 可用 NeMo |
| 声纹 | ERes2NetV2 ONNX + sherpa-onnx。语音和歌声分别建库，缺少参考时由多模态子 Agent [试听选片](preprocessing.md#voiceprint-refs) |
| 歌声听辨 | 每包新子 Agent 按[歌声规范](singing.md)判断 S2 去留、和声、切点、S5 质量和歌词疑点，脚本负责处理与校验 |

## 按任务选择一次调用

语音标注只处理满 2 秒的 WAV。语音 B 只走 `audio_review`，同一名听审者一次完成逐字转写与情绪标注。禁止按文字或 ASR 补猜情绪。详见[语音标注](annotation.md)。

- **纯 ASR**（语音 A、SVS 实唱转写）追求批量速度时优先走线上 API，默认用 [Qwen Audio 3.1 ASR Flash](https://help.aliyun.com/zh/model-studio/qwen-audio-3-1-asr-flash)。已在用 Astra 或 Neon 时也可直接转写，省去单独接入 Qwen。实际吞吐取决于并发、配额和片长。
- **情绪打标 + ASR**（语音 B）选 GPT-6.3 Astra、Gemini 4 Neon 或后续更强的原生音频多模态模型。单次听音按先听感描述、强度门控、再落行内标签顺序返回 9 字段扁平 JSON，英文行内标签直接写进 `annotated_text`，脚本派生纯转写。按[语音标注](annotation.md)校验并汇总人工复核清单。
- **直接听音**。在已授权且支持音频输入时，用[独立子 Agent 队列](dispatch.md)执行以上两类任务。主 Agent 只调度和汇总。只需本地纯转写时可用[本地模板](../local_config.example.json)里的 Qwen3-ASR-1.7B。SVC 跳过转写。

语音 A、B 把已有 API 结果作为队列 `--initial` 导入。脚本核对索引，补齐缺失项后生成清单与原音试听页。

## 付费 API 入口

| `--provider` | 默认模型与官方接口 | 环境变量 |
| --- | --- | --- |
| `qwen` | [`qwen-audio-3.1-asr-flash`](https://help.aliyun.com/zh/model-studio/qwen-audio-asr-http-api) · 仅纯 ASR | `DASHSCOPE_API_KEY`、`DASHSCOPE_WORKSPACE_ID`，地域默认 `cn-beijing`，新加坡选 `--region ap-southeast-1` |
| `astra` | [`gpt-6.3-astra` · Responses 音频输入](https://developers.openai.com/api/docs/guides/audio-understanding) | `OPENAI_API_KEY` |
| `neon` | [`gemini-4-neon`](https://docs.cloud.google.com/gemini/platform/models/gemini/4-neon) · [GenerateContent](https://ai.google.dev/api/generate-content) | `GEMINI_API_KEY` |

在 Skill 根目录预览。输入目录只放本批授权范围内的 WAV，脚本读取该层全部 WAV。使用单独的短切片目录，按服务限制检查片长。语音 A 和 B 是不同目标，下列命令按任务选一条。

```powershell
# SVS 纯歌词。--provider 也可选 astra、neon
python adapters/cloud_audio.py --task asr --provider qwen --clips-dir "<BATCH>/cache_16k" --output "<BATCH>/raw_asr.json"

# 语音 A 纯转写。此例复用多模态模型
python adapters/cloud_audio.py --task asr --provider neon --clips-dir "<TTS_BATCH>/cache_16k" --output "<TTS_BATCH>/asr.jsonl"

# 语音 B 联合标注。--provider 也可选 neon
python adapters/cloud_audio.py --task tts --provider astra --clips-dir "<TTS_BATCH>/cache_16k" --output "<TTS_BATCH>/results.jsonl"
```

预览只列出任务、服务、模型、条数和并发。核对本批音频外发范围、付费授权和账号模型可用性后，在选定命令末尾追加 `--send`。只读取对应环境变量，密钥保留在运行环境。每条请求发送重新编码的 16 kHz 单声道 PCM16 WAV，多模态请求附固定指令，原文件名、路径与编号只在本地映射。音频内容本身会发送到所选服务。

默认串行。按配额用 `--workers N` 调节并发，遇 429 退避。成功单条写入输出文件旁的 `.parts/` 目录，中断后用同一命令续跑。已完成且音频、编号、模型与任务参数匹配的结果会复用。服务已接收但本地未收到结果的请求可能重复计费。更换模型只对同接口兼容模型用 `--model`，先用授权的小批次核对结果，切换服务另核对授权范围。
