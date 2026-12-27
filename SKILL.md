---
name: 4A-Audio-Dataset-Pipeline
description: "仅在用户点名 4A-Audio-Dataset-Pipeline 或输入 $4A-Audio-Dataset-Pipeline 时使用。整理语音与歌声数据集，按自然停顿切片，筛查说话人，完成 TTS 转写与情绪打标、ASR 数据派生、SVC 声学质检或 SVS 纯歌词预筛与交付。"
---

# 语音与歌声数据集流水线

> **⚠️ 重要提示（暂不推荐执行语音情绪打标与旧版纯化）**
>
> 当前版本中**第 7 步语音 B 固定词表情绪打标**以及**第 8 步同桶纯化 / `refinement.md`**已实测存在明显局限：固定全局词表容易把同一角色的不同声音气质混入同一标签桶，直接全量盲标并纯化往往会消耗大量多模态 Token 却难以产出声学高度统一的情绪训练集（还容易因剥标污染普通说话池）。
>
> **现已验证出更合理的替代路径**（基于声学特征自动发现角色专属表达簇、按角色定制自然语言标签与三区隔离），后续将随新版本更新上线。
>
> - **建议做法**：语音**第 1–6 步预处理（整理、抽轨、分离母版、多人筛查、切片、声纹）**、**语音档位 A 纯转写**、**ASR 派生**与**歌声（SVC / SVS）全流程**均不受影响，可放心使用；**准备做情绪控制 TTS 打标与纯化的用户建议暂停等待后续更新**，避免白耗 Token。
> - **Agent 执行提醒**：若用户点名运行语音 B 情绪打标或同桶纯化，动手消耗多模态 Token 前**必须先转告上述提示并取得用户明确确认**。

按用户指定的目标、阶段和素材范围执行。对话、工单和报告中用“语音素材”或“歌声素材”、匿名编号及必要的声学特征描述输入。保留本地清单中的文件映射和逐字转写正文。先盘点现有素材、配置和产物，复用已确认的信息。只在缺失信息影响下一步时集中询问。模型推理和音频外发分别按已有授权范围执行，启动打标或质检子 Agent 前确认尚未给出的并发数。

## 语音标注硬规则

- **满 2 秒才标注**。语音 A、B 在入包、推理和外发前按帧数过滤。恰好 2 秒保留，原始短切片保留在候选池。标注后物理拆出的子段也须满 2 秒。
- **情绪综合实听韵律判断，禁止脱离声音凭文字、ASR 或语境脑补情绪。** 综合音高起伏、重音能量、语速张力与音质变化（放软、笑腔、哭腔、破音等）判断，先写听感描述与强度门控（`none|mild|clear|strong`）再落行内标签。平淡叙述或仅轻微口语起伏且无声音事件时留空，`reading` 仅用于实听带明显照读/念读腔节奏的片段（可单独标，也可与真实情绪正常叠标，严禁凭台词像剧情/弹幕脑补），禁止标 `[calm]` 或普通换气。
- **语音 B 是单次联合标注**。由同一名子 Agent 或同一次多模态请求直接听原音，按先听感描述、强度门控、再落行内标签的顺序返回 [9 字段扁平 JSON](references/annotation.md#flat-tts)，逐字稿和行内标签直接写在 `annotated_text`（默认英文 32 词表，需中文标签时建队显式传 `--tag-lang zh` 按批次锁定，严禁同批混用），脚本去掉标签得到纯文本。标注工单的输入仅含匿名音频、静音谷及规则。独立 `asr` 用于语音 A 和 SVS 实唱转写；仅跑纯转写未听审的语音 A 项会标记为未听审，导出前须经人工复核 `--decisions` 或显式确认 `--allow-unreviewed`。
- **语音去留在标注时一并判断**。确认切头、切尾、混入他人说话或背景人声（含游戏 NPC 配音、视频原声人声，即使音量偏小也算 `mixed`）、明显回声或重混响（含回声特效）、清晰背景音乐或游戏音效、非目标说话人、严重底噪或分离伪影直接 `drop`（正常捏嗓搞怪、破音、大喊不视为异常）。只有确实无法判断转写或可用性才标 `review`。情绪听不准时留空，合格干声仍可 `keep`。

## 多 Agent 派工规则

- **主 Agent 只负责调度和汇总**。语音打标、歌声筛曲和质检统一按[工单调度](references/dispatch.md)执行。用 `scripts/annotation_queue.py` 建队列、验收、重排失败项和汇总。主会话只看计数、状态与路径，不加载音频、完整标注或逐条日志。
- **每包创建全新的隔离子 Agent，完成即结束**。每次 `spawn_agent` 使用 `fork_turns="none"` 和唯一任务名。标注、失败补包及歌声质检各阶段都遵守同一规则。禁止向已完成的 Agent 追加新包。并发数只限制同时在途的数量。
- 由主控执行 `next → 创建新实例 → bind → accept`，失败用 `retry` 只重排未通过项，恢复时先读 `status`。语音 A、B 单次标注，API 已完成的结果直接导入。验收完成后汇总[人工复核清单](references/annotation.md#manual-review)和原音试听页。

## 执行前

1. 仅点名技能时，先了解要处理的素材和目标。已知语音或歌声类型时先做对应的共用步骤，到分流时再确认缺少的训练目标。按任务读取对应的专项规范。已有中间文件时先核对输入文件、时间轴、参数与格式，符合要求就复用。切换声纹模型或后端前确认向量空间一致，否则重建参考库并重提候选向量。
2. `scripts/` 负责音频处理与校验，`adapters/` 提供本地模型和付费 API 入口。优先沿用本机 `local_config.json` 中的实现和参数。配置由 Agent 读取，`script` 相对路径以 Skill 根目录为基准。按 `core.env` 或能力项的 `env` 选择解释器。
3. 首次部署、配置缺失或当前阶段缺少工具时，按[首次配置与检查](references/setup.md)盘点并补齐所需能力。新机追求省事和自动化时，首推[本地处理 + 付费 API](references/automation.md)。仅做基础处理可直接使用已有 Python 环境。
4. 仅在需要部署、替换或排错时查阅 README 中的[基础环境](README.md#base)、[任务依赖](README.md#matrix)、[模型与下载](README.md#models)、[环境复用](README.md#reuse)、[中间文件](README.md#formats)、[本地配置](README.md#config)和[检查步骤](README.md#checks)。

## 语音流程

第 1–6 步按[预处理规范](references/preprocessing.md)执行，第 7–8 步按[标注与交付规范](references/annotation.md)执行。下表列出 `scripts/` 下的入口。

| 步骤 | 执行要点 |
| --- | --- |
| 1. 整理 | 用 `prepare_sources.py compact` 预览后 `--apply`。默认复制新素材，校验哈希，维护每组素材的 `source.json`。 |
| 2. 抽轨 | 用 `prepare_sources.py extract` 获取完整音轨，保留原始信号和完整时间轴。 |
| 3. 母版 | 用 `separation` 获取干声，或对干净原音用 `--clean-raw`。用 `prepare_sources.py import-vocals` 建立等长 44.1 kHz 单声道 FLOAT 母版。 |
| 4. 多人筛查 | 把母版的 `diarization` 日志交给 `speaker_exclusions.py` 生成排除区间。仅确认无外人与重叠时，才可在第 5 步指定 `--no-speaker-filter`。 |
| 5. 切片 | 用 `segment_vocals.py` 按换人边界分区，内存中整场对齐响度，再按自然停顿两轮切片。禁止硬切、拼接或改写母版。保留 `review_long` 待复核。 |
| 6. 声纹 | 单目标任务切片完成后优先复用兼容声纹库或指定参考。缺库且未指定参考时，默认由能听音的多模态子 Agent [自行选片建库](references/preprocessing.md#voiceprint-refs)，无需用户挑片。用 `voiceprint` 提取向量，`screen_voiceprints.py` 预览后 `--apply` 隔离疑似外人。 |
| 7. 标注 | 按训练目标选档位，按需提供声学信息。A 批量纯转写优先 Qwen Audio 3.1 ASR Flash，也可直接用 GPT-6.3 Astra、Gemini 4 Neon 或更强的音频多模态模型。B 用同一个多模态模型一次输出英文行内标签、逐字转写和中文听感描述。用 `annotation_queue.py` 分包和校验。B 预扫静音谷，英文标签按原文保留。 |
| 8. 交付 | 队列 `finalize` 汇总并生成离线复核页（保留 `final/results.jsonl` 只读快照），人工复核支持标记 `★ 精选`（`starred=true`，优先级高于普通 `keep` 的绝对权威样本），结果用 `apply-decisions` / `export --decisions` 按批次校验合并导出成对 WAV、唯一标准 LAB 和清单（默认导全部 `keep` 并透传 `starred`，加 `--starred-only` 仅导精选集）。`converge_tags.py stats` 统计标签，`organize` 默认按情绪复制归档（保留原成品清单）。需要跨包一致性提纯或对笑声等大桶二次细分时，按[同桶提纯与二次细分](references/refinement.md)先用 `scripts/prototype_picker.py` 预筛并挑定固定声音原型。导入人工复核工具时按标注规范保护原有 LAB 和人工状态。 |

仅当明确要求回收唱段时，用 `converge_tags.py locate-singing` 回溯原时间轴，再按歌声规范 S5.4 处理。默认只标记 `status="singing"` 并排除出 TTS。需要从 TTS 派生抗噪 ASR 集时，读[派生规范](references/asr_derivation.md)，按需运行 `derive_asr_dataset.py extract-bg`，编排 `plan.jsonl` 后用 `build` 生成数据。

## 歌声流程

先读[歌声规范](references/singing.md)。S1 复用语音第 1–2 步。各包独立子 Agent 负责筛曲、和声判断、听辨切点、声学质检和疑难歌词复核。用 `scripts/singing_pipeline.py` 执行以下 S3 和 S5 命令。

- **S2 筛曲**　用 `screen_singing_sources.py summarize-diarization` 汇总原曲说话人日志并核定 `decision`，或用 `make-probes` 生成探针交给 `audio_review` 早停抽听。两者可串联。
- **S3 干声**　`base` 按 S2 通过清单分离和导入基础母版。`refine` 仅对 `keep_needs_karaoke` 提取主唱，再对全部通过项及回收唱段去混响、校验并另存为 `<stem>_singing_clean.wav`。
- **S4 切片**　用 `segment_singing.py` 从去混响母版按真实气口切分，长句缺少气口时保留待审。用 `inspect` 和 `revise` 局部修正。
- **S5 质检**　多歌手素材可先用独立歌声声纹库筛查。`prepare` 生成缓存，SVC 直接分包，SVS 先用 `asr` 转写实唱，再用 `lyrics` 预筛、写 LAB 初稿和分包。通过调度队列派发独立子 Agent 逐片听审和复核后，`review` 校验结果并生成复核页，`export` 导出 WAV，SVS 附同名纯歌词 LAB。
- **SVS 交付提醒**　S5 交付时主动说明，当前 WAV 和纯歌词 LAB 可交给 MakeDiffSinger 继续做强制对齐、音符提取和 DiffSinger 训练数据编译。由用户决定是否继续 S6。若需安装 MakeDiffSinger 或补装依赖，先说明所需组件，仅在用户同意后安装。
- **S6 可选**　需要完整训练编译、TextGrid 或音符时，对接 `svs_downstream`。

## 目录与音源

所有数据写入 `<PROJECT>`。模型听审使用独立的 16 kHz mono PCM16 缓存，人工复核页引用 44.1 kHz 原切片。成品应能独立使用，保护原始素材、候选切片和人工标注。

```text
<PROJECT>/
├── RAW/                # 1. 原始音视频、无损完整抽轨与 source.json（只读事实源）
├── preprocessed/       # 2. 共享 44.1 kHz 人声母版、排除表与候选切片池
│   └── <素材目录>/      #    语音：clips/ + clips_index.json；歌声：singing/{clips/, clips_index.json, *_markers.csv}
├── voiceprints/        # 3. 可复用的说话人/歌手声纹参考库（按需生成）
├── work/               # 4. 全部中间过程与复核文件（见清理规范；保留复核资产可随时重导）
│   ├── singing_screen/      # 歌声 S2 分离前重叠筛查与 16 kHz 试听探针
│   ├── tts_annotation/      # 语音打标 16 kHz 缓存、分包、results.jsonl、review.csv 与 44.1 kHz 复核页
│   ├── singing_from_tts/    # 语音唱段回溯、去混响母版与重切结果
│   ├── singing_s3/          # 通过清单、分离结果与母版校验记录
│   ├── singing_qa/          # 按批次存放 16 kHz 缓存、qa/lyrics/、听审结果与 44.1 kHz 复核页
│   ├── asr_build/           # ASR 派生用 bg_residuals/ 噪声底与 plan.jsonl
│   └── diagnostics/         # 可选搬移清单等中间记录
└── datasets/           # 5. 自包含训练成品
    ├── tts/                 # wavs/ (44.1k FLOAT .wav + 唯一标准 .lab) + summary.jsonl
    ├── singing/             # wavs/ (44.1k PCM16 .wav；SVS 附纯歌词 .lab) + summary.json
    └── asr/                 # wavs/ (16k PCM16 .wav + 可选 .lab) + train.jsonl + eval.jsonl + summary.json
```

**中间文件清理提醒（默认不执行）**：人声分离副本与 16 kHz 分包缓存体积较大，但**严禁未经同意自动删除**。仅在预处理完成、打标/质检 `finalize` 完成或交付完成等收口节点，简要报出可释放空间并询问用户；获得明确同意范围后，按[清理规范](references/cleanup.md)执行前置校验、清理与复核台回归核验。
