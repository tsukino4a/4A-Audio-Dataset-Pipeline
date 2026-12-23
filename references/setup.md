# 首次配置与检查

先识别当前任务需要的工具。只做盘点时读目录和文件元数据即可。已有可用的中间产物时从对应阶段继续。

## 1. 先判断要做到哪一步

| 任务 | 当前需要 | 后续再确认 |
| --- | --- | --- |
| 只加载 Skill，未给任务 | 问素材位置和想得到的结果 | 部署、标注细节 |
| 整理、抽轨、切片 | Python、当前步骤的库与 FFmpeg 工具 | 仅切已有合格母版时可直接切片 |
| 语音素材 | 先整理、抽轨，按音质和说话人情况选择分离、说话人检测 | 缺库时优先由能听音的 Agent [自动选参考音频](preprocessing.md#voiceprint-refs)，标注时区分纯转写与情绪标签 |
| 歌声素材 | S1 整理后，按 S2 选择重叠初筛或抽听。通过后按需去和声，全部去混响 | S5 依据是否需要配对歌词区分 SVC 与 SVS，完整训练编译才需要 S6 |
| 已有成品 | 先核对 WAV、LAB、清单与输入文件的对应关系 | 根据派生、复核或导出需求补齐工具 |

先从请求、当前目录及已有配置获取信息。每阶段只集中询问会改变下一步的缺项。用户只说“处理这个目录”时，先汇报已识别的素材，再询问用途。用户已指定“只切片”时，直接按相应预处理规范执行。热词和声学信息可选。模型推理、外发和子 Agent 并发范围见 [SKILL.md](../SKILL.md)。

## 2. 盘点与部署

1. 读 Skill 根目录的 `local_config.json`（如有），核对当前步骤的解释器、脚本、导入包、模型路径和已有工具。先复用现成配置和兼容环境。对照[任务依赖](../README.md#matrix)列出实际缺口，缺少某个阶段的工具时先推进其他可做的步骤。
2. 基础环境按[基础检查](../README.md#base)执行。空机先配 Python 3.10+、FFmpeg 和 FFprobe。仅整理文件可先用标准库运行 `prepare_sources.py compact`。按任务使用 `requirements.txt` 补齐依赖。
3. 需要部署时先确定可写的工具与权重目录。优先已有工具目录或用户指定位置，结合空间、GPU 和权限判断，位置有实质取舍时再询问。确定需部署哪些模型后，按[模型入口](../README.md#models)取对应依赖和权重。推理包与权重存放在 Skill 外。
4. Windows 使用 Pymss Studio 时优先按[共享 CUDA 包](../README.md#reuse)建立或复用 `audio`，可同时运行内置处理脚本。新建前确认 Studio 的 Python 版本满足当前依赖。在共享环境中补包前检查依赖变更，冲突时分开安装。

## 3. 配置入口

已有本地配置按原路径、参数和优先级执行。仅在有新增部署需求时补齐缺项。追求省事和自动化时首推[本地处理与付费 API](automation.md)，从[推荐模板](../local_config.recommended.json)选取所需项。基础处理见[最小示例](../README.md#config)，纯本地部署见[本地模板](../local_config.example.json)。将占位符换成实际路径，只保留被引用的根目录、环境和能力。只有基础处理时也可直接使用已有命令。

模板中的 `roots.audio` 是工具和模型根目录，可与解释器分开设置。仅做转写时可将 `model_path` 直接设为权重目录的绝对路径。`core.env` 选择处理环境，能力的 `env` 选择推理环境。展开 `roots` 变量后，从 `SKILL.md` 所在目录解析相对脚本路径。绝对脚本路径直接使用。下面的入口均为随附版本，使用时按模板的 `args` 逐项传参。

| 能力 | 依赖与资源核对 |
| --- | --- |
| 分离、去和声、去混响 | `torch`、`pymss`、NumPy、SoundFile、FFmpeg、可用 CUDA。按所选预设核对权重根目录下的 `vocal/`、`karaoke/` 或 `reverb_echo_control/` 子目录，保留配套 YAML。 |
| 说话人检测 | PyTorch、支持 Nemotron-3-Diarization 的 Transformers、NumPy 和 FFmpeg。模型目录包含本地处理器与模型权重。JSON 与 RTTM 成对输出到专用日志目录。 |
| 声纹 | 首选 `sherpa_onnx` 加本地 ONNX。Torch 后端使用 3D-Speaker 的 `speakerlab` 与匹配的检查点。若已将包安装到解释器中，可省去模板中的源码目录检查和 `--speakerlab-root` 参数。两种后端均需 NumPy、SciPy、SoundFile。 |
| 在线转写与情绪联合标注 | `audio` 环境内的 NumPy、SciPy 和 SoundFile 即可。按[推荐方案](automation.md)核对所选服务和外发范围。由每包新建的听音子 Agent 完成时可略过 API 配置。 |
| 本地 ASR | 将 `<ASR_PYTHON>` 指向能导入 `qwen_asr`、PyTorch 和 SoundFile 的解释器。ASR 权重目录与解释器路径独立，仅做转写时可移除 `svs_downstream`、`environments.svs`、`roots.svs`。 |
| 听审与训练编译 | 按阶段核对音频输入能力和授权。需要 S6 时再配置 MakeDiffSinger。 |

<a id="language"></a>
## 4. ASR 语种

本地 `transcribe_asr.py` 默认 `--language auto`，按切片自动判断。混合语种或未知语种使用默认值。已指定单一语种时可传模型支持的语言名，如 `Chinese`、`Japanese`、`English`。转写结果用 JSON 对接 SVS 歌词预筛，JSONL 用于语音 A。语音 B 仅需 `audio_review`，同一名标注者直接听音并同时转写和标情绪。

其他入口按各自的 `--help` 和本机配置处理。遇到本批语种与既有参数冲突，优先按用户指定语种选择该入口支持的临时参数，保留磁盘配置。

## 5. 验证与交接

- 用[配置校验](../README.md#checks)检查结构，再验证每个所需环境引用、路径、依赖导入、权重和 CUDA 条件。随附入口的 `--help` 仅检查命令参数。
- 例如在 Skill 根目录执行 `python -B adapters/transcribe_asr.py --help`，再用选定的 ASR 解释器执行 `python -B -c "from qwen_asr import Qwen3ASRModel; import torch, soundfile"`。按[中间格式](../README.md#formats)核对下游输入。
- 已授权推理时先用范围内的小样本核对模型输出、采样率、时间轴与文件映射，再继续本批。仅部署时说明检查通过的项目和仍未实测的推理能力。
