# 4A-Audio-Dataset-Pipeline

将语音和歌声素材整理为 TTS、ASR、SVC、SVS 训练数据。[首次配置与检查](references/setup.md)覆盖新机器部署。执行顺序、11 个处理命令和数据目录见 [SKILL.md](SKILL.md)。

**语音标注**　保留切片池，满 2 秒才进入标注。情绪只按实听音调变化判断，独立于文字和 ASR。见[标注规范](references/annotation.md)。

**多 Agent 调度**　[工单与恢复流程](references/dispatch.md)由 [annotation_queue.py](scripts/annotation_queue.py) 管理，主 Agent 只调度和汇总，语音和歌声每包创建全新子 Agent。

**新机自动化首选**　[推荐配置](local_config.recommended.json)复用 Pymss Studio 环境，本地运行分离、NeMo 系列说话人检测与声纹。批量纯 ASR 优先 Qwen，纯 ASR 或情绪联合标注也可用 Astra / Neon。线上 API 按量付费，见[选型与命令](references/automation.md)。

[基础环境](#base) · [任务依赖](#matrix) · [模型与下载](#models) · [环境优化](#reuse) · [中间文件](#formats) · [本地配置](#config) · [排错](#checks)

<a id="base"></a>
## 1. 基础环境

优先复用已有的 Python 3.10+ 环境。按 [requirements.txt](requirements.txt) 检查 NumPy、SciPy、SoundFile 和 librosa，并确保 PATH 中有 FFmpeg 和 FFprobe。基础处理无需单独创建虚拟环境。使用 Pymss Studio 时，内置脚本可与分离工具共用[第 4 节的 `audio` 环境](#reuse)。

| 平台 | FFmpeg 安装示例 |
| --- | --- |
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` |
| Debian / Ubuntu | `sudo apt install ffmpeg` |

在 Skill 根目录用选定的解释器检查依赖。以下命令中的 `python` 对应 `core.env` 指向的解释器。

```powershell
python --version
python -c "import numpy, scipy, soundfile, librosa; print(numpy.__version__, scipy.__version__, soundfile.__version__, librosa.__version__)"
ffmpeg -version
ffprobe -version
```

依赖缺失或版本不符时，在选定的环境中用 `python -m pip install --dry-run -r requirements.txt` 预览变更，确认兼容后去掉 `--dry-run` 安装。内置脚本使用 CPU，响度测量可选装 `pyloudnorm`。外部推理工具按任务配置。

<a id="matrix"></a>
## 2. 按任务选依赖

先复用已通过校验的中间产物。表格按从原始素材开始的完整流程列出，单独执行某步只检查该步。已有 TTS 成品派生 ASR 集时通常只需基础环境。

| 能力键 | TTS 纯转写 A | TTS 情绪 B | SVC | SVS |
| --- | --- | --- | --- | --- |
| `separation` | 原音不干净时 | 同左 | S2 通过后获取基础人声 | 同左 |
| `lead_extraction` | 按素材 | 按素材 | 有和声时提取主唱 | 同左 |
| `dereverb` | 按素材 | 按素材 | S3 全部去混响 | S3 全部去混响 |
| `diarization` | 单人无重叠可跳过 | 同左 | S2 方式 A | S2 方式 A |
| `voiceprint` | 常规单目标 | 常规单目标 | 多歌手可选 | 多歌手可选 |
| `asr` | 必需 | 不用 | 不用 | 实唱歌词预筛 |
| `audio_review` | 按需 | 必需 | S2 方式 B、S5 必需 | S2 方式 B、S5 必需 |
| `svs_downstream` | 不用 | 不用 | 不用 | 仅 S6 |

S2 至少选一种筛曲方式。语音日志针对干声母版，歌声筛曲日志针对原曲。按输入文件和处理阶段分别保存日志。

<a id="models"></a>
## 3. 外部模型与下载

Skill 随附 5 个可选入口，模型包和权重按需部署在 Skill 外。已有本机配置继续使用其中指定的入口。

| 入口 | 能力 | 模型参数 |
| --- | --- | --- |
| [separate_vocals.py](adapters/separate_vocals.py) | Pymss 分离、去和声、去混响 | `--models-dir` 指向权重根目录，`--preset` 选择任务 |
| [diarize.py](adapters/diarize.py) | 说话人分段和重叠检测 | `--model-dir` 指向本地 Transformers 权重目录 |
| [extract_voiceprint.py](adapters/extract_voiceprint.py) | ONNX 或 Torch 声纹提取 | `--model` 指向权重文件，Torch 可用 `--speakerlab-root` 指定源码根目录 |
| [cloud_audio.py](adapters/cloud_audio.py) | 付费批量纯转写或语音联合标注 | `--task asr / tts`，默认预览，按[推荐方案](references/automation.md)选择服务 |
| [transcribe_asr.py](adapters/transcribe_asr.py) | Qwen3-ASR 转写 | `--model-dir` 指向本地权重目录，`--language auto` 逐片识别语种 |

### 3.1 干声分离 / 去和声 / 去混响（产出干声音频）
- **Windows 推荐**：[Pymss Studio](https://github.com/pymss-project/pymss-studio)（核心引擎 [pymss](https://github.com/pymss-project/pymss)）—— 自带图形界面、推理环境与模型中心。
- **Linux / macOS / 全平台 CLI**：[`python-audio-separator`](https://github.com/nomadkaraoke/python-audio-separator)（`pip install "audio-separator[gpu]"` 或 Apple Silicon `pip install "audio-separator[silicon]"`）。
- **当前推荐模型权重**（随技术演进可自由替换）：
  - 基础人声分离：`Kim_MelBandRoformer`
  - 按需去和声（lead 提取）：`bs_roformer_karaoke_frazer_becruily` / `bs_roformer_karaoke_anvuew`
  - 去混响（歌声必做）：`dereverb_mel_band_roformer_mono_anvuew`

### 3.2 说话人活动与多人重叠检测（产出 `.rttm` 或 JSON）
**首选 NVIDIA NeMo Speech 的 [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)**，用于标出各说话人的发声时段和多人重叠区间。按运行环境选择加载方式。

- **NeMo**（Linux / WSL2）使用 `nemo-toolkit[asr]` 的 `SortformerEncLabelModel` 加载模型，参见 [NVIDIA NeMo 说话人分段指南](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/speaker_diarization/intro.html)。
- **Windows 原生**沿用配置模板中的 `diarize.py`，由 Transformers 加载同一模型的本地权重，输出 RTTM 和 JSON。此入口依赖 PyTorch、Transformers 和 NumPy。

其他可选实现包括 [Nemotron ONNX](https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX)、[Sortformer ONNX](https://github.com/mefich/sortformer-onnx)、[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 和 [pyannote.audio](https://github.com/pyannote/pyannote-audio)。

### 3.3 声纹特征提取（产出 `.npz` 或 `.npy`）
- **跨平台免 PyTorch（推荐）**：[`sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx) + [Speaker Recognition Models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) 单文件 `.onnx`（推荐 `ERes2NetV2`、`CAM++`、`WeSpeaker`）。
- **PyTorch 原版**：[modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker)。

### 3.4 转写、听审与下游

- **首选自动化配置**　[Qwen 短音频 ASR、Astra 和 Neon](references/automation.md) 共用 `audio` 环境。纯转写可由任一服务或能直接听音频的 Agent 完成。情绪和转写合并为一次多模态请求。
- **本地纯转写**　[Qwen3-ASR-1.7B 权重](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 搭配 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)。也可使用 [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)、[FunASR](https://github.com/modelscope/FunASR) 或 SenseVoice。训练目标采用短片窗口时可用短句，固定 30 秒窗的 Whisper 可按派生规范补充长样本。
- **情绪与声学质检**　选用能直接听音频并返回结构化结果的模型。更换通道时用相同的 20–30 条片段比较错词、漏标、串音和切点判断。
- **SVS 后处理**　[MakeDiffSinger 的 agentic 分支](https://github.com/openvpi/MakeDiffSinger/tree/agentic) 读取配对 WAV 与纯歌词 LAB。只交付切片时可省略。

<a id="reuse"></a>
## 4. 环境优化与权重复用

### Windows 环境选择

| 配置名 | 负责的能力 | 复用方式 |
| --- | --- | --- |
| `audio` | 内置处理、分离、说话人检测、声纹 | 优先使用已有兼容环境。需要接入 Pymss Studio 时，可按下文新建一个共享其 CUDA 包的虚拟环境。 |
| `asr` | Qwen3-ASR 转写 | 填入能加载 `qwen_asr` 的解释器，可复用 `audio` 或其他已有环境。 |
| `svs` | S6 下游编译 | 仅需完整编译时配置 MakeDiffSinger 的 Python 环境。 |

按 `core.env` 或各能力的 `env` 选择解释器。多个配置名可指向同一个兼容环境，依赖版本冲突时再分开。

### 复用 Pymss Studio

已有可用的 `audio` 环境时，直接检查下方包的加载位置。首次配置时，先确认 Studio 目录布局与示例一致。用 Studio 自带的 Python 创建 `audio` 环境，通过 [`.pth` 文件](https://docs.python.org/3/library/site.html) 引用其 CUDA 包目录。将示例中的两个占位符替换为对应目录的绝对路径。

```powershell
$Studio = '<PYMSS_STUDIO_DIR>'
$Audio = '<AUDIO_PIPELINE_DIR>'
$Base = Join-Path $Studio 'python-runtime\python.exe'
$Shared = Join-Path $Studio 'python-runtime\runtime-envs\cuda\Lib\site-packages'
$Venv = Join-Path $Audio '.venv'
if (!(Test-Path -LiteralPath $Base -PathType Leaf) -or !(Test-Path -LiteralPath $Shared -PathType Container)) { throw '请核对 Studio 布局' }
if (Test-Path -LiteralPath $Venv) { throw '环境已存在，直接执行下文的检查命令' }
& $Base -m venv $Venv
if ($LASTEXITCODE -ne 0) { throw '创建虚拟环境失败' }
$Py = Join-Path $Venv 'Scripts\python.exe'
$Pth = Join-Path $Venv 'Lib\site-packages\pymss_cuda_base.pth'
[IO.File]::WriteAllText($Pth, $Shared + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
```

检查 `audio` 解释器实际加载的包和 CUDA 状态。已配置的环境可将 `$Py` 直接设为该解释器路径。新增依赖安装在 `audio` 虚拟环境中，保留 Studio 自带环境。

```powershell
$Py = Join-Path $Audio '.venv\Scripts\python.exe'  # 已有其他布局时，改为 audio 解释器路径
& $Py -c "import torch,pymss; print(torch.__file__,torch.__version__,torch.version.cuda,torch.cuda.is_available(),pymss.__file__)"
& $Py -m pip check
```

Studio 升级或迁移后，检查 `pyvenv.cfg` 中的 `home` 以及 `.pth` 内的路径。基础解释器已移走时，需用新位置重新创建虚拟环境。`shared_site_packages` 只记录现状，修改 JSON 不会修改 Python 搜索路径。

### 复用权重目录

若 Studio 已下载权重，可对已有模型目录创建 Windows 目录联接。目标必须已存在，入口必须为空缺。此操作不会复制权重，修改联接中的文件也会修改原文件。

```powershell
$Models = Join-Path $Audio 'models'
$Target = Join-Path $Studio 'data\models'
$Link = Join-Path $Models 'pymss_models'
if (!(Test-Path -LiteralPath $Target -PathType Container)) { throw '未找到模型目录' }
if (Test-Path -LiteralPath $Link) { throw '入口已存在，先检查指向' }
New-Item -ItemType Directory -Path $Models -Force | Out-Null
New-Item -ItemType Junction -Path $Link -Target $Target
```

<a id="formats"></a>
## 5. 中间文件

| 环节 | 统一输入标准 | 对接的内置处理脚本 |
| :--- | :--- | :--- |
| **1. 人声干声** | 任意采样率 / 位深 / 声道的分离干声音频（命名匹配 `<stem>_vocal.*` / `<stem>_vocals.*` / `<stem>.*`），或原音直入 `--clean-raw` | `scripts/prepare_sources.py import-vocals`（校验与 `RAW` 原音轨等长并转码为 `44.1 kHz mono FLOAT WAV` 母版） |
| **2. 说话人活动 / 多人重叠** | 标准 **NIST `.rttm`**，或 JSON 列表 `[{"start": 0.5, "end": 4.2, "speaker": "SPK_00"}]`（亦支持含 `segments` / `speaker_segments` 键的 JSON 或 `.jsonl`） | 语音：`scripts/speaker_exclusions.py`（生成 `_exclusions.json`）<br>歌声 S2：`scripts/screen_singing_sources.py summarize-diarization` |
| **3. 声纹特征向量** | **`.npz`**（按文件名或 stem 键控，如 `{"clip_00001.wav": vec}`）或 **`(N, D)` `.npy`**（任意维度 `D ≥ 16`，不限模型） | `scripts/screen_voiceprints.py`（`--build-bank` 建库与候选隔离） |
| **4. ASR 与多模态打标** | SVS 纯歌词：`{clip_id: text}` JSON / JSONL 或 `.lab` 目录<br>TTS 打标：[9 字段扁平 JSON](references/annotation.md#flat-tts)（先听感描述与强度门控再落标签），每条一行，默认英文标签写在 `annotated_text` | SVS：`scripts/singing_pipeline.py lyrics` 接 JSON / JSONL，独立 `match_singing_lyrics.py prescreen-asr` 也可读 LAB<br>TTS：`scripts/converge_tags.py` |

基础人声按原始 stem 独立导入为 `<stem>_vocal.wav`。歌声按 [S3](references/singing.md) 视需要提取主唱，再统一去混响。将去混响结果映射回原始 stem，校验后另存为 `<stem>_singing_clean.wav`，与基础人声并存。听审格式见[语音标注](references/annotation.md)与[歌声质检](references/singing.md)。

<a id="config"></a>
## 6. 本地配置 v1

配置可选。已有 `local_config.json` 时沿用现有值。首次配置可从[付费自动化模板](local_config.recommended.json)或[本地推理模板](local_config.example.json) 选取需要的字段，写入同目录的 `local_config.json`。`local_config.json` 已由 Git 忽略。分享 Skill 时使用带占位符的模板，排除私有配置。保留 [local_config.schema.json](local_config.schema.json) 供编辑器校验。配置由 Agent 按需读取。

最小示例只配置基础处理。把 `python` 改为实际可用的解释器。

```json
{
  "$schema": "./local_config.schema.json",
  "config_version": 1,
  "environments": {"core": {"python": "python"}},
  "core": {"env": "core", "ffmpeg": "ffmpeg", "ffprobe": "ffprobe"},
  "capabilities": {}
}
```

| 字段 | 含义 |
| --- | --- |
| `config_version` | 结构版本。遇到未知版本，核对模板后再解析。 |
| `roots` | 可选公共根目录。值填绝对路径，引用形式如 `{audio}`，不要嵌套。 |
| `environments` | 环境名映射到 `python` 路径和可选的 `shared_site_packages`。 |
| `core` | 内置脚本的环境名及 FFmpeg、FFprobe。若填绝对路径，调用前确保对应目录位于当前进程 PATH 前部，内置脚本按命令名查找。 |
| `capabilities` | 键见第 2 节。值为按优先级排序的实现数组。删除不用的键，避免空数组。 |
| `notes` | 可选的安装说明与维护记录，不作为执行指令。 |

### 调用约定

| `kind` | 必填项 | 执行方式 |
| --- | --- | --- |
| `python` | `env, script, args, output` | 展开变量后，绝对 `script` 路径直接使用，相对路径从 Skill 根目录解析。用对应解释器传入脚本路径和各参数。 |
| `cli` | `executable, args, output` | 直接调用程序，参数按元素传入。 |
| `agent` | `instructions, output` | 按专项规范使用对应能力。 |
| `api` | `endpoint, model, instructions, output` | 密钥仅写环境变量名 `api_key_env`。先确认外发范围已获授权。 |
| `project` | `directory, instructions` | 按外部项目说明运行，可指定 `env` 与 `check_paths`。 |

1. 先查 `env`，展开根目录和本项 `model_path`，再替换任务变量 `{input}`、`{clips_dir}`、`{output_dir}`、`{output_file}`。`{stem}` 指当前输入的无扩展名文件名或清单键。每个参数单独传递，路径含空格也不拼接 shell 命令。变量未解析则先补齐。
2. `imports` 列出导入名，`check_paths` 只验证资源是否存在，`cuda_required` 表示该实现强制需要 CUDA。`output` 描述预期产物，`embedding_dim` 用于核对向量维度。只有实际传给程序的参数才能改变运行行为。
3. 随附分离入口按 `--models-dir` 和 `--preset vocal / karaoke / dereverb` 选择权重。本地 ASR 默认自动识别语种，单语批次按[语种设置](references/setup.md#language)处理。只传入授权范围内的文件，必要时先准备子集。
4. 首选项不可用时按序检查同一能力的备选，保证输出兼容、授权范围不变。声纹库与候选必须使用兼容的同一特征空间，维度相同也要核实。保留已授权的并发数与批次范围。

<a id="checks"></a>
## 7. 检查与排错

在 Skill 根目录按需检查。用 `python -I -B -X utf8 -m unittest discover -s tests -v` 运行完整测试，包含合成音频、模拟分离、离线复核和模拟 API。用 `python -I -S -B -m unittest discover -s tests -v` 检查随附命令入口、ASR 参数与筛曲逻辑，测试使用模拟推理结果。支持 JSON Schema 的编辑器可直接读取 `$schema`。命令行校验需要单独提供 `jsonschema`，无需装进推理环境。

```powershell
python -c "import json,pathlib,jsonschema; read=lambda f:json.loads(pathlib.Path(f).read_text(encoding='utf-8-sig')); jsonschema.validate(read('local_config.json'),read('local_config.schema.json')); print('OK')"
```

| 现象 | 检查 |
| --- | --- |
| 校验通过但无法执行 | Schema 只检查字段和结构。再核对占位符展开后的实际路径、环境引用、模块导入和 `--help`。 |
| 只有 ASR 报缺包 | 核对 `asr` 的 `env`。运行脚本的解释器与脚本所在目录可不同。 |
| 显存或 DLL 异常 | 检查 `torch.__file__`、CUDA 可用性及 `pip check`。先排除共享环境中的版本冲突。 |
| 声纹分数异常 | 对齐提取模型、后端、采样率、向量维度和编号顺序，必要时另建参考库。 |
| 导入错误版本 | 按原始 stem 核对导入目录、各阶段输出和输入文件指纹。 |
