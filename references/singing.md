# 歌声模型数据集预处理与审核规范（SVC / SVS）

SVC 与 SVS 共用原曲筛查、干声处理和乐句切片，S5 按训练目标分流。

## S1. 歌声素材整理（RAW）与无损抽轨

按[语音预处理](preprocessing.md)第 1–2 步整理输入文件，保留完整原曲、原时间轴和 `source.json`。

```powershell
python "<SKILL>/scripts/prepare_sources.py" compact "<PROJECT>/RAW"
python "<SKILL>/scripts/prepare_sources.py" compact "<PROJECT>/RAW" --apply
python "<SKILL>/scripts/prepare_sources.py" extract --input "<PROJECT>/RAW" --output "<PROJECT>/preprocessed"
```
---

## S2. 分离前筛选「伴奏不带原唱 / 非合唱」曲目

按[多 Agent 工单调度](dispatch.md)执行。主 Agent 只调度和汇总，S2 抽听、和声判断、切点听辨和 S5 质检均由每包全新子 Agent 执行。直接筛查原曲完整音轨。以下两种方式可单用或串联。

### 方式 A · 本地说话人重叠初筛

用 `diarization` 对原曲音轨推理，将产出的标准 `.rttm` 或 `[{"start", "end", "speaker"}]` JSON 放入 `<PROJECT>/work/singing_screen/diarization/`（伴奏带原唱、导唱或双人合唱时，原曲上通常会出现明显的多人重叠区间或高频多说话人切换），随后统一汇总全批曲目的重叠统计：

```powershell
python "<SKILL>/scripts/screen_singing_sources.py" summarize-diarization --input "<PROJECT>/work/singing_screen/diarization" --output "<PROJECT>/work/singing_screen/diarization_summary.json"
```

同目录同名 JSON 与 RTTM 是一份推理的两种格式，汇总优先使用 JSON。不同目录中的同名文件分别统计，抽听时按素材目录分批，避免探针重名。

`diarization_summary.json` 中的 `auto_hint` 用来定位疑点，`decision` 初始为空。检查重叠窗口、声学特征和已有复核记录。证据充分时按下方分类填写最终判定。多人、重叠、未检出人声或难以区分轻和声与原唱时，用方式 B 或人工复听。

### 方式 B · 抽听原曲

用脚本为待筛原曲生成 **16 kHz 单声道 PCM16 WAV** 轻量试听片段（每首默认抽 3 段、每段 20 秒：若已有重叠初筛汇总则优先对准最大重叠窗 + 副歌/中段，否则按曲长 `25%` / `50%` / `75%` 抽样）：

```powershell
& "<PYTHON>" "<SKILL>/scripts/screen_singing_sources.py" make-probes --input "<PROJECT>/RAW" --output "<PROJECT>/work/singing_screen/probes" --diarization-summary "<PROJECT>/work/singing_screen/diarization_summary.json" --probe-seconds 20 --count 3
```

将 `probes_manifest.json` 交给[调度脚本](dispatch.md)的 `--mode screen`。可用 `--locked` 传入已有人工判定，按原始 stem 填写 id。仅抽听时省略 `--diarization-summary`。

### 判定与后续处理
- 按顺序听每首歌的试听段（优先听疑似重叠段 / 副歌段）。
- 听到原唱、导唱、明显垫音人声或双人合唱时，记录弃用原因并停止抽听该曲。
- 使用队列的 `final/singing_screen.json`，或将独立核定结果写入 `<PROJECT>/work/singing_screen/singing_screen.json`，与初筛统计分开保存。沿用 `tracks` 数组，每曲保留 `stem`、`audio`、`decision`、`note`。按素材编号匹配已有人工结论，证据不足时保留 `decision: null` 待复核。
  - `keep`：伴奏干净无原唱（或纯清唱），独唱主体清晰 → 进入 S3
  - `keep_needs_karaoke`：伴奏无原唱，有少量和声或尾音叠轨，进入 S3 提取主唱。
  - `reject_original_vocal`：伴奏含原唱或导唱。
  - `reject_duet`：双人/多人合唱 → 跳过 S3
  - `reject_noisy`：严重混响、电音、爆音或持续说话干扰导致素材不可用。

仅最终清单中 `decision` 为 `keep` 和 `keep_needs_karaoke` 的曲目进入 S3，其余曲目保留在 `RAW/`。

---

## S3. 提取人声、按需去和声、全部去混响

筛曲子 Agent 在 S2 确认曲目去留与和声。默认使用[推荐配置](automation.md)和随附的 Pymss 入口。下列命令从 Skill 根目录运行，`python` 对应 `audio` 解释器。两个步骤默认预览，分别核对后在该条命令末尾加 `--apply` 执行。每步使用新工作目录。

```powershell
$Project = '<PROJECT>'
$Screen = '<SCREEN_QUEUE>/final/singing_screen.json'
$S3 = "$Project/work/singing_s3/<batch>"
$Models = '<PYMSS_MODELS_DIR>'
$Pipeline = 'scripts/singing_pipeline.py'

python $Pipeline base --screen $Screen --raw "$Project/RAW" --preprocessed "$Project/preprocessed" --models-dir $Models --work "$S3/base"
# base 执行完成后
python $Pipeline refine --screen $Screen --base-manifest "$S3/base/base.json" --models-dir $Models --work "$S3/refine"
```

1. **基础人声**。`base` 对照 S1 的 `preprocess_manifest.json` 校验抽轨哈希，只向分离器传入 S2 通过项。调用 `prepare_sources.py import-vocals` 导入基础母版，生成含实际文件路径和哈希的 `base.json`。
2. **按需去和声，全部去混响**。分离后听出叠轨时，由新子 Agent 复听并更新对应曲目的 `decision`。`refine` 只对 `keep_needs_karaoke` 提取主唱，其余通过项直接使用基础人声。全部执行去混响，包括清唱、轻混响和回收唱段。脚本校验 44.1 kHz 单声道 FLOAT、等帧、非静音和有限采样值，在基础母版旁另存 `<stem>_singing_clean.wav`，在 `masters.json` 记录输入、处理分支、参数、哈希、帧数和输出。
3. **已有母版与其他入口**。可用 `--masters <目录> [更多目录]` 替代 `--base-manifest`，按 S2 的 `<stem>_vocal.wav` 匹配。使用其他分离工具时沿用本机参数，按[预处理第 3 步](preprocessing.md)导入基础人声。已核实同源、处理顺序和参数的精修结果可用 `--processed-dir <结果目录> --parameters "<模型与参数>"` 替代 `--models-dir`。该模式只校验导入，文件名分别为 `<stem>_vocal_dereverb.wav` 和 `<stem>_vocal_lead_dereverb.wav`。同名基础母版分批处理。

---

## S4. 歌声自然乐句切片（无硬切、不拼接）

优先从 `refine` 的清单读取本批母版。切片前逐一核对哈希，默认按母版目录分别输出。追加批次使用独立的 `--output`。单曲调参可将 `--masters-manifest <清单>` 换为 `--input <目录> --files <stem>`。

```powershell
& "<AUDIO_PYTHON>" "<SKILL>/scripts/segment_singing.py" --masters-manifest "<PROJECT>/work/singing_s3/<batch>/refine/masters.json" --threshold -38 --first-pause-ms 300 --second-pause-ms 150 --min-seconds 2 --ready-min-seconds 3 --soft-max-seconds 15 --hard-max-seconds 18 --target-seconds 11 --target-lufs -18 --planner dp --stereo-mode auto --subtype PCM_16
```

### 切片参数与长度策略

| 参数 / 区间 | 默认值与行为 | 原因 |
| :--- | :--- | :--- |
| 立体声转单声道保护 | `--stereo-mode auto`（`--cancellation-db 12.0`）：逐 100 ms 窗口检查 `(L+R)/2` 混音能量损失，损失 `≥ 12 dB` 自动回退左声道；若左右声道存在 `≥ 5 s` 持续异源内容则在索引与终端报警 | 免分离直入立体声干声时，防止反相拓宽造成空心音，并及时发现左主唱/右和声分轨 |
| 全曲响度统一 | 默认开启，整首统一至 **`-18.0 LUFS`**，峰值上限 **`-1.0 dBTP`**（`--no-normalize` 可关闭） | 全曲使用同一增益，保留轻唱与强唱的音量差 |
| RMS 静音门槛 | **`-38 dBFS`**（可按曲目底噪在 `-40 ~ -36` 校准） | 比语音 `-40 dBFS` 略紧，减少分离底噪导致整段连片 |
| 首轮停顿 / 留白 | `min_length = 3000 ms`，`first_pause_ms = 300 ms`，前后留白 `150 ms / 300 ms`（受邻片中点限制防重叠） | 护住弱起吸气与长尾音衰减，不切掉尾音 |
| `< 2.0 s` | 自动丢弃（记入 `discarded_short_intervals`） | 上下文过短，对 SVC/SVS 音高与颤音建模几乎无益 |
| `2.0–3.0 s` | 独立保留在 `clips/`，标 **`review_short`** | 供复核时筛选短过渡句 |
| `3.0–15.0 s` | 标 **`ready`**（主力训练区间） | 涵盖完整乐句与气口，兼顾显存与 batch 效率 |
| `15.0–18.0 s` | 软缓冲区间，直接完整保留为 **`ready`** | 避免为凑 15 秒上限拆碎完整长乐句 |
| `> 18.0 s` | `--planner dp`（默认）：**仅在真实气口**（RMS `< 阈值` 持续 `≥ 150 ms`）候选集内做全局词典序 DP 选刀（依次最小化超 `18 s` 溢出 → 超 `15 s` 溢出 → `< 250 ms` 短气口数 → 谷底 RMS → 偏离 `11 s` 距离）；无真实气口时整段完整保留标 **`review_long`** | 保留完整长音，减少句尾碎片 |
| 极弱空片过滤 | 整片集成响度 `< -42.0 LUFS`（或静音）自动丢弃（`dropped_quiet`） | 过滤纯喘息、分离残噪与空片段 |
| 输出与 DAW 标记 | 默认 **`44.1 kHz / mono / 16-bit PCM WAV`**（`--subtype FLOAT` 可切 32-bit 浮点），默认写入 **`preprocessed/<group>/singing/`** 下的 `clips/`、`clips_index.json` 与 `<stem>_markers.csv`（与语音 `preprocessed/<group>/clips/` 天然隔离；Tab 分隔 Audition / Reaper Cue 标记不进入 `clips/`；`--no-markers` 可关闭） | 直接兼容主流 SVC 与 SVS 训练框架，且同源跑语音+歌声零冲突 |

### 单曲调参（用 `--dry-run` 逐项对比）

| 观察到的症状 | 推荐调整与操作 |
| :--- | :--- |
| 切片偏碎、`review_short` 过多 | 略提高 `--first-pause-ms`（如 `300 → 400`）或 `--min-length-ms`（`3000 → 4000`），先单曲 `--dry-run` 对比时长分布 |
| 轻唱段被误切，或真实气口没切开连成 `review_long` | 先查曲目底噪：轻唱被切则放低 `--threshold`（`-38 → -40`）；分离底噪偏高导致连片则收紧 `--threshold`（`-38 → -36`） |
| 免分离立体声干声变空心，或终端报 `distinct stereo content` | 检查 `clips_index.json` 的 `stereo_mix`；若左右声道为独立分轨，显式指定 `--stereo-mode left` 或 `--stereo-mode right` 分别切片 |
| 仅个别相邻两片劈开同一个词或尾音（如清擦音掉下门槛） | 用 `scripts/segment_singing.py inspect` / `revise` 对该对相邻切片局部移刀或合并 |

### 局部检查与修正切点

当声学质检（`cut_bad`）或强制对齐指向某对相邻切片时，先查边界 10 ms RMS 曲线，再预览并局部执行移刀或合刀：

```powershell
# 1. 查看相邻两片交界处的 10 ms RMS 谷底候选
python "<SKILL>/scripts/segment_singing.py" inspect --folder "<PROJECT>/preprocessed/<group>/singing" --left "<stem>_00012" --right "<stem>_00013" --window-ms 800

# 2. 预览（不带 --apply）或执行局部移刀 / 合并（合刀保留左片 ID，右片记入 removed_clips，后续编号不变）
python "<SKILL>/scripts/segment_singing.py" revise --folder "<PROJECT>/preprocessed/<group>/singing" --left "<stem>_00012" --right "<stem>_00013" --move-to-seconds 42.35 --apply
python "<SKILL>/scripts/segment_singing.py" revise --folder "<PROJECT>/preprocessed/<group>/singing" --left "<stem>_00012" --right "<stem>_00013" --merge --apply
```

- 若目标切片已存在 `.lab`，`--apply` 默认拒绝修改以防旧歌词错位；确认重跑该片歌词时追加 `--clear-stale-lab`（自动备份为 `.lab.bak`）。

---

## S5. 审核、可选歌词打标与交付（按目标模型分流）

依据训练目标和交付格式分流，仍不明确时再询问。
- **SVC** → 可选声纹初筛 → 声学质检 → 交付 WAV。
- **SVS** → 可选声纹初筛 → 实唱转写与歌词预筛 → 声学质检 → 交付 WAV 和同名纯歌词 `.lab`。

### 1. 可选声纹初筛（仅多歌手混录 / 多人音源时使用）
- 若确认仅有一人演唱且 S2 已排除合唱，可直接跳过声纹筛查。
- 若存在多名歌手混杂，复用目标歌手的兼容歌声库。需建库且没有指定参考时，由能听音的多模态子 Agent [自行选片](preprocessing.md#voiceprint-refs)，从歌声候选中选取目标本人的**清晰独唱干声**，避开和声、合唱和伴奏残留。建库时用 `voiceprint` 提取 `.npz` / `.npy` 向量后，调用 `screen_voiceprints.py --build-bank` 建立独立歌声声纹库（`<PROJECT>/voiceprints/<目标>_singing/`）。歌声筛查阈值可放宽至 `0.50`–`0.55`，减少高音、假声或强混声误判。先在 Skill 根目录预览，执行隔离时追加 `--apply`。

```powershell
python scripts/screen_voiceprints.py "<PROJECT>/preprocessed/<group>/singing" --bank "<PROJECT>/voiceprints/<目标>_singing" --embeddings "<CLIPS.npz>" --threshold 0.50
```

### 2. 缓存、SVS 歌词与分包

完成声纹筛查和切点修正后，选择一个新批次目录。可在 `--index` 后传多个索引，切片 ID 必须全局唯一。以下命令在 Skill 根目录执行。

```powershell
$Pipeline = 'scripts/singing_pipeline.py'
$Batch = '<PROJECT>/work/singing_qa/<batch>'
$Index = '<PROJECT>/preprocessed/<group>/singing/clips_index.json'
python $Pipeline prepare --mode svs --index $Index --work $Batch
```

- **SVC** 将上面的 `--mode svs` 改为 `--mode svc`，直接进入第 3 步。
- **SVS** 用[纯 ASR](automation.md)转写 `$Batch/cache_16k/` 中全部切片。保留实际唱出的改词、重复和漏唱。使用子 Agent 时，取 `--mode asr --batch` 队列的 `final/raw_asr.json` 作为下方 `--asr` 的实际路径。输出 `raw_asr.json`（ID 到文本的映射）或带 `id` 和 `asr` 的 JSONL。无词项用空字符串占位。

```powershell
# 仅 SVS，在转写完成后运行
python $Pipeline lyrics --work $Batch --asr "$Batch/raw_asr.json"
```

`lyrics` 逐项核对 ID，复用 `match_singing_lyrics.py` 的预筛规则，写入 `qa/lyrics/asr_prescreen.json`。空文本、纯标点与常见幻觉归入 `drop_non_lyric`，疑似哼唱、高重复或低字密度归入 `review_hum` 待听辨。仅 `pass_lyric` 写入 `qa/lyrics/labs/` 并进入声学质检。没有通过项时先复听预筛结果。两条路径均生成 `qa/jobs.json` 和 `qa/packs/*.json`，默认每包 35 条，音频路径相对批次目录。索引或音频发生变化时另建批次。

### 3. 声学质检
- 用 `audio_review` 听辨原速 16 kHz mono PCM16 缓存。用[调度脚本](dispatch.md)的 `--mode singing --batch <BATCH>` 读取 `qa/jobs.json`，按队列实际发出的工单执行，每包创建全新隔离子 Agent。`qa/packs/` 仅作原始分组索引。SVS 可随附歌词初稿，在 `note` 标出发音或字数差异。队列工单按包写入 JSONL，每条输出下列五个字段。
  - `id`：唯一切片编号
  - `status`：`keep` | `review` | `drop`
  - `issue`：`clean` | `bleed`（伴奏/原唱/和声残留）| `cut_bad`（起音、尾音或长音被切坏）| `artifact`（分离金属音、电音、爆音、重混响）| `non_singing`（夹杂说话、笑声、纯喘息、哼唱无词、静音）
  - `confidence`：`high` | `medium` | `low`
  - `note`：干净高信心 `keep` 留空 `""`；`review` 和 `drop` 必填原因，异常时简写定位（如 `尾音 0.3s 处轻微原唱残留`、`开头起音被切`、`歌词第2句疑漏字`）
- 由支持听音的子 Agent 逐条判定。下方为歌声专用提示词，语音联合标注入口只适用于语音 B。
  ```text
  你是歌声训练数据集（SVC/SVS）干声质检员。按原速检查干声质量与切点完整性，仅返回包含以下五个字段的 JSON 对象。
  id, status(keep|review|drop), issue(clean|bleed|cut_bad|artifact|non_singing), confidence(high|medium|low), note（keep且high时为空字符串""）。
  issue 定义：clean=纯单人干净干声且起尾完整；bleed=伴奏/原唱/和声/他人残留；cut_bad=起音/长音/尾音被切坏；artifact=分离金属音/电音/爆麦/重混响；non_singing=说话/笑声/喘息/无词哼唱/静音。
  硬约束：status 为 keep 时，必须满足 issue == clean。若用户附带 ASR 歌词初稿，仅在听到读音不符（近音错词、多音字读反）或字数增漏时于 note 简注，忽略不影响拼音/发音的同音异字。
  ```
  `User Prompt` 仅传入 `切片ID`、（SVS 分支可选）`ASR 歌词初稿` 与单条 `16 kHz mono PCM16 WAV` 音频。

### 4. 交付与人工精选

```powershell
$Results = '<QA_QUEUE>/final/results.jsonl'
python $Pipeline review --work $Batch --results $Results
# 拉起歌声复核页并在项目最外层生成按批次区分的一键启动脚本，实时写入固定 $Batch/decisions.json（关页面或点「✓ 完成并关闭」自动退出）
python "<SKILL>/scripts/review_server.py" --page "$Batch/review.html" --save "$Batch/decisions.json" --write-launcher "<PROJECT>/启动歌声复核台_<batch>.bat"
python $Pipeline export --work $Batch --results $Results --decisions "$Batch/decisions.json" --output '<PROJECT>/datasets/singing'
# 仅导出人工标星的「★ 精选」权威子集
python $Pipeline export --work $Batch --results $Results --decisions "$Batch/decisions.json" --starred-only --output '<PROJECT>/datasets/singing_starred'
```

- 队列使用 `finalize` 后的唯一汇总结果（`--results` 也可一次传多个分包结果）。脚本核对索引、原音与缓存哈希、工单、ID 全覆盖、重复项和字段约束。两次调用使用同一组结果。
- 推荐用 `scripts/review_server.py --page "$Batch/review.html" --save "$Batch/decisions.json" --write-launcher "<PROJECT>/启动歌声复核台.bat"` 拉起本地复核页，并在项目最外层 `<PROJECT>\` 生成一键双击入口（44.1 kHz 原片、按问题/分组筛选、支持 `☆/★` 标记「★ 精选」权威样本、SVS 单框点击改歌词，每改一条自动直写固定 `decisions.json`，点右上角「✓ 完成并关闭」或关页面 6 秒后服务与窗口自动退出；离线直接双击打开 HTML 时亦可点击“下载复核结果”兜底）。若已明确接受全部合规 `keep`，用 `--confirm-keeps` 替代 `--decisions <路径>`。
- 仅最终 `keep` 进入新的成品目录（传 `--starred-only` 时仅导出 `starred=true` 的精选权威子集），`wavs/` 内为 44.1 kHz 单声道 PCM16 WAV，SVS 附同名纯歌词 LAB。`summary.json` 记录时长、哈希、相对路径、`starred` 标记和排除统计。原切片、初稿和已有成品保留。

#### 从语音素材回收唱段

  1. 运行 `converge_tags.py locate-singing "<PROJECT>/work/tts_annotation/<batch>/final/results.jsonl" --preprocessed "<PROJECT>/preprocessed" --output-dir "<PROJECT>/work/singing_from_tts"`，自动把连续唱段合并还原到原时间轴并截出原始带伴奏段 `raw_spans/`（供 S2 复查）与干声母版段 `vocal_masters/*_vocal.wav`；
  2. 对 `raw_spans/` 执行 S2。通过的唱段以 `vocal_masters/<span_id>_vocal.wav` 作为基础人声，必要时重新分离。按 S3 视需要去和声，全部去混响并校验，另存为 `vocal_masters/<span_id>_singing_clean.wav`。
  3. 运行 `segment_singing.py --input "<PROJECT>/work/singing_from_tts/vocal_masters" --files <通过的 span_id 列表> --output "<PROJECT>/work/singing_from_tts/sliced"`，按 S4 重切，再按 S5 质检交付。

#### 退出码与操作记录

  - `match_singing_lyrics.py` 遵循 `0 / 2 / 1` 退出码：`0` = 全部干净通过；`2` = 已完整落盘，但存在单条样本级的 `review_*` / `drop_*` 待复核项（继续推进正常样本，不中断整批）；`1` = 阻塞性输入/配置错误。
  - 调整阈值、回退声道或修正切点时，在 `work/singing_qa/<batch>/decisions.md` 追加影响范围、原因、操作和结果。

---

## S6（可选，仅完整 DiffSinger 训练编译）：对接 `svs_downstream`（以下以 MakeDiffSinger 为例）

完成 S5 交付的 `<PROJECT>/datasets/singing/wavs/`（`44.1 kHz mono WAV + UTF-8 纯歌词 .lab`）可直接作为上游 [`openvpi/MakeDiffSinger`（`agentic` 分支）](https://github.com/openvpi/MakeDiffSinger/tree/agentic) 的标准配对输入，用于产出四层 `TextGrid`（`texts / words / phones / notes`）与 DiffSinger `transcriptions.csv`：

1. **强制对齐（TIFA）客观排雷**：将 `datasets/singing/wavs/` 送入 `MakeDiffSinger` 跑 TIFA 强制对齐与 GAME 音符提取；对中文 SVS 而言，只要对齐结果满足 `num_skipped_tokens == 0` 且自检分正常，即使 `.lab` 存在同音异字也无需返工。
2. **五维最差排名尾部筛查**：用 `MakeDiffSinger` 的 `quality_tail.py` 按 `num_skipped_tokens`、`agreement`、`confidence`、`determinacy`、`monotonicity` 五项最差名次检查尾部 5%–10% 异常切片（精准捕获真正读音错误、多音字标反、漏字或切裂首辅音的条目），剔除前保留可听证据包供复核。
