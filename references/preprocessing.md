# 本地音频整理、母版标准化、说话人筛选、切割与声纹初筛规范

语音第 1–6 步使用本规范。歌声 S1 复用第 1–2 步，S3 复用第 3 步的基础人声导入，再按[歌声规范](singing.md)处理。外部工具见 [README](../README.md#config)。

## 目录结构契约

```text
RAW/
  多段素材_a1b2c3/
    多段素材_a1b2c3_p01.mp4
    多段素材_a1b2c3_p01.m4a         完整抽取音轨
    多段素材_a1b2c3_p02.mp4
    多段素材_a1b2c3_p02.m4a
    source.json
  单条素材_d4e5f6/
    单条素材_d4e5f6.m4a             原输入已是音频，直接引用
    source.json
preprocessed/
  preprocess_manifest.json
  多段素材_a1b2c3/
    多段素材_a1b2c3_p01_vocal.wav
    多段素材_a1b2c3_p01_singing_clean.wav   歌声 S3 去混响母版
    多段素材_a1b2c3_p01_exclusions.json
    多段素材_a1b2c3_p02_vocal.wav
    多段素材_a1b2c3_p02_exclusions.json
    clips_index.json                  语音切片索引
    clips/                            语音候选切片（44.1k FLOAT WAV）
      多段素材_a1b2c3_p01_00001.wav
      多段素材_a1b2c3_p01_00001.lab   人工复核/就地打标时可选生成
    suspected_other/                  语音声纹初筛移出项（按需生成）
    singing/                          歌声切片子树（跑歌声模式时自动生成，与语音零冲突）
      clips_index.json
      多段素材_a1b2c3_p01_markers.csv
      clips/                          歌声候选切片（44.1k PCM16 WAV）
      suspected_other/                歌声声纹初筛移出项（按需生成）
```

所有候选切片同处 `clips/`，类别记在 `clips_index.json`。每个文件在两轮切割后按母版时间统一排序编号一次；删除或移出候选后保留其余文件原编号，空缺记入 `removed_clips`。

---

## 第一步：RAW 原始素材整理

新导入媒体默认复制到 `<PROJECT>/RAW` 保留原件（用户明确要求移动时才移动）；已在 `RAW` 的原地整理。每组素材建 `<短名称>_<6位hash>` 目录（同组多文件共用目录与 hash，末尾加 `_p01` / `_p02`；单文件省略序号后缀）。

```powershell
python "<SKILL>/scripts/prepare_sources.py" compact "<PROJECT>/RAW"
python "<SKILL>/scripts/prepare_sources.py" compact "<PROJECT>/RAW" --apply
```

- hash 取原始分组名称的 SHA256 前 6 位，每目录独立维护 `source.json` 并核验完整文件 SHA256；碰撞立即停止、失败自动回滚。

---

## 第二步：无损提取完整音轨

```powershell
python "<SKILL>/scripts/prepare_sources.py" extract --input "<PROJECT>/RAW" --output "<PROJECT>/preprocessed"
```

- 按各组的 `source.json` 抽轨留在 `RAW` 同目录同 stem：优先 FFmpeg 流复制（AAC/ALAC → `.m4a` 等），无法流复制时解码为无损 FLOAT WAV；音频原件直接引用。
- 校验源流与抽轨时长差 `≤ 0.1 s`（拒绝自动猜测多音轨视频），写入 `source.json` 与 `preprocessed/preprocess_manifest.json`。保留原始信号与静音，所有下游坐标统一以完整音轨样本 0 为起点。

---

## 第三步：人声分离与母版标准化（统一干声输入标准）

**契约输出**：`preprocessed/<素材目录>/<stem>_vocal.wav`（**44.1 kHz 单声道 32-bit FLOAT WAV**，帧数与完整抽轨解码结果严格一致，**严禁提前裁静音或多人区间**）。

1. **常规需分离音源**：调用 `separation` 对 `RAW` 完整音轨分离干声，放入任意临时/导出目录 `<SEPARATED_VOCALS_DIR>`（文件名匹配 `<stem>_vocal.*` / `<stem>_vocals.*` / `<stem>.*` 或含 `vocal` 字样）。若原音含明显房间混响或直播回声，可在分离后追加一次 `dereverb` 再导入母版；偶发特效回声片段则留待第 7 步听审直接 `drop`。
2. **统一标准化纳管为母版**：调用 `prepare_sources.py import-vocals`（自动校验时长差 `≤ 0.1 s`、帧数、有限值与非静音，并原子写出 `44.1 kHz mono FLOAT WAV`；如未先跑 `extract` 会自动补抽）：
   ```powershell
   python "<SKILL>/scripts/prepare_sources.py" import-vocals --input "<PROJECT>/RAW" --output "<PROJECT>/preprocessed" --vocals-dir "<SEPARATED_VOCALS_DIR>"
   ```
3. **原音已干净免分离**：直接传 `--clean-raw` 无损转为标准母版：
   ```powershell
   python "<SKILL>/scripts/prepare_sources.py" import-vocals --input "<PROJECT>/RAW" --output "<PROJECT>/preprocessed" --clean-raw
   ```

---

## 第四步：单人活动检测与排除区间（统一 `.rttm` / JSON 输入标准）

**契约输出**：同目录 `<stem>_exclusions.json`（基于未改动人声母版时间轴，不裁音频）。

1. **运行外部说话人日志工具**：调用 `diarization` 处理 `<stem>_vocal.wav`，产出以下任一**统一格式**：
   - 标准 **NIST `.rttm`**；
   - JSON 列表 `[{"start": 0.5, "end": 4.2, "speaker": "SPK_00"}, ...]`（亦兼容含 `segments` / `speaker_segments` 键的 JSON 或 `.jsonl`）。
2. **生成排除区间**：
   ```powershell
   python "<SKILL>/scripts/speaker_exclusions.py" "<PROJECT>/preprocessed/<group>/<stem>_vocal.wav" "<PREDICTION.rttm|json>" --policy single --speech-padding-seconds 1
   ```
3. **单人纯净音源**：确认无外人与重叠时，可在第五步显式传 `--no-speaker-filter` 跳过本步。

### 策略与边界规则
- 默认 `--policy single`：仅保留恰好一个匿名编号活动区间，前后各扩展最多 `1 s` 并避开多人重叠前后 `0.25 s`（`--guard-seconds`）；对非重叠边沿，若 30 ms 边界仍在发声（`≥ -40 dBFS`），自动沿无重叠安全走廊延展最多 `4 s`（`--energy-extend-seconds`）至连续 `≥ 250 ms` 静音谷底，避免模型漏检造成句尾硬切。
- 匿名编号按输入文件重置，不直接等同真实人物身份；仅在用户明确指定时使用 `--policy primary --target-speaker speaker_N`。

---

## 第五步：换人分区、整场响度对齐与两阶段自然停顿切割

```powershell
python "<SKILL>/scripts/segment_vocals.py" --input "<PROJECT>/preprocessed/<group>" --threshold -40 --min-length-ms 4000 --first-pause-ms 400 --second-pause-ms 200 --min-seconds 1 --max-seconds 16 --target-seconds 12 --residual-gap-ms 500
```

- **换人分区与整场响度对齐**：在排除区间补集内按 `speaker_segments` 划分轮次，相邻不同匿名编号在前后段中点（向下取整）划界；停顿切割与留量严禁跨越换人边界或排除禁区。切分前在内存中仅基于单人有效发声区做一次整场线性响度对齐（不修改磁盘 `*_vocal.wav` 母版）。
- **两阶段切割参数**：

| 参数 / 情况 | 默认行为 |
| :--- | :--- |
| 整场单人响度对齐 | 默认开启（`--no-loudness-norm` 可关）：按单人有效区测 BS.1770-4 积分响度，整场统一线性对齐至 `-20.0 LUFS / -1.0 dBTP`（正向增益上限 `+12 dB`），保留场内耳语到大喊真实动态并稳定 `-40 dBFS` 切割尺度 |
| RMS 门槛 / 窗口 | `-40 dBFS`（40 ms 窗 / 10 ms 步长） |
| 短音频（`≤ 16 s`） | 不按内部停顿拆句，按换人分区仅清首尾 `≥ 250 ms` 静音并遵守排除区间 |
| 首轮停顿 / 留量 | `min_length = 4000 ms`、`first_pause_ms = 400 ms`、片内残余静音 `≥ 500 ms` 清理、前后留量 `120 / 200 ms` |
| 二轮拆分（仅 `> 16 s`） | 仅在 `≥ 200 ms` 真实停顿的能量谷底切向目标 `12 s`；无安全停顿标 `review_long` 保留、绝不硬切 |
| 边界防硬切守卫 | 默认开启（`--no-boundary-cut-guard` 可关）：贴近排除墙/换人界且边界 30 ms 仍在发声时，向内回退至最近 `≥ 150 ms` 真实停顿谷底；无停顿可退的残缺断词直接丢弃记入 `discarded_boundary_cut_intervals` |
| 最短时长与拼接 | `< 1 s` 丢弃；`1 ≤ 时长 < 2 s` 标 `review_short`，仅保留在候选池，跳过语音标注；禁用跨静音拼接；默认关闭弱声恢复 |

**短片检查**　`--min-length-ms 4000` 只约束首轮停顿检测。换人分区、清理 500 ms 残余静音和边界回退都可能产生更短的片段。语音切片实际下限由 `--min-output-seconds` 控制，默认 1 秒。[调度队列](dispatch.md)和随附标注入口只对满 2 秒的语音做标注。初始化时可用 `--min-seconds` 提高下限。按原采样率核对帧数，44.1 kHz 下 88,200 帧起入选。标注后物理拆分的子段也须满 2 秒。

输出统一写入同目录 `clips/` 与 `clips_index.json`；重复运行要求源指纹、排除 JSON 与参数一致，保护已有 LAB。

---

## 第六步：声纹初筛与疑似外人隔离（统一 `.npz` / `.npy` 向量标准）

常规单目标预处理在所有文件切片完成后、打标前执行一次。`screen_voiceprints.py` 用 `numpy` 计算相似度并原子隔离疑似外人。向量维度 D ≥ 16。

<a id="voiceprint-refs"></a>
### 1. 由 Agent 选参考音频并建库

先核对 `<PROJECT>/voiceprints/<目标名>/` 里的 `embeddings.npy`、`references.json` 和 `config.json`。目标相同、声纹模型和特征空间兼容时直接复用。需要建库时优先使用已指定的参考音频，缺少或不足时按以下流程自动补选。

1. **找候选**。从已切好的 `clips/` 和 `clips_index.json` 中优先选边界完整、无重叠、来自不同时间位置的片段。结合已知目标、已确认的本人片段和说话人检测结果缩小范围。
2. **试听选片**。目标明确且有原生听音能力时，主 Agent 派一名全新隔离的多模态子 Agent 原速试听匿名候选，挑出至少 3 条互不重复、声线一致、清晰自然的目标本人语音，优先每条 5–15 秒。避开截断、串音、音乐、明显噪声与分离伪影。候选不足就换一组补选。主 Agent 只接收数量和清单路径，用户无需挑片、剪切、搬文件或逐条确认。
3. **处理不确定情况**。多人素材中若现有线索无法确定要保留谁，提供简短匿名试听选项，只请用户指认目标，随后由 Agent 继续选片。若当前模型不能听音，先找可用且已授权的听音能力或已确认的本人样本。多人素材中不能只凭出声时长认定目标。
4. **提取与建库**。将选中的匿名编号映射回原始 WAV。已有同模型的候选 `.npz` 时，把选中的实际键名写为 `selected.json` 数组，如 `["c001.wav","c007.wav","c012.wav"]`。`--names` 只选这些向量。若跨目录或未提取向量，Agent 生成 `selected.txt`，每行一个选中 WAV 的绝对路径，使用本机 `voiceprint` 配置提取参考向量。内置适配器支持 `--list-file`，按文件名索引，重名时在工作目录用唯一别名准备副本并保留映射。

以下两种建库方式选一种。命令在 Skill 根目录执行，示例中的文件名、模型路径和模型标识按实际配置替换。

```powershell
# 已有按文件名键控的候选向量
python scripts/screen_voiceprints.py --build-bank --embeddings "<CLIPS.npz>" --names "<WORK>/selected.json" --bank "<BANK>" --model-name "<MODEL_ID>"

# 仅提取选中的参考音频，以下示例使用 ONNX
python adapters/extract_voiceprint.py --backend onnx --model "<MODEL.onnx>" --list-file "<WORK>/selected.txt" --output "<WORK>/refs.npz"
python scripts/screen_voiceprints.py --build-bank --embeddings "<WORK>/refs.npz" --bank "<BANK>" --model-name "<MODEL_ID>"
```

`--build-bank` 也接受按参考顺序排列的 `(N, D)` 矩阵 `.npy`。建库时脚本自动做 L2 归一化并计算参考间的余弦相似度。若 `low_similarity_warning` 为真，先核查选片是否混人、向量与文件名是否对应，有问题时由 Agent 换片后另建库，核实后再筛查全批。

### 2. 提取切片向量并执行筛查
用**同一声纹模型**提取 `<素材目录>/clips/*.wav` 的 `.npz`（按键控推荐，无顺序风险）或按 `clips_index.json` 顺序排列的 `(N, D)` `.npy`，执行预览或隔离：

```powershell
python "<SKILL>/scripts/screen_voiceprints.py" "<PROJECT>/preprocessed/<素材目录>" --bank "<PROJECT>/voiceprints/<目标名>" --embeddings "<CLIPS.npz|npy>" --apply
```

- 逐条计算与参考库最高 3 项余弦均值（`top3_mean`），默认 `--threshold 0.60`（含 1–2 s 短片；歌声或特殊声线可放宽至 `0.50–0.55`）。
- `< threshold` 移至同级 `suspected_other/`，同步更新 `clips_index.json` 的 `removed_clips` 与 `voiceprint_screening` 并保留原编号空缺。已有筛查或已有 `.lab` 时默认保护不重移。
