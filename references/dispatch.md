# 多 Agent 工单调度

语音纯转写、情绪联合标注、歌声筛曲、实唱转写和质检共用本流程。主 Agent 只负责调度和汇总。每个工单由全新子 Agent 完成。语音 A、B 一次标注完成后，仅将 `review` 条目列入人工复核清单。主会话只接收包号、计数、状态和路径，音频、逐条标注和详细日志保存在磁盘。

声纹建库选片在打标前进行。需要自动选片时，按[声纹建库](preprocessing.md#voiceprint-refs)派独立听音子 Agent，提供匿名候选和已知目标线索。子 Agent 将入选编号写入清单，回传数量和路径。选片直接服务于建库，无需创建语音打标队列。

## 1. 选择入口

在 Skill 根目录使用 `audio` 环境。先从用户指令和已有配置取得并发数，缺失时集中确认。每个队列用新目录，续跑直接读取原目录的 `status`。以下初始化命令按任务选一条，示例并发 3 仅作占位。

```powershell
$Q = 'scripts/annotation_queue.py'
$Work = '<PROJECT>/work/tts_annotation/<batch>'
$Slots = 3
# 语音 B（默认英文标签；需中文标签时追加 --tag-lang zh 按批次锁定）。语音 A 改用 --mode asr。--index 可一次传多个索引
python $Q init --work $Work --mode tts --index '<GROUP>/clips_index.json' --slots $Slots

# 歌声 S2。使用 make-probes 的探针及清单
python $Q init --work '<SCREEN_QUEUE>' --mode screen --probes '<PROBES>/probes_manifest.json' --slots $Slots

# SVS 由子 Agent 转写时使用。BATCH 为 singing_pipeline.py prepare 产物
python $Q init --work '<LYRICS_QUEUE>' --mode asr --batch '<BATCH>' --slots $Slots

# 歌声 S5。SVC 在 prepare 后运行，SVS 在 lyrics 后运行
python $Q init --work '<QA_QUEUE>' --mode singing --batch '<BATCH>' --slots $Slots
```

- 语音按索引校验帧数和格式，按母版哈希与起止帧去重，保护已有同名 LAB 或 `reviewed` 项。生成原速 16 kHz 单声道 PCM16 缓存，语音 B 同步预扫静音谷。语音 A、B 强制按帧数过滤不足 2 秒的切片，恰好 2 秒保留。`--min-seconds` 只能提高下限。原切片保持不变。排除原因见 `skipped.json`。
- 可选 `--initial <JSONL>` 导入已校验来源的首轮结果，语音 B 导入含 9 字段 `annotated_text`、听感描述和质检字段的联合结果。按原始 ID 确认音频和批次一致，脚本校验记录，语音只派发缺失项。使用 `--locked <JSONL>` 传入本批需要直接沿用的最终人工判定。两者使用同一输出格式、ID 互斥，只含当前入选项。语音 A 通过 `--initial` 导入的纯转写（未携带听审 `status`）会标记为 `reviewed=false`，导出时须先经复核传 `--decisions` 或显式传 `--allow-unreviewed`。已有 LAB 和已标记 reviewed 的语音保留在原位置。
- `--risk <JSON>` 仅用于歌声任务，指定需要盲听的原始 ID 数组。`--context <JSON>` 为纯转写或歌声首轮提供共享提示。语音 B 只提供匿名音频、静音谷和规则。
- `status` 中 `single_pass=true` 表示语音单次标注。

## 2. 主控循环

将 `$Work` 设为本次队列。从 `status` 核对在途工单和阶段，按空闲槽位执行 `next`，每次领取一包。

```powershell
python $Q status --work $Work
python $Q next --work $Work
```

1. `next` 返回 `pack`、`phase`、`count` 和 `task` 路径。若只返回汇总，等在途工单完成或进入交付。主控只转交路径。
2. 通过宿主的创建子 Agent 功能为该包启动新实例。使用 `spawn_agent` 时显式设 `fork_turns="none"`，每次使用唯一任务名。提示词只含下方单包指令、当前工单和规则路径。选用户指定的模型及推理强度，未指定时沿用支持实际听音的默认模型。歌声仲裁优先用已授权的同等或更强模型。需原生音频能力而宿主未提供时保留待办，报告缺项。
3. 取得宿主分配的真实 Agent ID 后立即绑定。一个 ID 在本队列只可绑定一次。每包完成后让该实例结束，后续始终重新创建实例，禁止通过继续对话、追加任务或清空摘要来复用旧实例。脚本负责检查登记，实例和上下文由宿主创建。
4. 子 Agent 完成后执行 `accept`。校验通过即释放槽位，有空位就继续领取。主控按阶段汇报计数，直接沿用脚本汇总。

```powershell
python $Q bind --work $Work --pack '<PACK>' --worker '<ACTUAL_AGENT_ID>'
python $Q accept --work $Work --pack '<PACK>'
```

创建失败、实例中断或校验失败时，先确认旧实例已结束，再执行下方命令。已绑定的工单保留唯一、合法且音频一致的结果，缺失、重复和无效项重排。未绑定的预留包整包重排。新包有独立路径和新 ID。若多包持续报同类错误，先排查格式或能力缺口，避免循环重试。

```powershell
python $Q retry --work $Work --pack '<PACK>'
```

`queue.sqlite3` 持久化阶段、在途实例、已校验记录及重试历史。主会话压缩或重启后从 `status` 的 `active` 恢复，仍在执行的继续等待，已完成的验收，确已中断的重排。状态依次为 `pending → reserved → running → validated`，未完成的旧包记为 `failed`。语音阶段为 `first → complete`。歌声阶段为 `first → blind → arbitrate → complete`，空阶段自动跳过。

## 3. 单包指令

> 只完成指定 task.json。语音 B 由你直接听原音，一次完成听感观察、强度门控、逐字转写、情绪和质检，执行工单中的 emotion_rule 和 quality_rule，同一次听辨判定去留。按 output_fields 顺序返回 9 个字段（先 description 和 intensity，再写 annotated_text），直接在 annotated_text 正文中写行内标签（默认英文 32 词基础核心词表；若 task.json 指定 tag_lang="zh" 则统一写中文 32 词表，严禁中英混用），普通说话（none 或无事件的 mild）只写原文。情绪必须综合实听声学韵律判断，禁止脱离声音凭文字或语境脑补；确认 clear/strong 时从 32 词基础核心词表选最贴近的主词不因犹豫而留空；回归平淡留空不标 [calm]/[平静]，普通换气和轻呼气不标。读取本包工单和指定规范。音频相对工单目录，使用包内匿名 ID。逐条原速完整听辨。语音打标默认每条只听一遍，听完一组立即记录结果。只有确实没听清的单条才按需重听，避免整组重复播放。按任务格式输出同目录 results.jsonl，每行一个对象（注意无截断时 cut 填 clean）。只写本包结果，不自行领取、转派或读取其他包。完成后仅回传包号、完成数和结果路径并结束。无法听音时报告失败，保留已经写好的条目。

按工单追加对应规则。所有阶段按包内 ID 一一覆盖。

| 模式 | 规则与每行输出 |
| --- | --- |
| `tts` | 按[标注规范](annotation.md#flat-tts)输出扁平 JSON，按顺序包含 id、description、intensity、annotated_text、status、speaker、cut、confidence、note。脚本派生纯文本。 |
| `asr` | id、asr、confidence，可加 status 和 note。逐字转写实说或实唱内容，无字音写空字符串。 |
| `screen` | 按[歌声 S2](singing.md)逐曲按顺序听探针，明确淘汰可早停。每曲 id、decision、confidence、note。证据不足 decision 为 null。 |
| `singing` | 按[歌声 S5](singing.md)逐片听辨，严格输出 id、status、issue、confidence、note 五个字段。 |

`confidence` 取 high、medium 或 low。

## 4. 验收与复核

- **语音 B** 采用条数与总时长双门控动态分包（每包上限 12 条、约 75 秒以内，防止多文件切换疲劳与长时情绪钝化）；**语音 A** 每包目标 20 条、约 3 分钟以内。长音频、尾包和重试包按实际数量调整。队列收齐合格结果后直接进入 `complete`。明确有问题直接 `drop`。只有确实拿不准的条目进入 [`review.csv`](annotation.md#manual-review)。两者都算已完成。
- **歌声筛曲、实唱转写和质检** 沿用独立盲听与分歧仲裁。筛曲每包最多 3 曲，实唱转写 20 条，质检 35 条。盲听包上限 15 条，仲裁包上限 8 条，筛曲仍最多 3 曲。盲听隐藏首轮结果、提示线索和歌词初稿。仲裁可对照两份候选，由新实例按原任务格式给出判定。
- 歌声前两包各抽最多 2 条，其余默认抽 4%，可设 `--rate` 与 `--seed`。风险项同时复听。随机样本有分歧时扩检同包其余项。筛曲比较决定，实唱转写比较去留和规范化正文，歌声质检比较去留和问题类型。
- 每包检查 ID 覆盖、重复和未知项、音频哈希、字段及取值。语音 B 复用 `converge_tags.py` 的记录校验，歌声复用 S5 校验。全批汇总再次核对索引、原音和缓存。所有完整结果保留在磁盘。

## 5. 汇总与交付

```powershell
python $Q finalize --work $Work
# 若已完成人工复核，先按批次校验合并复核决策（可选，生成合并后的复核页与清单，保留 $Work/final 原始快照不变）
python $Q apply-decisions --work $Work --decisions "$Work/final/decisions.json" --output "$Work/reviewed"
# 仅语音 A/B，在确认交付范围后导出到新目录（传 --decisions 直接按人工复核结果导出；纯转写未听审的 ASR 须经复核或显式加 --allow-unreviewed）
python $Q export --work $Work --decisions "$Work/final/decisions.json" --output '<PROJECT>/datasets/tts'
```

`finalize` 在 complete 后生成 `$Work/final/summary.json` 与只读原始快照。语音写入 `results.jsonl`、状态 CSV 和 44.1 kHz 原片复核页（含批次校验指纹）。人工复核写回 `decisions.json` 后，通过 `apply-decisions` 与 `export --decisions` 用同一份批次校验合并结果产出复核页、清单与成品，不改写原始 `final/results.jsonl`。语音只导出 keep 的音频和 LAB，B 同时统计标签频次。S2 入队时会把所有探针重编码为无元数据 PCM16 WAV，产出 `singing_screen.json` 供 S3 使用。SVS 实唱转写产出 `raw_asr.json` 供 lyrics 使用。S5 将 `final/results.jsonl` 传给歌声 review 和 export。
