# 同桶提纯与大桶二次细分（可选精修阶段）

当首轮语音 B 打标完成后，如需进一步提升**同标签声学一致性**（消除跨包标准漂移）或对高频大桶（如笑声 `[laughing]`）做**二级子标签细分**，按本规范执行。

---

## 一、固定原型同桶提纯（`bucket-audit`）

跨包提纯方向保持一致的核心前提：**同一个情绪桶拆出的所有子包，必须共用完全同一套固定声音尺子**，严禁无原型盲洗大桶（无原型时容易受包内极端大嗓门影响，将中度好样本误杀剥标）。

### 1. 统一方向参考组（按桶固定，跨子包完全复用）
- **标准正例（`audit_anchors[tag]`，建议 1 条标准中度 + 1 条清晰较强）**：
  - 共同锚定该标签的方向与力度区间；其中 **「标准中度」即该桶的及格下限**（不要全选极端咆哮/爆笑，也不要在指令里放宽成“比中度正例更温和也可保留”）。
- **普通说话基准（`neutral_anchors`，全角色共用 1 条）**：
  - 选 1 条平稳自然的普通说话，锚定无情绪对照线。
- **桶内专属反例（`audit_negative_anchors[tag]`，可选）**：
  - 若在挑选候选时正好听到明显不该属于该桶的“水货/错桶”样本，可勾选 **「反例 · 非本桶」** 并在展开的备注栏写一句原因（如“只是声音大不是嫌烦”“带明显情绪不是平淡念稿”）。

### 2. `prototypes.json` 各字段的下游用法（严禁漏用）
主 Agent 读取 `<output>/prototypes.json` 与 `anchors_16k/` 后，按以下规则逐项消费：

| 字段 | 含义 | 下游执行动作 |
| :--- | :--- | :--- |
| `excluded_buckets` | `{ "<tag>": "review" \| "drop" }` 用户一键排除的误标小桶 | **不送提纯**。`"review"` 将该桶全部切片状态转为 `review`（移入待复核、移出训练集，**绝不剥标塞回普通说话**）；`"drop"` 将该桶全部切片标为 `drop` 直接剔除。 |
| `neutral_anchors` | 全局普通说话基准（1 条） | 附入每个待提纯子包作为 `neutral` 参考音；若含非空 `note` 须一并写入参考说明。 |
| `audit_anchors[tag]` | 该桶正例原型（`medium` / `strong`） | 仅对有正例原型的桶执行同桶提纯，该桶所有子包复用完全相同的正例参考音与 `note`；未挑原型的桶自动跳过保持原样。 |
| `audit_negative_anchors[tag]` | 该桶专属反例/硬负例（可选） | 若存在，**必须**随正例与普通基准一并附入该桶每个子包，并**逐字透传 `note` 备注**，明确标出“为何此类声音不算本桶”。 |
| `subsplit_anchors[tag]` | `{ "<子类名>": [...] }` 大桶二级细分原型 | 见第二节，对该桶按全套子类原型音（含各自 `note`）做多分类替换，保留原文与 `哈` 字声数。 |
| `edited_labs` | 用户在挑选台顺手行内修改的 `.lab` 清单（`id`, `original_text`, `new_text`, `source_lab`） | 优先落盘应用（可运行 `prototype_picker.py --output <output> --apply-edits` 原子写回 `.lab`，并同步更新 `summary.jsonl`），以用户亲手改过的标注为准，不再被提纯覆盖。 |

### 3. 分包规则与标准 `bucket-audit` 工单模板
- 对准备用于微调控制的目标标签桶执行——**同时包含 `emotion`（情绪）、核心 `delivery` 语气（如 `reading`、`soft tone`、`whispering`、`shouting`、`laughing tone`、`mocking tone` 等）以及需清洗/细分的 `vocalization`（如 `laughing`、`chuckle`）**，仅跳过无标签平淡语音与未选原型的桶。
- **动态参考预算与多反例自动配比（主 Agent 自动计算时长，不强制用户手删反例）**：
  - 单包总上限：**固定参考音 + 待审切片合计 ≤ 14 条且 ≤ 75 秒**。
  - **常规范围（参考音总计 ≤ 6 条且总时长 ≤ 25 秒）**：全部固定参考音直接附入每包，待审预算按 `min(10, 14 - 参考条数)` 条、且 `≤ (75 - 参考总秒数)` 秒动态排包。
  - **反例偏多（参考音 > 6 条或总时长 > 25 秒）**：主 Agent 自动将每包**音频参考总时长控制在 ≤ 25 秒（约 5–6 条）**：
    1. 必带：该桶正例（`medium` / `strong`）+ 1 条全局普通说话基准（`neutral`）；
    2. 桶内反例按**「有 `note` 备注优先 → 备注原因去重覆盖不同坑点 → 时长偏短（2.5–5s）优先」**自动挑出 2–3 条最典型音频附入子包；
    3. 其余未附音频的反例不浪费：将其 `note` 合并提炼成 1–2 句文字排雷条款写入工单 `rule`（零音频时长开销），且这些反例切片本身已由用户亲耳否决，不再保留原标签（按反例处理或转 `strip`/`relabel`）。
- **防确认偏误**：送审工单中隐藏首轮标签，仅附匿名音频与用于长句定位的纯文本/分句焦点（`focus` / `offset`）。
- **中性直评，严禁堆叠“护犊子/疑罪从留”话术**：不要在提示词里写“比中度正例温和也可 keep”或“拿不准保持 keep”，正常对照正反例客观裁定即可。本步核心是情绪/语气一致性提纯，不必重做细粒度声学质检，但遇到上游漏网的明显脏音频可直接 `drop`。

**标准工单 `rule` 模板（主 Agent 直接复用，按桶填入目标标签、简明定义及参考音说明）**：
```text
你正在执行固定原型同桶提纯任务（目标标签：<target_tag>；声学定义：<target_def>）。
先按顺序原速听完本包固定参考音：
- 正例原型（medium / strong，其中 medium 为本桶清晰度及格线；附人工备注 note）
- 普通说话基准（neutral，无情绪对照线；附人工备注 note）
- 桶内反例（negative，若有则附人工备注 note，明确标注为何不属于本桶）

再逐条原速听候选音频（长句仅审 focus 所在分句段），综合音高、重音能量、语速张力与音质，客观比较候选与正例、普通基准及反例的接近程度（禁止凭文字内容推断，禁止因同包内其他样本嗓门更大而误杀达标样本）。

按以下标准四选一裁定（正常直评，拿不准是否真有该情绪时不要硬保 keep）：
- keep：声音气质与正例同类，且清晰度达到 medium 正例水准，留在本桶；
- relabel：有清晰情绪/语气/声音事件，但明显偏离本桶正例、属于其他标签，在 label 中直接给出 32 词基础词表（或已启用的 5 词扩展词表）内最贴切的正确英文标签（不加括号，如 annoyed→mocking tone、reading→soft tone、gasping→inhale），下游回写时将原标签直接替换为该新标签；
- strip：听感接近普通说话基准或桶内反例，或明显弱于 medium 正例、缺乏明确目标特征，剥除本标签（保留合格干声）；
- drop：无需专门细检音质，但若发现上游明显漏网的他人/NPC 背景人声、清晰背景音效、明显回声/重混响或明显截断，直接标 drop 并在 note 写明原因。

每条输出一行扁平 JSON（UTF-8，不输出参考音记录）：
{"id":"c0001","description":"简明中文声学对比（说明更靠近正例、普通基准还是反例）","decision":"keep|relabel|strip|drop","label":"","confidence":"high|medium|low","note":""}
```

**裁定直接生效于主库并同步主复核台（由主 Agent 执行）**：
- `keep`、`strip`、`drop` 直接生效：`strip` 剥除原标签并保留合格干声，`drop` 从主库移出并在 `note` 记录原因。
- `relabel`：目标标签存在固定原型时，主 Agent 将指向该目标桶的 `relabel` 拼成轻量二验包，用目标桶自己的正例/基准原型核验一次（通过写新标签，未通过降级为 `strip`）；目标标签无固定原型时，直接应用新标签并在 `note` 记录变更。
- **写回主库并保留原始队列快照**：应用 `edited_labs` 时先用 `prototype_picker.py --output <output> --apply-edits` 校验 `.lab` 原文一致并同步更新 `summary.jsonl`（支持 `--output-dataset <new_dir>` 先生成新版本再切换）；随后将本轮全部生效改动（`excluded_buckets`、`bucket-audit` 与 `subsplit`）原子写回成品库（更新 `.lab`、移除 `drop`/`review` 项、同步 `summary.jsonl` 并重跑 `converge_tags.py stats`）。过程目录保留 `$Work/final/results.jsonl` 原始队列快照不变，合并后的复核页与清单写入独立复核目录（如 `$Work/reviewed/`，或配合 `annotation_queue.py apply-decisions`），按批次通过 `<PROJECT>/启动复核台_<batch>.bat` 统一审核。

---

## 二、大桶二次原型细分（`subsplit`，如笑声细分）

首轮统一将笑声粗收进 `[laughing]`、`[breaking into laughter]`、`[chuckle]`（带清晰字音的笑声按真实声数写 `哈哈/呵呵/嘿嘿`）。若某个角色笑声样本量大、笑法多样，按以下 4 步二次细分：

1. **按量定类（结合 5% 拟合线）**：
   - 先用 `prototype_picker.py` 预筛出 20–30 条多样性样本抽听，确认角色高频出现的 **2–4 种截然不同表现**。子类名**支持任意自定义中文或英文**（例如笑声可自定义 `爽朗大笑` / `鹅叫爆笑` / `气笑`，或英文 `laughing` / `bursting out laughing` / `breathy laughter`；Fish S2-Pro 原生支持中文自然语言控制标签）。不需要的默认预设可在前端芯片上点 `×` 删除。
   - 确保每个拟拆子类预期可凑够稳定拟合规模（结合按需增强可接近或达到训练集 5%）；偶发怪笑留在主标签 `[laughing]` 中，不拆过碎。
2. **亲耳定子原型尺子**：
   - 为每个目标子类挑选 **2 条 2.5–6.5 秒典型原型音频**（共 4–8 条，约 15–20 秒）。
3. **固定原型多分类替换**：
   - 仅抽取包含 `[laughing]` / `[breaking into laughter]` 的切片，按 **≤ 10 条 / ≤ 60 秒** 拆包，每包最前附完全相同的全套子原型音频。
   - 多模态子 Agent **只替换方括号内的笑声标签名**，严禁改写原本的逐字稿或“哈/呵/嘿”的字数（如 `[laughing]哈哈哈哈` → `[bursting out laughing]哈哈哈哈`）。
4. **占比核验**：
   - 回写后使用 `fish-s2-pro-lora` 的 `prepare_data_aug.py --dry-run` 检查各子笑声占比，过稀缺子类（`< 8` 条）合并回 `[laughing]`。

---

## 三、智能候选预筛策略与原型挑选前端

面对几百至上千条切片，**不要把全量音频扔进前端大海捞针**。统一用 `scripts/prototype_picker.py` 先在本地按声学特征预筛出每桶 `16 ~ 24` 条高代表性候选，再启动交互式挑选前端：

### 候选预筛 3 层过滤策略
1. **硬质检与黄金时长窗过滤**：
   - 仅从 `keep` / 成品切片中挑选时长 **`2.5s ~ 6.5s`** 的片段（太短情绪铺展不足，太长作为固定参考浪费 token）；
   - 优先单标签纯净句（尽量避开一句内多段情绪大反转的复合句）；若有 `intensity` / `confidence` 记录，正例优先 `high` + `clear/strong`，平淡负例优先 `none`。
2. **情绪/笑声正例桶：3 分位分层 + 声学多样性采样（每桶默认 `20` 条）**：
   - **标准中度带（RMS 能量 P35–P65，约 7 条）**：锁定“标准中度正例”；
   - **清晰偏强带（RMS 能量 P65–P92，约 7 条）**：锁定“清晰较强正例”；
   - **声学多样性带（基于能量 + 频谱质心 + 过零率 + 动态波动做最远点采样 FPS，约 6 条）**：专门用于捕捉大桶内不同声学风格（例如笑声桶里自动把爽朗大笑、高能爆笑、气声漏气笑、短促干笑各自抓出代表）。
3. **平淡负例池（默认 `12` 条）**：
   - 仅从无标签切片中，筛选声学特征（RMS 能量、频谱质心、动态波动）最靠近全库中位数的 Top-12，保证自然平稳而非死板。

### 启动挑选前端命令

`prototype_picker.py --input` 支持**零拷贝直读复核库**（直接传入 `work/tts_annotation/<batch>/final` 目录或其中的 `review.html` / `summary.csv` / `results.jsonl`，自动叠加同目录 `decisions.json` 并直读 `preprocessed/` 原音频，**严禁为了跑原型挑选复制整批 WAV 副本**）；也兼容已导出的 `datasets/tts` 目录。

```powershell
# 推荐：零拷贝直读复核库（自动叠加 decisions.json，直接引用 preprocessed/ 原音）
& "<AUDIO_PYTHON>" "<SKILL>/scripts/prototype_picker.py" `
  --input "<PROJECT>/work/tts_annotation/<batch>/final" `
  --output "<PROJECT>/work/prototypes" `
  --per-bucket 20 `
  --write-launcher "<PROJECT>/启动原型挑选台.bat"

# 也支持已导出的 datasets/tts，并可按需指定标签子集（如笑声细分或核心情绪）
& "<AUDIO_PYTHON>" "<SKILL>/scripts/prototype_picker.py" `
  --input "<PROJECT>/datasets/tts" `
  --output "<PROJECT>/work/prototypes" `
  --tags "laughing,annoyed,sad,surprised" `
  --per-bucket 24 `
  --write-launcher "<PROJECT>/启动原型挑选台.bat"
```

**运行与保存方式（轻量本地服务 + 项目最外层一键 `.bat` 快捷入口）**：
- 首次拉起时传入 `--write-launcher "<PROJECT>/启动原型挑选台.bat"`，会在角色项目最外层自动生成一个 UTF-8 双击启动脚本（用 `%~dp0` 相对定位，方便用户分多次随时双击继续挑）；只需生成 `.bat` 不立刻启服务时可加 `--only-launcher`；
- 用户每勾选一条，后端实时原子写入固定路径 `<output>/prototypes.json` 并自动把选中的音频转码为 16 kHz mono PCM16 放入 `<output>/anchors_16k/`；
- 用户点右上角「**✓ 完成并关闭**」或直接关闭浏览器标签页（6 秒 F5 刷新宽限期后），Python 进程与控制台窗口自动退出，不留后台残留；Agent 直接读取 `<output>/prototypes.json` 进入下游提纯/细分。
- 如确需离线单文件浏览，可追加 `--prepare-only --export-html <preview.html>`；下载的 `prototype_selections.json` 可用 `--output <output> --apply-selections <json>` 转为同一份 `prototypes.json` 与 `anchors_16k/`。

最终 `<output>/` 下交付物：
- `prototypes.json`：含 `neutral_anchors`（全局平淡负例）、`audit_anchors`（同桶提纯正例：`medium` / `strong`）、`audit_negative_anchors`（桶内专属反例/硬负例：`negative`）、`subsplit_anchors`（大桶细分各子类原型）、`excluded_buckets`（`{ "<tag>": "review" | "drop" }`，用户一键标记的误标小桶处置映射——下游将这些桶内切片统一转为 `review` 待复核或 `drop` 剔除出训练集，**绝不直接剥标塞回普通说话**）与原件路径映射；
- `anchors_16k/`：自动转码好的 16 kHz mono PCM16 WAV 原型文件，可直接附入后续同桶提纯或二次细分工单包。
