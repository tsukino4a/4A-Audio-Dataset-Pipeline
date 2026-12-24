# 语音转写、英文行内情绪打标与人工复核

本规范承接预处理产出的 `preprocessed/<素材目录>/clips/`、`clips_index.json` 与人声母版，按训练目标与成本预算支持**纯转写（档位 A）**与**英文行内情绪标签 + 中文听感描述（档位 B）**两条路径，定义选型、双轨音源、核心词表和自定义标签、行内格式校验、并发派发、人工复核与单标准 `.lab` 交付细则。

---

**语音标注下限为 2 秒（含）**。按原 WAV 的帧数检查，档位 A、B 均在生成工单、识别或外发前跳过不足 2 秒的切片。原切片保留。使用已有外部入口时，先按同一门槛生成本批合格文件列表或缓存目录，再交给模型。物理切分后每个子段也须满 2 秒，普通句内标签分段不受此限制。

## 零、打标档位与所需能力

| 档位 | 适用训练目标 | 所需能力 | 输出产物 |
| :--- | :--- | :--- | :--- |
| **档位 A：纯转写模式** | 无情绪控制的常规 TTS 微调、纯音色克隆、纯 ASR 数据集 | `asr` | 纯逐字转写 `.lab`；明确不可用的语音丢弃，仅留真正存疑的条目待审 |
| **档位 B：英文行内标签 + 中文描述模式** | 表现力 / 情绪控制 TTS 微调 | `audio_review`，须能直接听辨原音 | 9 字段扁平 JSON（先 `description` + `intensity` 门控，再落 `annotated_text`） + 派生纯 `asr` + **唯一一套标准英文 `[tag]` `.lab`** |

- **档位 A** 每条输出 `id`、`asr` 及可选的 `status`、`note`。将 `asr` 写入 `.lab`。
- **档位 B 完整流程**：执行下文第一至第六节。

---

## 一、打标通道与静音检测

打标前将已知信息写入 `task_config.json`。仅在档位、通道授权、并发数或影响准确性的关键信息缺失时集中确认。热词和声学信息可留空。

1. **打标档位、通道与并发度**。选择档位 A 或 B 和对应通道。子 Agent 使用与用户确认的并发数，外部 API 按已授权范围和接口配额调节。
2. **档位 A 可选热词 / 专有名词清单**：易混淆的同音词、专有名词与领域惯用词（供同音拼写参考，口误照实记录）。
3. **可选声学信息**包括说话人数、重叠情况、背景噪声和混响程度，供听辨与复核使用。

按[推荐方案](automation.md)选通道。档位 A 追求批量速度时优先 Qwen 专用 API，也可由 Astra、Neon 或同等以上多模态模型直接完成。档位 B 仅调用 `audio_review`。同一名子 Agent 或同一次多模态请求直接听原音，一次输出带英文行内标签的逐字稿、听感描述和质检信息。脚本去掉 `annotated_text` 中的方括号标签，得到纯转写 `asr`。歌声质检另按[歌声规范](singing.md)执行。

本地 ASR 语种按[本地转写设置](setup.md#language)选择。

### 档位 B 的静音谷检测

队列只预先分析音频停顿，供标注者听辨片内停顿和边界。独立运行时用 `scripts/converge_tags.py prescan` 检测 `≥ 0.50 s` 的内部静音谷零交叉切点（`silence_valleys`），供听辨时参考。
  ```powershell
  & "<AUDIO_PYTHON>" "<SKILL>/scripts/converge_tags.py" prescan "<PROJECT>/preprocessed/<group>/clips" --output "<PROJECT>/work/tts_annotation/prescan_valleys.jsonl" --min-gap-sec 0.50
  ```

---

## 二、双轨音源制备与隔离原则

| 用途 | 音频规格 | 说明 |
| --- | --- | --- |
| **模型批量听辨** | 原速 **16 kHz 单声道 PCM16 WAV** 缓存副本 | 不变速、不归一化、不裁静音；仅存于本次任务的独立缓存目录 |
| **人工网页复核** | 原版 **44.1 kHz 浮点 WAV**（或无损切分段） | 网页试听禁止引用 16 kHz 缓存或升采样替代 |

- 所有源文件 SHA256、采样率与母带起止帧号一律取自原版 44.1 kHz 文件与 `clips_index.json`。
- 所有脚本、16 kHz 缓存、工单、日志、逐条 JSON 与离线复核页统一写入批次过程目录 `$Work`（即 `<PROJECT>/work/tts_annotation/<batch>/`，汇总与复核件位于 `$Work/final/`），最终自包含成品导出到 `<PROJECT>/datasets/tts/`，绝不覆盖 `preprocessed/` 原切片、旧 LAB 或人工裁定。`work/` 下的复核页与 CSV 含本机 44.1 kHz 音频绝对路径，仅本地留存，对外分享数据集时不要附带 `work/`。

---

## 三、英文行内打标与核心词表规范（档位 B）

**情绪综合实听韵律判断，禁止脱离声音凭文字、ASR 或语境脑补情绪。** 原速听完整片，综合音高起伏、重音能量、语速张力、音质变化（笑腔、哭腔、放软、紧绷、破音）与声音事件判断。先写听感摘要 `description` 与强度门控 `intensity`（`none|mild|clear|strong`），再落 `annotated_text` 行内标签。日常平淡叙述（`none`）或仅有轻微口语起伏且无声音事件（`mild`）时留空；确认存在明显情绪或语气变化（`clear|strong`）时按最贴近的主词落标，不因纠结近义词而漏标。回归平淡直接留空，禁止标 `[calm]`；普通换气不标 `[inhale]`。

### 1. 行内标签（两级词表：默认英文 32 词基础词表 + 5 词备用详细扩展，可选 `--tag-lang zh` 中文版）

直接在 `annotated_text` 中用半角方括号标注，默认英文版如 `[soft tone]慢慢说。`，可选中文版如 `[柔和]慢慢说。`。**英文版与中文版 1:1 等价**，按批次通过 `--tag-lang en|zh`（默认 `en`）锁定单一语言并在验收与导出时强制校验，严禁同批中英混用；默认优先使用下方 **32 词基础词表**（收敛高密度、避免近义分流），仅当明确要求细标时启用末尾 5 词备用扩展。未覆盖的鲜明发声特征可用简短声学词自定义（如 `[hissing inhale]` / `[trying not to laugh]`，中文批次为 `[嘶吸气]` / `[憋笑]`）。标签里不用引号，不复述正文，只描述发声特征。

#### `emotion` 基础情绪（10 个，每个分句至多 1 个）

| 中文标签 | 英文标签 | 声学含义与互斥边界 |
| :--- | :--- | :--- |
| **`开心`** | `happy` | 明亮开心、愉悦轻快（高亢爆发归 `兴奋`/`excited`；明显笑腔说话优先 `笑腔`/`laughing tone`） |
| **`兴奋`** | `excited` | 高亢活跃、音高与能量明显拉高的兴奋雀跃 |
| **`惊讶`** | `surprised` | 起音或尾音骤升、突发惊讶或震惊不可置信（慢速疑惑归 `困惑`/`confused`） |
| **`困惑`** | `confused` | 明显困惑迷茫追问（普通正常问句不标） |
| **`悲伤`** | `sad` | 明显悲伤、委屈低落、发闷或失望泄气 |
| **`愤怒`** | `angry` | 高能量强硬怒音、冲撞怒意（轻度嫌烦吐槽归 `不耐烦`/`annoyed`） |
| **`不耐烦`** | `annoyed` | 不耐烦、无语嫌烦、挫败抱怨、焦急急促反驳或催促（原 `agitated` 归入此项） |
| **`紧张`** | `nervous` | 紧张、担忧发愁、局促不安 |
| **`害怕`** | `fearful` | 明显害怕、受惊发怵退缩 |
| **`恳求`** | `pleading` | 委屈恳求、央求求饶 |

#### `delivery` 基础语气与发声方式（12 个，每个分句至多 1 个；常规发声留空）

| 中文标签 | 英文标签 | 声学含义 |
| :--- | :--- | :--- |
| **`朗读`** | `reading` | 纯声学听感为明显的朗读/念读腔（照文本逐句/逐词念读的规整节奏；可单独标注，也可与真实情绪按 1 emotion + 1 delivery 正常叠加，严禁仅凭台词像剧情、旁白或弹幕脑补） |
| **`柔和`** | `soft tone` | 明显放轻放柔、温柔轻缓或亲昵安抚语气（原 `affectionate` 归入此项） |
| **`耳语`** | `whispering` | 贴近气声的耳语悄悄话或明显气声发声（原 `breathy voice` 归入此项） |
| **`喊叫`** | `shouting` | 明显大声喊叫、吼叫抗议 |
| **`尖叫`** | `screaming` | 受惊或激动尖叫 |
| **`笑腔`** | `laughing tone` | 边笑边说、带明显笑意/笑腔（原 `amused` 归入此项） |
| **`哭腔`** | `crying voice` | 带哭腔、哽咽、发颤或重委屈鼻音 |
| **`疲惫`** | `tired voice` | 疲惫、困倦、有气无力 |
| **`模仿嘲弄`** | `mocking tone` | 捏嗓子模仿、搞怪嘲弄或戏谑调侃腔（原 `teasing` 归入此项） |
| **`急说`** | `rapid speech` | 明显连珠炮加速急说（日常稍快不标） |
| **`慢说`** | `slow speech` | 明显刻意放慢拖长 |
| **`棒读`** | `deadpan` | 刻意面无表情平直念白（棒读/冷幽默） |

#### `vocalization` 基础非语言声音事件（10 个，按听到的先后顺序写在原位置）

| 中文标签 | 英文标签 | 声学含义与边界 |
| :--- | :--- | :--- |
| **`轻笑`** | `chuckle` | 清晰短促轻笑、气笑、鼻笑、憋笑（无清晰“哈”字音不硬编字） |
| **`大笑`** | `laughing` | 独立多声大笑（有清晰“哈/呵/嘿”音节须同写字数，如 `[大笑]哈哈哈哈`） |
| **`破功笑`** | `breaking into laughter` | 绷不住突然破功笑出声（同写实听“哈/呵/嘿”声数） |
| **`叹气`** | `sigh` | 清晰叹气或明显长呼气/松一大口气（普通轻呼气留空，不另拆 `exhale`） |
| **`深吸气`** | `inhale` | 明显偏长的深吸气或大笑间换大口气（较轻的日常换气一律留空；若角色大量存在齿间思考“嘶——”且需单控，可自定义 `[嘶吸气]` / `[hissing inhale]`） |
| **`倒吸凉气`** | `gasping` | 仅用于受惊、震惊或吃痛时的急促突然倒吸凉气（普通长吸气归 `深吸气`/`inhale`） |
| **`清嗓`** | `clearing throat` | 明显清嗓子/轻咳清喉（极轻口水音/微弱清喉不标） |
| **`抽泣`** | `sobbing` | 独立抽泣、呜咽哭声 |
| **`咂舌`** | `tsk` | 明显咂舌啧声 |
| **`打哈欠`** | `yawn` | 打哈欠 |

#### 备用详细扩展词表（+5 个，默认关闭，仅当明确需要细粒度拆分时启用）

| 类别 | 中文标签 | 英文标签 | 声学含义 |
| :--- | :--- | :--- | :--- |
| `emotion` | **`好笑`** | `amused` | 觉得好笑有趣但未到明显笑腔 |
| `emotion` | **`调侃`** | `teasing` | 明显调侃逗弄、俏皮戏谑 |
| `emotion` | **`急躁`** | `agitated` | 焦急激越紧绷、急切辩解催促 |
| `emotion` | **`亲昵`** | `affectionate` | 亲昵撒娇暖意 |
| `delivery` | **`气声`** | `breathy voice` | 明显气声发声但未到贴耳耳语 |

### 2. 分句与声音事件

1. **按实际听感落标**。在分句开头标注变化，相邻同状态的分句只标一次。每个分句最多 1 个情绪和 1 个发声方式，含自定义标签最多 2 个。普通说话直接写原文。首句同样按实听判断。
2. **忠实转写**。保留原语言、口误、重复与语气词。有清晰字音的“啊、唉”等语气词直接写入正文。自然停顿用标点，拖音用 `——`。
3. **笑声与声音事件**。明显倒吸气、叹气、清嗓、笑声等写在实际发生处，如 `[gasping]`、`[sigh]`、`[clearing throat]`、`[chuckle]`。普通换气、轻呼气和微弱鼻息留空。笑声按统一口径记录：
   - **有清晰“哈/呵/嘿”音节的真实笑声**（大笑、破功笑、清晰多声笑）：**必须同时写笑声标签 + 按实际听到的声数写出“哈/呵/嘿”**（如 `[laughing]哈哈哈哈`、`[breaking into laughter]哈哈哈哈哈`），用标签切换真实笑声状态、用字数锚定时长节拍，避免孤立 `[laughing]` 与只写 `哈哈哈哈` 混用；
   - **无清晰字音的短促气笑/鼻笑/闷笑**：只写 `[chuckle]`，不硬编“哈”字；
   - **边笑边说正常台词**：写 `[laughing tone]` + 实说台词。
4. **同时判断去留**。干净完整的单人目标干声标 `keep`，本人干净清唱标 `singing`。确认切头、切尾、混入他人说话或背景人声（含游戏 NPC 配音、视频原声人声、连麦串音，即使音量比主播小也算 `speaker="mixed"`）、明显回声或重混响（含回声特效）、清晰背景音乐或游戏音效、非目标说话人、严重底噪或分离伪影时直接 `drop`（正常捏嗓搞怪、破音、大喊不视为异常）。只有听不清内容、说话人或音频可用性确实拿不准时才标 `review`，用 `note` 简述疑点。单纯听不准情绪时情绪留空。

### 3. 行内写法示例

- 普通问句只有自然尾升，写 `你怎么知道的？`
- 文字激烈但语调平稳，写 `求求你了，再给我一次机会吧。`
- 明显倒吸凉气后转为耳语，写 `我刚到。[gasping][whispering]你先别说话。`
- 实听有明显惊讶且大声喊出，写 `[surprised][shouting]你也在这里？`
- 实听带明显均匀规整的念读腔，写 `[reading]这里记载着一段古老的传说。`（若同时带明显情绪可叠加，如 `[happy][reading]他居然写了自己是最帅的。`）
- 绷不住突然发出四声清晰大笑，写 `我快绷不住了，[breaking into laughter]哈哈哈哈！`

---

<a id="flat-tts"></a>
## 四、每条音频返回 9 个字段（先听感与门控，再落标签）

标注子 Agent 和多模态 API 共用以下格式。工单回包为 JSONL，每行一个对象。下例为便于阅读展开显示。

```json
{
  "id": "c0001",
  "description": "开头音高与语速自然平稳，中间突然倒吸气后转为贴近气声的耳语。",
  "intensity": "clear",
  "annotated_text": "我刚到。[gasping][whispering]你先别说话。",
  "status": "keep",
  "speaker": "target",
  "cut": "clean",
  "confidence": "high",
  "note": ""
}
```

- `id` 沿用工单编号。**必须先写 `description`**（1–2 句中文声学听感摘要），**再写 `intensity`**（`none`、`mild`、`clear` 或 `strong`），**最后写 `annotated_text`**（带英文标签的原文），确保先观察声音再落标签。
- `status` 取 `keep`、`review`、`singing` 或 `drop`。`speaker` 取 `target`、`mixed`、`other` 或 `uncertain`。
- `cut` 取 `clean`、`head`、`tail`、`both` 或 `uncertain`（无切头切尾填 `clean`，禁止填 `none`）。`confidence` 取 `high`、`medium` 或 `low`。`note` 无事留空，有疑点时简述。
- 脚本校验行内标签和质检字段，`keep` 要求 `target` 且 `clean`，`singing` 要求 `target`。脚本从行内文本派生 `asr`、提取自定义词并统计标签。上例的纯转写为 `我刚到。你先别说话。`

独立校验命令如下。

```powershell
& "<AUDIO_PYTHON>" "<SKILL>/scripts/converge_tags.py" validate "<PROJECT>/work/tts_annotation/<batch>/final/results.jsonl" --tag-lang en
```

---

## 五、分包、并发派发与质控流程（SOP）

语音 A 和 B 均按[多 Agent 工单调度](dispatch.md)执行。主 Agent 只调度和汇总。每条语音由子 Agent 或多模态 API 完成一次标注。每包全新上下文，完成即结束。主会话只保留计数、状态和路径。

1. 用 `annotation_queue.py init` 建清单、去重、准备缓存和独立工单。档位 A 用 `--mode asr`，档位 B 用 `--mode tts`。首轮可导入已有 API 结果。
2. 按并发上限循环领取、创建新实例、绑定和验收。只对缺失或校验失败的条目另开新包。`drop` 和 `review` 都是有效结果。
3. 队列完成后执行 `finalize` 和 `export`。脚本汇总去留状态、原音复核页和导出统计。

---

<a id="api-batch"></a>
## 五-B、无状态多模态 API 批量调用模板

用 `audio_review` 直调多模态 API 时，每条音频独立请求。固定系统提示词，按接口速率与并发配额调节，遇 429 退避。换新模型先试跑 20–30 条。`cloud_audio.py --task tts` 使用下方固定提示词和匿名 ID，逐条缓存校验通过的结果，整批完成时写出 JSONL。下方模板和语音 B 标注工单共享同一条情绪判定硬规则。

**System Prompt（英文标签版，全批默认；若本批需用中文标签请传 `--tag-lang zh` 并选用下方中文版）**：
```text
你是语音数据集听辨质检与英文行内情绪打标员。按原速完整听辨音频，仅输出一个 JSON 对象。
情绪判定硬规则
情绪必须综合实听声学韵律判断（音高起伏与尾音走势、重音与能量变化、语速张力、音质变化如笑腔/哭腔/放软/紧绷/破音，以及非语言声音事件）。禁止脱离声音仅根据文字、ASR、词义、标点、话题、角色或语境脑补情绪。直接完整听原速音频，同一次听审同时完成听感观察、强度门控、逐字转写与情绪标注。
每条必须先写 description（简明声学听感），再判定偏离强度 intensity（none|mild|clear|strong），最后写 annotated_text：
- none（平淡叙述/普通问句自然尾升/正常换气）与 mild（极轻微口语起伏、可标可不标且无明确声音事件）：情绪与语气留空，不要硬塞标签。
- clear（明显情绪或特殊语气，含中度惊讶、嫌烦吐槽、委屈低落、轻快兴奋、喊叫、带笑腔等，或清晰声音事件）与 strong（强烈爆发）：必须落标，遇到近义情绪词选最贴近声音听感的主词，不要因犹豫而留空。
- 回归平淡时直接留空，禁止标 [calm]；普通换气和轻呼气不标；reading 仅用于实听带明显照读/念读腔节奏的片段（可单独标，也可与真实情绪正常叠加，严禁凭台词像剧情或弹幕脑补）；短切片聚焦主标签，不堆砌碎片标签。
规则：
1. annotated_text 直接写逐字稿和英文行内标签（标签紧贴中文正文）。保留实说字词、语气词、口误、重复与拖音（——）。有清晰字音的“啊、唉”等语气词直接写入正文。
2. 普通说话只写原文。听到明显变化时在分句开头用半角方括号标注，如 [whispering]你先别说话。相邻同状态只标一次。每个分句最多 1 个 emotion 和 1 个 delivery，含自定义标签最多 2 个。
3. 默认严格优先使用以下 32 个基础核心英文词表（附中文声学锚点与互斥边界；另有 5 个备用扩展词仅在任务明确要求时启用）：
   emotion（10 个）: happy（明亮开心愉悦；高亢爆发归 excited，带笑腔说话优先 laughing tone）, excited（高亢兴奋雀跃）, surprised（起音或尾音骤升、突发惊讶或震惊；慢速疑惑归 confused）, confused（明显困惑迷茫；普通问句不标）, sad（悲伤委屈低落、发闷或失望泄气）, angry（高能量硬重音怒音；轻度嫌烦吐槽归 annoyed）, annoyed（嫌烦无语、挫败抱怨、焦急急促反驳或催促）, nervous（紧张担忧发愁、局促不安）, fearful（明显害怕受惊发怵）, pleading（委屈恳求央求）。
   delivery（12 个）: reading（实听带明显照读/念读腔节奏：可单独标注，也可与真实情绪正常叠标，严禁凭台词像剧情/弹幕/说明脑补）, soft tone（明显放轻放柔、温柔轻缓或亲昵安抚）, whispering（贴近气声的耳语悄悄话或明显气声发声）, shouting（大声喊叫吼叫抗议）, screaming（受惊或激动尖叫）, laughing tone（边笑边说、带明显笑意/笑腔）, crying voice（带哭腔哽咽发颤或重委屈鼻音）, tired voice（疲惫困倦有气无力）, mocking tone（捏嗓模仿、搞怪嘲弄或戏谑调侃腔）, rapid speech（明显连珠炮加速急说）, slow speech（明显刻意放慢拖长）, deadpan（刻意平直面无表情棒读）。
   vocalization（10 个，按发生位置行内标注）: chuckle（清晰短促轻笑/气笑/憋笑）, laughing（独立多声大笑）, breaking into laughter（绷不住突然破功笑出声）, sigh（清晰叹气或明显长呼气/松一大口气；普通轻呼气留空不标，不用 exhale）, inhale（仅用于明显且偏长的深吸气或大笑换大口气；较轻的日常吸气/换气一律留空不标）, gasping（仅用于受惊/震惊/急促倒吸凉气；普通长吸气归 inhale）, clearing throat（明显清嗓/轻咳清喉；极轻微弱清喉不标）, sobbing（独立抽泣呜咽哭声）, tsk（明显咂舌啧声）, yawn（打哈欠）。
   核心词表未覆盖的极鲜明发声特征才可用 1–4 个小写英文词，如 [voice breaking]。标签里不用引号，不复述正文。
4. 自然停顿用标点。普通换气、轻呼气和微弱鼻息留空。明显声音事件按发生顺序写入正文，如 [sigh]、[chuckle]、[gasping]、[clearing throat]。笑声统一口径：有清晰“哈/呵/嘿”音节的真实笑声必须同时写笑声标签 + 按实际听到的声数写出“哈/呵/嘿”（如 [laughing]哈哈哈哈、[breaking into laughter]哈哈哈哈哈），无清晰字音的短促气笑只写 [chuckle] 不硬编字音，边笑边说台词写 [laughing tone] + 原文。
去留判定
干净完整的单人目标干声标 keep，本人干净清唱标 singing。确认出现切头或切尾、混入他人说话或背景人声（含游戏 NPC 配音、视频原声人声、连麦串音，即使音量比主播小也算 speaker=mixed）、明显回声或重混响（含回声特效）、清晰背景音乐或游戏音效、非目标说话人、严重底噪或明显分离伪影时直接 drop（在 note 简写原因；正常捏嗓搞怪、破音、大喊不视为异常）。只有听不清内容、说话人、边界或可用性确实拿不准时才标 review，用 note 简述疑点。仅情绪拿不准时留空情绪，保留合格干声。
仅输出以下 9 个字符串字段组成的扁平 JSON 对象（严格按此顺序与合法枚举）：
id（输入编号）, description（1–2 句中文声学听感摘要，如有背景人声/音效/回声混响须一并写明）, intensity(none|mild|clear|strong), annotated_text（带英文行内标签的逐字稿）, status(keep|review|singing|drop), speaker(target|mixed|other|uncertain), cut(clean|head|tail|both|uncertain；无截断填 clean), confidence(high|medium|low), note（无事留空，drop/review 简写原因）。
```

**System Prompt（中文标签版，传 `--tag-lang zh` 时选用）**：
```text
你是语音数据集听辨质检与行内情绪打标员。按原速完整听辨音频，仅输出一个 JSON 对象。
情绪判定硬规则
情绪必须综合实听声学韵律判断（音高起伏与尾音走势、重音与能量变化、语速张力、音质变化如笑腔/哭腔/放软/紧绷/破音，以及非语言声音事件）。禁止脱离声音仅根据文字、ASR、词义、标点、话题、角色或语境脑补情绪。直接完整听原速音频，同一次听审同时完成听感观察、强度门控、逐字转写与情绪标注。
每条必须先写 description（简明声学听感），再判定偏离强度 intensity（none|mild|clear|strong），最后写 annotated_text：
- none（平淡叙述/普通问句自然尾升/正常换气）与 mild（极轻微口语起伏、可标可不标且无明确声音事件）：情绪与语气留空，不要硬塞标签。
- clear（明显情绪或特殊语气，含中度惊讶、嫌烦吐槽、委屈低落、轻快兴奋、喊叫、带笑腔等，或清晰声音事件）与 strong（强烈爆发）：必须落标，遇到近义情绪词选最贴近声音听感的主词，不要因犹豫而留空。
- 回归平淡时直接留空，禁止标 [平静] 或 [calm]；普通换气和轻呼气不标；[朗读] 仅用于实听带明显照读/念读腔节奏的片段（可单独标，也可与真实情绪正常叠加，严禁凭台词像剧情或弹幕脑补）；短切片聚焦主标签，不堆砌碎片标签。
规则：
1. annotated_text 直接写逐字稿和中文行内标签（标签紧贴正文）。保留实说字词、语气词、口误、重复与拖音（——）。有清晰字音的“啊、唉”等语气词直接写入正文。
2. 普通说话只写原文。听到明显变化时在分句开头用半角方括号标注，如 [耳语]你先别说话。相邻同状态只标一次。每个分句最多 1 个情绪和 1 个语气，含自定义标签最多 2 个。
3. 默认严格优先使用以下 32 个基础核心中文词表（另有 5 个备用扩展词仅在任务明确要求时启用）：
   情绪（10 个）: 开心（明亮开心愉悦；高亢爆发归 兴奋，带笑腔说话优先 笑腔）, 兴奋（高亢兴奋雀跃）, 惊讶（起音或尾音骤升、突发惊讶或震惊；慢速疑惑归 困惑）, 困惑（明显困惑迷茫；普通问句不标）, 悲伤（悲伤委屈低落、发闷或失望泄气）, 愤怒（高能量硬重音怒音；轻度嫌烦吐槽归 不耐烦）, 不耐烦（嫌烦无语、挫败抱怨、焦急急促反驳或催促）, 紧张（紧张担忧发愁、局促不安）, 害怕（明显害怕受惊发怵）, 恳求（委屈恳求央求）。
   语气（12 个）: 朗读（实听带明显照读/念读腔节奏：可单独标注，也可与真实情绪正常叠标，严禁凭台词像剧情/弹幕/说明脑补）, 柔和（明显放轻放柔、温柔轻缓或亲昵安抚）, 耳语（贴近气声的耳语悄悄话或明显气声发声）, 喊叫（大声喊叫吼叫抗议）, 尖叫（受惊或激动尖叫）, 笑腔（边笑边说、带明显笑意/笑腔）, 哭腔（带哭腔哽咽发颤或重委屈鼻音）, 疲惫（疲惫困倦有气无力）, 模仿嘲弄（捏嗓模仿、搞怪嘲弄或戏谑调侃腔）, 急说（明显连珠炮加速急说）, 慢说（明显刻意放慢拖长）, 棒读（刻意平直面无表情棒读）。
   声音事件（10 个，按发生位置行内标注）: 轻笑（清晰短促轻笑/气笑/憋笑）, 大笑（独立多声大笑）, 破功笑（绷不住突然破功笑出声）, 叹气（清晰叹气或明显长呼气/松一大口气；普通轻呼气留空不标）, 深吸气（仅用于明显且偏长的深吸气或大笑换大口气；较轻的日常换气一律留空不标）, 倒吸凉气（仅用于受惊/震惊/急促倒吸凉气；普通长吸气归 深吸气）, 清嗓（明显清嗓/轻咳清喉；极轻微弱清喉不标）, 抽泣（独立抽泣呜咽哭声）, 咂舌（明显咂舌啧声）, 打哈欠（打哈欠）。
   核心词表未覆盖的极鲜明发声特征才可用简短中文声学词自定义，如 [嘶吸气]、[破音]。标签里不用引号，不复述正文。
4. 自然停顿用标点。普通换气、轻呼气和微弱鼻息留空。明显声音事件按发生顺序写入正文，如 [叹气]、[轻笑]、[倒吸凉气]、[清嗓]。笑声统一口径：有清晰“哈/呵/嘿”音节的真实笑声必须同时写笑声标签 + 按实际听到的声数写出“哈/呵/嘿”（如 [大笑]哈哈哈哈、[破功笑]哈哈哈哈哈），无清晰字音的短促气笑只写 [轻笑] 不硬编字音，边笑边说台词写 [笑腔] + 原文。
去留判定
干净完整的单人目标干声标 keep，本人干净清唱标 singing。确认出现切头或切尾、混入他人说话或背景人声（含游戏 NPC 配音、视频原声人声、连麦串音，即使音量比主播小也算 speaker=mixed）、明显回声或重混响（含回声特效）、清晰背景音乐或游戏音效、非目标说话人、严重底噪或明显分离伪影时直接 drop（在 note 简写原因；正常捏嗓搞怪、破音、大喊不视为异常）。只有听不清内容、说话人、边界或可用性确实拿不准时才标 review，用 note 简述疑点。仅情绪拿不准时留空情绪，保留合格干声。
仅输出以下 9 个字符串字段组成的扁平 JSON 对象（严格按此顺序与合法枚举）：
id（输入编号）, description（1–2 句中文声学听感摘要，如有背景人声/音效/回声混响须一并写明）, intensity(none|mild|clear|strong), annotated_text（带中文行内标签的逐字稿）, status(keep|review|singing|drop), speaker(target|mixed|other|uncertain), cut(clean|head|tail|both|uncertain；无截断填 clean), confidence(high|medium|low), note（无事留空，drop/review 简写原因）。
```

**User Prompt（单条动态）**：
```text
切片ID：<id>
静音谷参考（可选）<silence_valleys>
<音频：16 kHz mono PCM16 WAV>
```

---

<a id="manual-review"></a>
## 五-C、人工复核

`final/review.csv` 只收录 `status=review` 的条目。用 `final/review.html` 对照备注试听 44.1 kHz 原片，例如核实听不清的片段、难以判断的切口或按标签抽查情绪归类。页面包含全批全部条目并默认展示「全部」，可按状态 Tab（`待复核` / `保留` / `★ 精选` / `剔除` / `唱段` / `仅看已改`）或顶部标签分类筛选。其中点击右侧星标 `☆/★` 可将高质量条目设为**精选**（`starred: true`，自动联动置为 `keep`；改回非 `keep` 状态自动取消），代表人工核定的**绝对权威样本**（优先级高于普通 `keep`），用于收集完美数据集、优先保送训练或挑选固定参考音。

需要用户在浏览器直接修改状态或文本并自动写回项目固定路径时，用 `scripts/review_server.py` 启动轻量本地服务，并在**项目最外层 `<PROJECT>\` 生成按批次区分的一键双击启动脚本**（如 `<PROJECT>\启动复核台_<batch>.bat`，单批项目可简写 `<PROJECT>\启动复核台.bat`），方便用户后续随时双击接着审：

```powershell
$Work = "<PROJECT>/work/tts_annotation/<batch>"
python "<SKILL>/scripts/review_server.py" `
  --page "$Work/final/review.html" `
  --save "$Work/final/decisions.json" `
  --write-launcher "<PROJECT>/启动复核台_<batch>.bat"

# 复核完成后按批次校验合并并导出全部 keep（保留 $Work/final 原始快照不变，summary.jsonl 透传 starred 字段）
python "<SKILL>/scripts/annotation_queue.py" export `
  --work "$Work" `
  --decisions "$Work/final/decisions.json" `
  --output "<PROJECT>/datasets/tts"

# 仅导出人工标星的「★ 精选」权威子集（完美数据集）
python "<SKILL>/scripts/annotation_queue.py" export `
  --work "$Work" `
  --decisions "$Work/final/decisions.json" `
  --starred-only `
  --output "<PROJECT>/datasets/tts_starred"
```

- 歌声复核页（`work/singing_qa/<batch>/review.html`）同样可用 `scripts/review_server.py --page ... --save "$Batch/decisions.json" --write-launcher "<PROJECT>/启动歌声复核台_<batch>.bat"` 启动并在项目最外层生成快捷入口（只需生成 `.bat` 不立刻拉起时加 `--only-launcher`）。
- 页面每改一条自动实时写入 `--save` 指定的固定 JSON（仅合并人工改动字段并附批次指纹，防止旧快照覆盖新结果）；若写盘失败，服务保持运行并提示重试或下载备份；确认落盘后用户点击右上角「**✓ 完成并关闭**」或关闭浏览器标签页（6 秒刷新宽限期后），Python 服务与启动窗口自动退出，随后通过 `annotation_queue.py export --decisions` 导出。

语音 B 在验收时将 `cut=head/tail/both` 或 `speaker=mixed/other` 直接归为 `drop`，即使同时填了 `review`。若说话人或切口为 `uncertain` 且没有已确认的质量问题，归为 `review`。置信度只作记录，声纹沿用标注前的筛选结果。

仅 `keep` 导出训练用 WAV 和 LAB（传 `--starred-only` 时仅导出 `starred=true` 的精选权威子集；全量导出时 `summary.jsonl` 也会保留 `starred: true` 供下游优先采纳）。英文行内标签原样保留，由脚本统计频次。回收唱段见[歌声规范 S5.4](singing.md)。

---

## 六、标准交付、整理统计与人工复核导入

### 1. 过程目录与成品目录分层
- **过程与复核目录（`$Work = <PROJECT>/work/tts_annotation/<batch>/`，仅本地留存，交付后可归档或清理）**：
  - 队列根目录含 `task_config.json`、`cache_16k/`、`prescan_valleys.jsonl`、`packs/` 和 `queue.sqlite3`。下述只读汇总快照与 `results.jsonl` 位于 `$Work/final/`（合并人工复核后可另存 `$Work/reviewed/`）；
  - `summary.csv`（UTF-8 BOM）及 `keep.csv` / `review.csv` / `singing.csv` / `drop.csv` 分流清单；
  - **44.1 kHz 原音离线复核网页** `review.html`（展示英文 `[tag]` 正文与中文 `description`，直读原版 44.1 kHz 音频或无损切分段）与 `summary.json`。
- **最终自包含成品目录（`<PROJECT>/datasets/tts/`，可直接送入训练）**：
  - `wavs/`：1:1 成对的 `44.1 kHz mono FLOAT WAV` 与唯一一套同名 UTF-8 `.lab`（英文 `[tag]` + 原文）；
  - `summary.jsonl`（含原始 `annotated_text`、派生纯 `asr`、中文 `description` 与 `audio`/`lab` 相对路径）及可选 `tag_statistics.json` / `.md`。

### 2. 本地分类与统计（可选）
```powershell
# 统计 datasets/tts/ 内 1:1 成对标签频次（默认写入 datasets/tts/tag_statistics.json 与 .md，错误/告警使用相对路径）
python "<SKILL>/scripts/converge_tags.py" stats "<PROJECT>/datasets/tts"

# 按情绪将成品整理到新目录（默认安全复制并同步目标 summary.jsonl，保留原 datasets/tts/ 清单完整；仅显式加 --move 时搬移）
python "<SKILL>/scripts/converge_tags.py" organize --source "<PROJECT>/datasets/tts/wavs" --destination "<PROJECT>/datasets/tts_by_emotion" --manifest "<PROJECT>/work/diagnostics/relocation_tts.json"
python "<SKILL>/scripts/converge_tags.py" organize --manifest "<PROJECT>/work/diagnostics/relocation_tts.json" --apply
```
- `converge_tags.py organize` 按最终英文 emotion 标签分类整理（支持全部 14 个核心 emotion 词），默认先预览再执行，**默认成对复制**并生成与新目录匹配的 `summary.jsonl`（原目录成品与清单保持完好；仅显式传 `--move` 时搬移）。复核导入使用下节的增量复制流程。
- `converge_tags.py stats` 默认使用内置核心词表按 `emotion` / `delivery` / `vocalization` / `custom` 分组统计，并自动检出残留 `[pause]` 或词中微标签告警。
- 若需对核心情绪桶做跨包一致的固定原型提纯，或对高频笑声（如 `[laughing]`）做二级细分，详见[同桶提纯与大桶二次细分](refinement.md)，先运行 `scripts/prototype_picker.py` 预筛候选并挑定声音原型。

### 3. 复制到 `audio-labeler/data` 进行人工复核
将指定素材组的候选切片增量复制到 `audio-labeler/data`，保留原件。用户指定移动时按指定范围移动。

按完整素材目录名和原文件名一一映射。
```text
preprocessed/<完整素材目录>/clips/<完整素材目录>_p01_00001.wav
    → audio-labeler/data/<完整素材目录>/<完整素材目录>_p01_00001.wav
```

- **导入范围**。复制指定 `clips/` 内现存的全部 WAV，包括短片、长片和未标注片段。随附已有同名 LAB，空 LAB 原样保留。
- **保护已有复核结果与归档/丢弃状态**：逐文件只补缺失项，已有音频与人工 LAB 绝不覆盖；补入前检查 `audio-labeler` 的 `archive/` 与 `trash/`，相同源切片已在其中时默认不再复制回 `data`；同名内容冲突保留目标并记录冲突。
- **校验与汇报**。复制前盘点，复制后核对文件大小、SHA256 和原件路径。分别记录原件和副本路径，报告补入数量、目标目录、跳过项与冲突项。
