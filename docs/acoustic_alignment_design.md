# 声学强制对齐与字幕排版算法设计规范 (Acoustic Alignment & Typography Design)

本文档归档 NikoKara 工作区核心声学对齐算法、音素时长正则化、音素后验仲裁与 W3C JLReq 注音排版编译的完整工程设计与数学边界。

---

## 1. 声学强制对齐架构与模型流水线

### 1.1 模型基座与音素映射体系
- **微调模型**：全面采用针对歌声与卡拉OK微调的 `NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn` 模型（基于 Meta MMS 300M Wav2Vec2 CTC 架构）。严禁使用通用语音 ASR（如 Whisper）替代歌声对齐模型。
- **音素映射规范**：
  - 输入歌词基于结构化元数据（`mono_lyrics_db.py`）中的汉字与注音假名，建立单字与假名/音素的 1:1 绝对映射，严禁直接使用汉字送模。
  - **日语音素归一化**：助词「へ」（text 为 `"へ"` 或 ruby 为 `"へ"` / `"え"`）统一映射为纯元音 `"e"`，避免清辅音 `/h/` 搜寻漏检；主题标记助词「は」统一映射为 `"wa"`。
  - **英文 CMUdict 语音学 G2P**：通过 `scripts/en_g2p.py` 进行 CMUdict 词典查询与规则回退，严禁正字法字母逐字充当伪音素。音素映射为声学真实的拉丁音素单元（双元音融合 `AW→au`, `EY→ei`, `OW→ou`, `AY→ai`, `OY→oi`；辅音映射 `DH→d`, `TH→s`, `L→r`, `V→b`, `NG→n`；剔除静音字母）。摩拉记账统一以 G2P 音素单元为口径。歌手特殊发音经数据层 ruby 逃逸口覆盖。

### 1.2 全轨统一时序事件表
- 主唱 `MONO_LYRICS` 与和声伴唱 `BACKING_LYRICS` 按物理参考时间 $t_{\text{ref}}$ 归并构建统一全局事件时序表 `all_events`。
- **宽容声学摩拉时长期望包络**：
  - 主唱乐句（Lead Lines）：$D_{\text{env\_max}} = \min(16.0, \max(12.0, M \times 0.85 + 5.0\text{s}))$，$t_{\text{env\_limit}} = t_{\text{ref}} + D_{\text{env\_max}}$。
  - 和声伴唱（Backing Lines）：$D_{\text{env\_max}} = \min(16.0, \max(6.0, M \times 0.85 + 5.0\text{s}))$。

---

## 2. 宏块全局发射矩阵与联合维特比解码架构

### 2.1 Pass 1: 宏块全局发射矩阵切片 (Macro-Chunk Global Emission Slicing)
- **宏块划分与感受野缓冲**：
  - 基于真实结构间奏（$\text{est\_gap} \ge 10.0\text{s}$）将全曲事件划分为大宏块（Macro-Chunks）。
  - 每个宏块扩展 1.50s 感受野前导与后置声学缓冲，单块仅执行 1 次模型前向推理，生成对数发射概率张量 $\mathbf{E} \in \mathbb{R}^{T \times C}$。彻底废除单句微切片咬字削顶与 Anti-Pinning 经验回退重算。
- **多轨正交解耦与对位抗串音机制（Multi-Track Orthogonality & Antiphonal Anti-Bleed）**：
  - **伴奏垫声正交**：针对背景持续铺垫的和声垫（Independent Harmony Pad），主唱切片右界不受和声截断，仅受后续主唱起唱点（$\le next\_lead\_onset - 0.05\text{s}$）与摩拉包络约束；
  - **对位应答防泄流钳位（Antiphonal Anti-Bleed Clamping）**：当和声属于接续呼应或同词复述伴唱（起音位于当前主唱末尾与下一主唱之间，如「大好き（大好き！）」或「ねぇ（そんなに）」）时，主唱衰减搜索上限与 Pass 2.5 重仲裁上限必须受后续伴唱起音严格钳制（$max\_search\_end \le next\_backing\_onset + 0.05\text{s}$），严禁主唱尾音侵入对位伴唱时窗造成虚假长音膨胀；
  - **呼应段落主副歌角色仲裁（Call & Response Role Arbitration）**：严禁机械根据文本括号划分主从轨道。当括号内文本音节数显著多于括号外（如 $\ge 12$ 字符 vs $\le 6$ 字符），或括号外词汇属于短促呼号（如「ギューギュー！」）而括号内为完整主旋律句（如「ギュって！ギュっギュっ！お兄ちゃん！」）时，必须判定为 LRC 录入倒置，在数据层执行主副角色归位。
  - 和声乐句独立受后续主唱（$\le next\_lead\_onset - 0.05\text{s}$，跨轨重叠容忍度严格为 0）与后续和声约束，严禁逆向侵入主唱声学边界。

### 2.2 宏块级联合主唱维特比解码 (Joint Lead-Sequence Viterbi)
- **联合解码铁律**：严禁按行独立切片解码。每个宏块的全部主唱行 token 序列按演唱顺序拼接后，对宏块发射张量 $\mathbf{E}$ 执行单次维特比强制对齐，行边界由全局最优路径自动非重叠划分，杜绝因 LRC 锚点不可靠导致的跨行侵占。
- **显式声学边界数据层逃逸口与子段切片架构**：
  - 当宏块内存在和声串音或复杂长拖腔导致联合维特比路径回折时，在 `mono_lyrics_db.py` 中通过字级 `(char, ruby, (start, end))` 或摩拉级显式边界标记。
  - 引擎按显式行位置将宏块内未钉死主唱行自动切分为连续子组（`lead_groups`），各子组仅在其前后边界对应的发射矩阵子窗口上执行联合维特比解码，严禁以宏块全量发射张量对子集 token 序列强制对齐。
  - 钉死行行首与前行释音间隙必须 $\le 0.35\text{s}$（或间隙处为真实静音）。

### 2.3 行间无语音仲裁 (Inter-Line No-Speech Arbitration)
- **搜索窗口与判定**：以行解码起音为中心 $\pm 1.2\text{s}$ 搜索无语音区（人声茎 RMS $\le -26\text{dBFS}$ 持续 $\ge 0.12\text{s}$，或 CTC blank 主导帧）。静默终点即后继行起音硬下限、静默起点即前行释音硬上限，仲裁结果落盘为 `silence_floor` / `silence_cap_after`。
- **静默起点左界防侵入机制**：搜索窗口左界严格防侵入：$w_0 = \max(0.0, b_0 - 1.2\text{s}, a_{\text{onsets}}[-1] + 0.05\text{s})$；前行释音硬上限 `silence_cap_after` 仅当静默起点满足 $g_0 \ge a_{\text{onsets}}[-1] + \min(0.10\text{s}, M_{\text{last}} \times 0.10\text{s})$ 时生效，严禁将末字辅音闭塞音误当行间静默反向压碎句尾。
- **宏块连续唱段防断截机制**：宏块切分严格遵循乐理真实间奏（$\text{est\_gap} \ge 7.0\text{s}$），严禁凭单块时长上限在连续演唱段落（$\text{est\_gap} < 4.0\text{s}$）中途切断宏块。
- **后行起音硬上限机制**：前行软尾释放延伸的硬上限严格锁死在后接行的实际声学解码起音（$\le next\_lead\_onset - 0.05\text{s}$），严禁使用 $\max(\text{raw\_onset}, t_{\text{ref}})$。

### 2.4 跨静默抢拍连唱吸收机制 (Cross-Silence Anacrusis Absorption)
- **现象规律**：流行唱法中后继行首摩拉常被抢拍连唱进前行尾音窗口，句内停顿后再续唱余下部分。
- **摩拉级拓扑双证据判决**：
  1. 后继行存在完整摩拉区间起点 $\le g_0$ 且终点 $\le g_1 - 20\text{ms}$，且静默后仍有后继行摩拉起点 $\ge g_1 - 50\text{ms}$（跨静默分段拓扑）；
  2. 静默前摩拉区间中点 RMS 有声（$> -26\text{dBFS}$），严格互斥无声的早吸（early-latch）伪路径。
- 双证据同时成立时，该静默判定为句内停顿，严禁落盘 `silence_floor` / `silence_cap_after` 压制抢拍摩拉。

### 2.5 间奏起音 CTC 假设仲裁 (Interlude Onset-Arbitration)
- 当 RMS 提前窗口使维特比首 token 起音钉在切片窗口左界（$\le t_{\text{wav\_start}} + 0.10\text{s}$）时，执行 CTC Loss 双假设仲裁：
  - 候选 A（早窗口 $[t_{\text{wav\_start}}, t_{\text{win\_end}}]$）与候选 B（LRC 锚点晚窗口 $[t_{\text{ref}}, t_{\text{win\_end}}]$）全行 token 序列打分；
  - 仅当 $\text{loss}_B / \text{帧} < \text{loss}_A / \text{帧} \times 0.90$ 时采用晚假设并重新解码该行，免疫 Demucs 伴奏残留谐波误触发。

---

## 3. 自然物理衰减释放与时长借还正则化

### 3.1 Pass 2: CTC 后验概率与双证据门控释放
- **词内过渡音节（`[0 .. N-2]`）**：受摩拉硬上限严格约束（1-mora $\le 1.70\text{s}$, 2-mora $\le 2.20\text{s}$, 单字 $\le 3.00\text{s}$），防止词内音素弥散。
- **句尾终结字（`[N-1]`）双证据门控释放**：
  - 摩拉生理上限以内：纯 RMS 能量衰减判定（40ms 滚动窗，10ms 步长，较峰值衰减 -14dB 或达到 -34dBFS 本底，连续 80ms 确认释放）。
  - 超出生理上限进入拖腔延展区（绝对上限 6.00s 或下一主歌起唱前）：每帧必须同时满足「RMS 未衰减」且「CTC 后验持续证据」——全音素集合 $P(y_t \in \text{seq}) \ge 0.10$ 且连续 $\ge 80\text{ms}$。0.80s 无合格证据即释放于最后证据段终点 $+0.15\text{s}$。严禁句尾分支禁用 CTC 后验纯信 RMS，多音素 token 取全音素序列集合证据。

### 3.2 摩拉感知两遍双向时长借还正则化 (Mora-Aware Two-Pass Borrowing Regularization)
- **视觉底限模型**：$min\_dur_j = \max(base\_min\_dur, M_j \times mora\_min\_dur)$（$base\_min\_dur = 0.125\text{s}, mora\_min\_dur = 0.10\text{s}$）。
- **真静音/换气门卫 (Intra-Line Silence Guard)**：波形 RMS 连续 $\ge 0.20\text{s}$ 跌破 $-34\text{dBFS}$ 时判定为换气间隙并将前字释音端点捕捉至衰减边界；其余连续发音状态下保持 $t_{\text{end}}[i] \equiv t_{\text{start}}[i+1]$（$gap = 0$）。
- **token 内再起音谷审计 (Intra-Span Re-Articulation Valley Audit)**：
  - 针对借还泄流输出后的最终 token span 进行凹陷相对阈值审计：token 自身 90 分位包络 $-10\text{dB}$、谷长 $\ge 0.30\text{s}$、谷后 $\ge 3$ 有声帧确认再起音。
  - 检出谷时，前 token 释音捕捉至谷起点、后 token 起点锚定至再起音点，暴露间隙封顶 $0.40\text{s}$。
- **两遍双向借还机制**：发音块内部双向借用满足 $min\_dur$，双向泄流满足 $max\_dur$ 摩拉上限；分段间隙超过词内阈值（0.35s）或词间阈值（0.40s 且无真静音）自动紧缩。

### 3.3 Pass 2.5: 行尾时长债务回借重分配 (Tail Duration-Debt Redistribution)
- **签名检出**：行尾连续 $\ge 2$ 个 token 被钳在 $base\_min\_dur \pm 5\text{ms}$ 即触发重分配。
- **重分配算法**：
  1. 健康摩拉中位时长排除钳位 token 计算；
  2. 仅回收显著膨胀 token（超出 $1.8\times$ 健康摩拉份额且 $> 0.12\text{s}$）；
  3. 剩余欠账通过物理能量验证的行尾释放右移清偿（右移区间内 RMS $> -38\text{dBFS}$ 有声占比 $\ge 30\%$，硬约束下行起音 $-0.05\text{s}$）；
  4. 重摊后全 token 单调、$min\_dur / mora\_cap$ 双向夹紧，`mora_timings` 等比重 derive。未检出签名的行保持比特级零漂移。

### 3.4 Pass 2.5b: 音素后验边界重仲裁 (Phoneme-Posterior Boundary Re-Arbitration)
复用宏块发射矩阵，执行免前向推理的帧级后验仲裁：
1. **长音三元组边界失均**：句尾三 token 跨度 $\ge 2.5\text{s}$ 时，以均值化音素集合质量（和 $\div$ 音素数）取证据游程；游程间隔 $> 0.40\text{s}$ 且双侧质量趋零（$< 0.08$）时执行诚实间隙分裂（间隙写入 `acoustic_gaps` 豁免断言 3）；否则以右侧唯一音素强证据起点（非共享音素 $P \ge 0.15$ 持续）重锚边界（位移 $> 0.35\text{s}$ 生效）。
2. **行尾软尾重锚定与延伸**：以最长集合证据游程（集合和 $\ge 0.08$, blank $< 0.70$, 桥接 $\le 0.15\text{s}$）重锚并延伸；不可归因浊音尾（全音素 max $P$ 趋零但 blank $< 0.50$ 且 RMS 有声）允许 mush 延伸（硬上限 $+1.2\text{s}$）；延伸上限为 $\max(\text{下行 raw onset}, \text{下行 LRC 锚点}) - 0.05\text{s}$。
3. **和声回声起点 Latch**：首音素声母签名（$P \ge 0.25$）+ 集合均值 $\ge 0.15$ 的首个持续游程重锚起点，并均分首 token 与次 token 跨度。

---

## 4. 逐假名独立 `\kf` 编译与 W3C JLReq 排版算法

### 4.1 摩拉级细分与逐假名编译
- **细分切片持久化**：维特比解码保留音素级切片 `c_spans`，根据罗马音-假名映射为每个平假名（摩拉）独立计算毫秒级起止时间戳，结构化存储于 `aligned_full.json` 的 `mora_timings`。
- **注音层逐假名独立编译**：ASS 注音层（`KTV_Ruby_Active`）严禁将多假名打包为单 `\kf` 标签，必须按各摩拉真实物理时长编译为逐假名独立 `\kf` 序列（如 `{\kf12}こ{\kf14}こ{\kf52}ろ`）；主字层汉字保持单一字符平滑擦色（`{\kf78}心`）。

### 4.2 W3C JLReq 注音排版与防冲突引擎
- **Mono-ruby 1:1 映射**：注音与单汉字严格 1:1 锚定。
- **1~2 假名布局**：单假名居中；双假名字号为正文 50%（主唱 62px vs 124px，和声 32px vs 64px）实现等宽对齐。
- **3 假名及以上排版三道防线**：
  1. **悬挂配额（Overhang Allowance）**：允许向左右相邻非假名字符或边缘单侧悬挂最多 0.5 个注音字宽（主唱 $\le 31\text{px}$，和声 $\le 16\text{px}$）；
  2. **自适应水平压缩（Adaptive Condensation `\fscx`）**：若超出允许悬挂配额，按比例启用 ASS `\fscx` 水平压缩，压缩下限严格截断至 $70\%$；
  3. **亲字微距字距补偿（Parent Tracking Expansion）**：若在 $70\%$ 极限压缩后注音仍超出安全边界，自适应扩展亲字字间距（$\Delta$），杜绝相邻注音发生空间重叠。
- **标点伴随擦色**：前置标点赋予 4cs 瞬时擦色并继承后字延迟；后置标点赋予 4cs 瞬时擦色并继承前字完成时间；未分类前缀表记字符按前置标点继承 4cs 擦色，严禁死白留滞。
