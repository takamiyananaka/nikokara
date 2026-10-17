# AGENTS.md

## Repository Overview
- **Workspace Nature**: NicoKara (ニコカラ) and 纯K (Chun K) KTV projection video production workspace.
- **Purpose**: End-to-end production pipeline for karaoke videos featuring smooth character-by-character color wiping subtitles (`\kf`), high-fidelity audio tracks, and projection-ready MP4 containers.
- **Python Version**: Python 3.13.1.
- **Code Standards**: All Python scripts in `scripts/` must strictly comply with `D:\AAAstudy\developmentSpecifications\python-specification.md` (`pathlib.Path`, explicit `utf-8` encoding, PEP 604 `X | None`, PEP 585 `list[str]`, Google-style docstrings, `argparse`, no bare `except:`).

## Core Governance & Workflow Rules
- **Prioritize Open Source**: Always research and reuse mature GitHub open-source tools first (e.g., UVR5/Demucs v4, NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn + torchaudio, pykakasi/fugashi, FFmpeg/libass). Custom development is strictly restricted to thin orchestration glue and requires explicit justification and user approval.
- **Git Version Control & Snapshot Rollback Redline**: 每次重大代码重构、对齐算法调试或实验性特性开发前，必须确保当前工作区拥有清晰的 Git 提交检查点（Atomic Commit）或专用分支。一旦改动未达预期或发生效果劣化，严禁依赖人工逐行修改“肉眼人肉回退”，必须使用 `git restore .` / `git checkout` 干净、毫秒级一键回退至已验证的稳定基线。
- **Anti-Whack-A-Mole 15-Minute / 2-Attempt Circuit Breaker (打地鼠式盲目调试熔断机制)**: 针对单句或局部对齐瑕疵的优化，严格执行“双循环熔断器”：若连续 2 次修改未解决问题，或单项优化累计耗时超 15 分钟且引发关联句时间轴抖动，必须**强制触发熔断终止**。立即执行 `git restore .` 瞬间回滚，严禁在错误代码上递进叠加更多启发式经验垫片。熔断后转向开源标杆调研或向用户发起精准技术方案选型（主动提议 `grill-me`）。
- **Zero-Regression Baseline Assertion (时间轴基线无损回归门禁)**: 在调整任何对齐逻辑前，必须导出当前全曲 `aligned_full.json` 作为快照基准（Baseline）。改动后必须执行全曲时间戳差分比对（Diff Assertion）：除明确声明修复的目标句外，全曲其余既有合格句起止声学漂移必须 $\le 40\text{ms}$，非目标句的误伤率必须严格为 0。未通过无损回归门禁前严禁生成 ASS 字幕。
- **Data-Driven Isolation Policy (数据驱动配置隔离与核心算法冻结原则)**: 核心对齐算法（MMS CTC 声学发射矩阵与双遍借还正则化）全局冻结；严禁在核心算法代码中为特定歌曲的特例行硬编码魔数或私有能量门限。所有特异性微调（如交叠和声起止约束、超长尾音共鸣保护）必须严格收敛于数据配置层（如 `mono_lyrics_db.py` 句级/字级结构化元数据补丁）。
- **Human-in-the-Loop Gatekeeping**: Stop before taking creative, irreversible, or long-running execution steps. Always present a concise next-step plan and wait for explicit user confirmation ("通过" / "确认") before proceeding.
- **Autonomous Specification Maintenance & Evolution**: Strictly enforce the [Autonomous Specification Maintenance & Evolution Protocol](#autonomous-specification-maintenance--evolution-protocol-规范自主动态运维协议). AI must proactively codify validated rules, aggressively prune stale directives, and trigger the Post-Task Hook before delivering any task without waiting for human prompts.
- **60-Second Standardized Preview & Benchmark Gatekeeper**: Before launching full-length video synthesis on multi-minute songs, the pipeline must generate a strictly standardized **60-second (1 minute)** preview clip (covering intro floating typography fadeout, 3-dot countdown, and dual-line continuous wiping handovers) accompanied by machine-vision frame assertions. Full rendering proceeds only upon explicit user approval ("通过" / "确认"). Unapproved historical preview assets are automatically pruned, while user-confirmed benchmark versions are permanently locked and retained.

## Autonomous Specification Maintenance & Evolution Protocol (规范自主动态运维协议)

本协议是统领当前工作区所有 AI Agent 自治行为的底层元准则。AI 必须将“规范自进化与动态修剪”作为每次任务交付的前置反射动作，彻底终结依赖用户人工提醒的被动模式。

### 1. 核心自进化双法则 (Dual Evolutionary Laws)
- **法则一：新规主动提炼归纳（Active Codification Redline）**
  - **触发条件**：任何一次代码重构、声学对轴调试、视觉排版调整、算法优化或工程流程确立中，一旦形成了经过验证的最佳实践、临界参数（如切片前瞻区间、声学能量比阈值、字体坐标）或硬性约束，即刻触发。
  - **强制动作**：AI 必须在当前任务收尾阶段（Definition of Done），自主将新规则提炼为结构化、无歧义、参数化、可量化执行的工程条目，物理持久化写入当前工作区根目录下的 `./AGENTS.md`。严禁将规则仅停留在聊天回复中，严禁等待用户主动提出“写入规范”才被动执行。
- **法则二：旧规主动审计修剪（Obsolescence Pruning Redline）**
  - **触发条件**：伴随每一次新规提炼或工作流重构同步触发。
  - **强制动作**：AI 必须以同等优先级全面审查 `./AGENTS.md` 全文，强力剔除所有已失效、被新方案完全替代、存在潜在语义冲突或产生冗余噪音的陈旧条款（包括旧版微切片时长、废弃的校准表机制、失效的切片前瞻公式等）。确保 `./AGENTS.md` 始终维持高信噪比与单一可信来源（Single Source of Truth），严禁新旧规则混杂并存或任由文档恶性膨胀。

### 2. 交付前自检钩子（Post-Task Hook & Gatekeeper）
所有工程任务在向用户输出最终交付结论前，AI 必须在内部强制执行以下三步闭环检查，缺失任何一步均视为交付门禁未通过：
1. **[Diff Check] 新规落盘自检**：本次任务是否催生了新的工程参数、边界约束或协作约定？若有，是否已物理落盘写入 `./AGENTS.md`？
2. **[Prune Check] 旧规清理自检**：本次变更是否使 `./AGENTS.md` 中的某些已有条款、数据或路径失效？若有，是否已彻底删除并理顺上下文？
3. **[Self-Assertion] 交付附注声明**：在最终交付说明的末尾，必须显式附带规范运维自检结果（说明本次物理修改了 `./AGENTS.md` 的哪些条款；或明确判定“本次任务未产生新规则与失效旧规，无需改动规范”）。

### 3. 反被动与反膨胀绝对红线（Negative Redlines）
1. **严禁被动等待**：任何以“用户未要求写入规范”为由遗漏规范同步的行为，均被判定为系统性交付缺陷。
2. **严禁弱化措辞**：条款编写严禁使用“建议”、“可酌情”、“尽量”等软性字眼，必须使用“必须”、“严禁”、“严格”等具备可执行判定的确定性动词。
3. **严格限定作用域**：操作作用域严格限定于当前工作区相对路径下的 `./AGENTS.md`，严禁越界修改外部全局指令或关联外部历史路径。

## Toolchain & Ecosystem Architecture
1. **Stem Separation**: **UVR5 / Demucs** (Extracts `instrumental.wav` and clean vocal stem; run on-demand).
2. **Acoustic Forced Alignment**: **NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn + torchaudio Wav2Vec2 CTC** (Japan7/yohane standard) anchored to human-timed `.lrc` sentence boundaries.
3. **NLP Tokenization & Furigana**: **pykakasi / fugashi** generating a structured review table (JSON / Python DB) for human inspection/correction of atypical readings (gikun/ateji).
4. **ASS Subtitle Synthesizer**: Native generator producing dual-line alternating layouts with BIZ UDGothic 124px / 62px Mono-Ruby typography and progressive `\kf` tags.
5. **Video Synthesizer & Codec Engine**: **FFmpeg 7.1** (`libass`, `libx264`, `aac`) located via `imageio_ffmpeg` or system PATH.

## Directory Structure Conventions
```
nikokara/
├── AGENTS.md                  # Authoritative governance rules & production specs
├── README.md                  # Project overview & usage guide
├── projects/                  # Individual song workspaces
│   ├── _template/             # Standard boilerplate for new songs
│   └── <song_slug>/           # Project folder per song
│       ├── song_meta.json     # Song metadata & audio mode config
│       ├── 01_audio/          # original.(flac|mp3), vocal.wav, instrumental.wav
│       ├── 02_lyrics/         # lyrics.lrc, timing.ass, aligned_full.json
│       ├── 03_video_bg/       # pv_bg.mp4 or cover.jpg / ambient_bg_1080p.png
│       └── 04_output/         # Rendered production MP4 files, preview/ clips & locked_versions.json
└── scripts/
    ├── align_with_mms_karaoke.py   # MMS Karaoke Wav2Vec2 CTC acoustic forced alignment engine (yohane/NextFire)
    ├── mono_lyrics_db.py           # Structured review table for tokens and mono-ruby furigana
    ├── generate_aligned_ktv_ass.py # ASS generator with dual-line alternating layout & acoustic alignment
    ├── make_ambient_bg_full.py     # 1080P full-height ambient background generator
    ├── render_synced_clips.py      # Micro-clipping preview generator for fast QA
    ├── analyze_preview_frames.py   # Machine-vision automated frame assertion tool
    ├── build_ktv_video.py          # FFmpeg video synthesizer CLI with smart background adaptation
    ├── verify_ass_integrity.py     # ASS subtitle integrity & layout collision validator
    ├── verify_production_mp4.py    # Production MP4 container, FastStart & stream validator
    ├── separate_vocals.py          # Demucs v4 HTDemucs stem separation engine
    ├── verify_acoustic_alignment.py # Automated CI acoustic alignment invariant validator
    ├── verify_timeline_regression.py # Automated CI timeline drift & zero-regression baseline validator
    └── new_song.py                 # Scaffold new project from _template
```

## Standard Production Specifications

### 1. Audio Output & Stem Separation Policy
- **Default Production Mode**: Strictly `on_vocal` (stereo mix with guide vocal).
- **Conditional Modes**: Alternative modes are only generated when explicitly requested by user:
  - `off_vocal`: Pure accompaniment (`instrumental.wav`).
  - `lr_channel`: Left channel accompaniment (`c0`), right channel vocal (`c1`).
  - `dual_stream`: Dual stereo streams (Stream 0: instrumental, Stream 1: vocal).
- **Audio Codec Parameters**: AAC-LC (`aac`), 48,000 Hz sample rate, 320 kbps stereo.
- **Demucs Vocal Stem Extraction**: For songs with dense instrumentation, kicks, or synth pads that interfere with speech-model attention, `scripts/separate_vocals.py` uses Demucs v4 HTDemucs (`--two-stems vocals -d cpu`) with `HF_ENDPOINT=https://hf-mirror.com` mirror to extract high-purity `vocal.wav` and `instrumental.wav`. Forced alignment engines strictly prioritize `vocal.wav` over composite audio.

### 2. Lyrics & Syllable Timing Alignment Policy
- **MMS Karaoke Wav2Vec2 CTC Forced Alignment Engine (MMS歌声强制对齐引擎)**:
  工作流全面采用开源社区歌声对齐标准方案（基于 `Japan7/yohane` CTC 架构）：
  - **核心模型**：采用专门针对日语歌声与卡拉OK微调的 `NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn` 模型（基于 Meta MMS 300M Wav2Vec2 CTC）。
  - **音素序列映射**：基于 `mono_lyrics_db.py` 中经人工/词典核准的注音读音，自动转换为单字罗马音音素序列（如 `反復の虚無` $\rightarrow$ `['han', 'puku', 'no', 'kyo', 'mu']`），完全保持字与音节的 1:1 绝对映射。
  - **CTC 维特比强制对齐**：使用 `torchaudio.pipelines._wav2vec2.aligner` 计算声学特征图上的全局最优发射路径，输出毫秒级起止声学时间戳。
- **Segment-by-Segment LRC Bounded Acoustic Slicing & Two-Pass Alignment (句级解耦切片与双遍对齐架构)**:
  对齐严格按乐句（Sentence Segment）进行独立边界约束，并采用双遍对齐（Two-Pass Alignment）与能量衰减追踪：
  - **全轨统一事件时间轴（Unified Chronological Event Timeline）**：将主唱 `MONO_LYRICS` 与和声伴唱 `BACKING_LYRICS` 按物理参考时间 `t_ref` 合并构建统一全局时序表 `all_events`，实现主唱与和声的互不干涉切片右界划分。
  - **宽容声学摩拉时长期望包络与边界解耦（Generous Acoustic Mora Envelope & Decoupling）**：采用宽容的声学摩拉时长期望：
    - 主唱乐句（Lead Lines）：$D_{\text{env\_max}} = \min(16.0, \max(12.0, M \times 0.85 + 5.0\text{s}))$，$t_{\text{env\_limit}} = t_{\text{ref}} + D_{\text{env\_max}}$。
    - 和声伴唱（Backing Lines）：$D_{\text{env\_max}} = \min(16.0, \max(6.0, M \times 0.85 + 5.0\text{s}))$。
  - **Pass 1（解耦声学前瞻与全曲起音提取）**：
    - 主唱切片起始实施解耦前瞻：$t_{\text{win\_start}} = \max(0.0, t_{\text{ref}} - 0.50\text{s})$。
    - 和声伴唱切片施加 $+0.40\text{s}$ 感受野延伸缓冲（$\text{slice\_end} = \min(total\_dur, lead\_bound, backing\_bound, t_{\text{win\_end}} + 0.40\text{s})$）。
  - **Pass 2（双轨互不干涉尾元音能量衰减追踪与动态右界约束）**：
    - 对每句末尾字符采用声学能量衰减追踪器（`track_trailing_decay`：40ms 滚动窗，10ms 步长，较峰值衰减 -14dB 或达到 -36dBFS 本底噪声，连续 80ms 确认判定释放）。
    - **主唱搜索右界**：受后接主唱起唱点（$next\_lead\_onset - 0.08\text{s}$）、中间和声起唱点（$backing\_onset - 0.05\text{s}$）以及最大尾部拖音（$token\_start + 3.5\text{s}$）三重严格约束。
    - **和声搜索右界**：受后接主唱（识别并发交叠唱法：若主唱起唱早于和声 CTC 原始终止点，放宽至 $\max(raw\_ends[-1], next\_lead\_onset + 0.60\text{s})$；否则约束于 $next\_lead\_onset - 0.05\text{s}$）、后接和声（$next\_backing\_onset - 0.05\text{s}$）以及和声短尾音上限（$token\_start + 1.8\text{s}$）动态约束，杜绝反向推挤压碎和声字符。
- **Mora-Aware Two-Pass Duration Borrowing Regularization (摩拉感知两遍双向时长借还正则化与自然换气保真)**:
  遵循卡拉OK连续擦色规范与自然声学释放：
  - 字符基线视觉时长按摩拉感知自适应计算：$min\_dur_j = \max(base\_min\_dur, M_j \times mora\_min\_dur)$（其中 $base\_min\_dur = 0.12\text{s}, mora\_min\_dur = 0.10\text{s}$）。单摩拉字符 $\ge 0.12\text{s}$，双摩拉汉字（如 `灰`、`籠`）$\ge 0.20\text{s}$，三摩拉汉字（如 `命`）$\ge 0.30\text{s}$。
  - 连续歌唱状态下，任意字符 $i$ 的擦色终止时间严格等于下一字符 $i+1$ 的物理起音时间（$t_{end}[i] \equiv t_{start}[i+1]$）。
  - 当乐句内部出现真实换气或停顿间隙（$gap > 0.20\text{s}$）时，前字干净释音于 $\max(starts[i] + min\_durs[i], raw\_ends[i] + 0.05\text{s})$，保留真实听觉呼吸空白，严禁暴力吞噬静音。
  - 严格物理守恒的两遍双向时长借还机制：在连续发音块内部进行，前向扫描向历史长音借用富余时长（$durs[k] - min\_durs[k]$），后向扫描向未来长音借用富余时长，严禁单向虚增时长破坏物理守恒，严禁跨越换气间隙借还时长；全句发音字符均保持自适应视觉时长，100% 杜绝时间戳非单调乱序、擦色卡顿与跨行负间隙。
- **Automated CI Alignment Invariant Gatekeeper (全曲声学对齐自动化CI门禁)**:
  所有新生成的 `aligned_full.json` 必须通过 `scripts/verify_acoustic_alignment.py` 自动化断言：全曲歌词行 100% 对齐成功、0 处压碎碎片（$<0.12\text{s}$）、0 处时间戳非单调乱序、0 处跨行负间隙。未通过门禁前严禁生成 ASS 字幕。
- **Zero Anticipation Lead Offset (零视听超前偏置)**:
  字幕擦色时间轴与人声声学物理起音完全重合，`LEAD_OFFSET` 严格固定为 `0.00s`。严禁施加任何人为提前擦色（如 $-30\text{ms}$），确保视觉变色与真实听觉发音在毫秒级严密同步。
- **Acoustic Vocal Release Extension**: Trailing vowels and resonant endings must be extended to match natural spectral energy decay rather than prematurely cutting off with unvoiced consonant boundaries.
- **Quantitative Regression Gatekeeper**: Onset acoustic deviation must satisfy $\le 40\text{ms}$, and intra-line cumulative timing drift must satisfy $\le 60\text{ms}$.
- **Phonetic Furigana Mapping**: Automated NLP (`pykakasi`/`fugashi`) parses Kanji to Hiragana, exporting an editable structured table.
  - Mono-ruby: Strictly 1:1 mapped to individual Kanji.
  - Single-hiragana: Horizontally centered above Kanji.
  - Two-hiragana: Exactly matches Kanji width via 50% font size ratio (62px vs 124px).
  - Okurigana, kana, and punctuation remain unannotated.

### 3. Visual Layout & Typography Baseline (纯K Standard)
- **Screen Resolution**: 1920x1080 (16:9), `PlayResX: 1920`, `PlayResY: 1080`.
- **Font Family**: BIZ UDGothic Bold (`C:/Windows/Fonts/BIZ-UDGothicB.ttc`).
- **Main Lyrics Text**: 124px, primary color White (`&H00FFFFFF&`), active wipe Cyan/Blue (`&H000099FF&`), outline 6.8px (`&H00151515&`), shadow 3.2px.
- **Ruby Furigana Text**: 62px, primary color White, active wipe Cyan/Blue, outline 3.8px, shadow 2.0px.
- **Dual-Line Alternating Layout**:
  - **Track 1 (Upper-Left)**: Odd lines (1, 3, 5...), baseline $Y=760$, ruby $Y=632$, left margin $X=80$.
  - **Track 2 (Lower-Right)**: Even lines (2, 4, 6...), baseline $Y=1010$, ruby $Y=882$, right-aligned at $X=1840$.
- **Dual-Line Continuous Display**:
  - Exactly 2 lines are visible at all times during singing: current active line (wiping) + next upcoming line (white base preview).
  - Instant handover: When the next line begins singing (`t_sing_start`), the previous line immediately retires (`t_retire`), and the next-next line appears immediately on that track.
- **Interlude & Countdown Handling**:
  - **Universal Threshold**: Gaps $\ge 10.0\text{s}$ are treated as major structural interludes (`SECTION_GAP_THRESHOLD = 10.0s`). Normal breathing pauses and 1~3 bar instrumental fills ($< 10.0\text{s}$) maintain continuous dual-line display and never trigger countdown dots.
  - **Interlude Clearance**: Previous line fades out 0.6s after singing ends; screen remains clear during instrumental break.
  - **Lead-in Countdown**: 3 countdown dots (`● ● ●`) appear 3.0s before singing starts on the active track ($Y=490$ for Track 1, $Y=740$ for Track 2), with $>80\text{px}$ clearance above ruby text. Both the active line and next line display simultaneously during the countdown.
- **Punctuation Accompanying Wipe Standard (标点符号伴随擦色规范)**:
  - **前括号**（`(`、`（`）：严格继承后接首个歌唱字符的延迟起始时间（`delay_cs`），赋予 4cs（0.04s）瞬时平滑擦色动效（`\kf4`）。
  - **后括号**（`)`、`）`）：严格继承前接末尾歌唱字符的擦色完成时间（`delay_cs + dur_cs`），赋予 4cs 瞬时平滑擦色动效（`\kf4`）。
  - 彻底终结辅助括号在歌词擦色过程中保持死白（Dead White）破坏视觉沉浸感的历史缺陷。
- **Line Retirement Synchronized with Acoustic Release (字幕退场与声学释放联动)**:
  - 字幕退场时间 `t_retire` 动态联动经尾音能量衰减追踪器拓展后的真实声学释音点 `t_sing_end`（间奏处 `t_retire = t_sing_end + 0.60s`；连续演唱处 `t_retire = max(t_sing_end + 0.05s, next_sing_start)`）。
  - 严格保障字幕显示时间完整覆盖歌手的长音拖音与弱化渐隐，严禁在歌手尚未停唱前提前闪退。
- **Intro Metadata Floating Typography (Pure & Containerless)**:
  - **Time Range**: Starts strictly at second 1 (`00:01.00`, `\fad(500,800)`) and seamlessly persists until the first lyric preshow/countdown onset (`t_first_lyric_preshow`, dynamically anchored to line 1 preshow, e.g., `01:43.28`), achieving a zero-gap handover to lyrics without premature blank screen.
  - **Containerless Nature**: Pure floating editorial typography with zero background containers, cards, dark plates, borders, or solid shapes. Text floats directly over the ambient background with optical soft shadows.
  - **Coordinates & Hierarchy**: Located at top-left $X=90, Y=90$, using 3-tier hierarchy:
    - Tier 1 Title: 48px Bold White (`Microsoft YaHei`), tracking 1.5, soft optical shadow.
    - Tier 2 Creators: 24px (`Music : {Composer} · Vocal : {Singer}`), cyan accent tags (`#0099FF`), soft optical shadow.
    - Tier 3 Source / Subtitle: 20px muted tone (`from 『{Source}』` or album/work name), soft optical shadow.
- **Commercial KTV Backing Vocal Standard (DAM/JOYSOUND 和声/伴唱字幕规范)**:
  - **视觉定位与层级**：严格独立于主歌词双轨（Track 1/2），渲染于右上角（Top-Right），基线 $Y=220$，注音 $Y=152$，右对齐锚点 $X=1840$。
  - **字号与配色**：
    - 主字：64px BIZ UDGothic Bold，底色纯白 `&H00FFFFFF&`，擦色高亮丁香紫/薰衣草紫 Lavender `&H00FF96D8&` (`#D896FF`)，描边 3.6px (`&H00151515&`)，阴影 1.8px (`&H80000000&`)。
    - 注音：32px BIZ UDGothic Bold，底色纯白 `&H00FFFFFF&`，擦色高亮丁香紫 Lavender `&H00FF96D8&`，描边 2.0px，阴影 1.0px。
  - **独立生命周期管理**：
    - 提前入场：`t_preshow = max(0.0, t_sing_start - 0.80s)`，赋予 200ms 渐显动效（`\fad(200, 200)`）。
    - 动态擦色：擦色起止严格锚定独立 MMS CTC 声学时间戳与双遍扫描时长借还正则化结果，括号执行 4cs 伴随擦色。
    - 延迟退场：`t_retire = t_sing_end + 0.50s`，尾部赋予 200ms 渐隐动效（`\fad(0, 200)`），平滑不突兀。

### 4. Background Adaptiveness Policy
- **Smart Dual-Mode Engine**:
  - **Dynamic Video Background**: If `pv_bg.mp4` or a motion video exists in `03_video_bg/`, burn subtitles directly over the dynamic video.
  - **Ambient Full-Height Background**: If only a static image (`cover.jpg/png` or pre-rendered `ambient_bg_1080p.png`) exists:
    - Center album cover scaled to full vertical height **1080x1080** ($Y \in [0, 1080]$), horizontally centered at $X \in [420, 1500]$, with zero black or empty borders at top/bottom.
    - Left and right sides ($X < 420, X > 1500$) filled with a horizontally extended and deeply blurred version of the cover (`boxblur=30:5`).
    - Explicit `setsar=1` applied to prevent any aspect ratio distortion.

### 5. Video Container & Hardware Codec Standards (KTV Set-top Box Safe)
- **Container**: MP4 with FastStart flag (`-movflags +faststart`) for instant zero-lag DLNA / local streaming.
- **Video Codec**: H.264 / AVC (`libx264`), High Profile @ Level 4.1. Do NOT use HEVC (H.265), VP9, or AV1.
- **Framerate**: 30 fps Constant Frame Rate (CFR). Avoid Variable Frame Rate (VFR).
- **Pixel Format**: `yuv420p` (Strictly required; 10-bit or 4:4:4 fails on embedded decoders).
- **Rate Control**: CRF 19 (or VBR 8000–12000 kbps), `-preset medium`.

### 6. Standardized 60-Second Preview & Asset Lifecycle Policy (Standard & Retention)
- **Strict 60-Second Duration Baseline**: All verification and QA preview videos must have a duration of strictly **60.0s (1 minute)**. Shorter micro-clips (<30s) or arbitrary durations are banned to ensure human reviewers evaluate complete transitions: intro floating fadeout, 3-dot countdown, and at least 3~4 lines of dual-line continuous handover.
  - Standard Filename Format: `preview_<song_slug>_60s_<start>_to_<end>.mp4`
- **Zero-Clutter Automated Pruning Engine**: Whenever a new preview is synthesized (via `scripts/render_synced_clips.py` or `scripts/build_ktv_video.py`), the workflow automatically purges all unconfirmed, historical preview videos and temporary debug frame screenshots (`test_*.png`, `temp_*.png`, `preview_frame_*.png`, `preview_crop_*.png`) from `04_output/preview/`.
- **Benchmark Version Locking & Protection**:
  - A preview version is locked ONLY when explicitly approved by the user ("通过", "确认", "作为标杆保留").
  - Locked assets are renamed with the suffix `_LOCKED_BENCHMARK_<YYYYMMDD>.mp4` and registered in `04_output/preview/locked_versions.json`.
  - The automated pruning engine strictly skips and protects any asset matching the `_LOCKED_BENCHMARK_` signature or registered in `locked_versions.json`. Manual or automated deletion of locked benchmarks is strictly prohibited.

---

## Negative Constraints & Anti-Patterns (禁令清单)
1. **严禁片头信息过早消失留白**：片头歌曲信息浮层必须从 `00:01.00` 稳定展示至首句歌词预备启动点，严禁在前奏旋律仍在播放时提前数十秒退场留下空屏。
2. **严禁片头信息使用实体背景容器**：严禁采用带底色、描边边框、阴影卡片或半透明深色黑框的形式包装歌曲信息，必须保持纯文本自然浮动于画面之上。
3. **严禁低阈值误触发倒计时动效**：严禁对 $< 10.0\text{s}$ 的短停顿、换气或短小乐句填充插入倒计时点。全曲仅允许在首句起唱及 $\ge 10.0\text{s}$ 的重大间奏乐章切换处触发。
4. **严禁未经验收直接发起全量长渲染**：严禁在未生成 60s 标准化预览版及关键帧抽检并通过人工明确确认（"通过" / "确认"）前，直接渲染整首多分钟甚至十几分钟的完整视频，严防无效算力浪费。
5. **严禁采用非兼容性视频编码参数**：严禁输出 10-bit (`yuv420p10le`)、4:4:4 (`yuv444p`) 或 H.265/AV1 视频；严禁遗漏 `-movflags +faststart`；严禁使用变动帧率（VFR）。
6. **严禁自发性修改已确认的设计基线**：严禁随意更改 124px/62px 字号配比、双行轨道坐标（$Y=760 / 1010$）、擦色高亮色彩（Cyan/Blue `&H000099FF&`）或满幅居中背景比例。
7. **严禁使用 LRC 起始时间硬锚定或手工硬编码校准表**：严禁强制将唱词起点拉回滞后的 LRC 时间戳，严禁使用人工硬编码逐行校准表（如 `TARGET_CALIBRATIONS`）；必须全部基于 NextFire MMS Wav2Vec2 CTC 歌声强制对齐输出的真实物理起唱时间（`abs_start`）进行毫秒级自动对齐。
8. **严禁无界声学切片与跨句串音溢出（Anti-Unbounded Slice Bleeding）**：严禁采用全曲长音频无界批处理或跨乐句未限制切片。声学对齐必须严格按句独立切片，起始边界严格限定为 $t_{\text{win\_start}} = \max(prev\_line\_release, \max(0.0, t_{lrc} - 0.40\text{s}))$，终点受后续乐句起始动态约束，彻底杜绝跨乐句串音与推土机式累积延迟。
9. **严禁预览版时长随意漂移或遗留未清理资产**：严禁产出非 60s（如 15s、22s、3分钟）的非标预览版；每次生成新预览必须同步清理由旧代码产生的废弃资产，严禁临时图片与废弃视频长期滞留。
10. **严禁私自清理或篡改已加锁的标杆版本**：严禁删除带有 `_LOCKED_BENCHMARK_` 标识或登记在 `locked_versions.json` 白名单中的已确认合格版本。
11. **严禁规范维护被动滞后或仅口头生效**：严禁在验证新规则后不落盘写入 `./AGENTS.md`，严禁保留已被新逻辑取代的冲突旧规，严禁等待用户提醒才被动更新规范。
12. **严禁盲目自研经验补丁代替成熟开源架构（Anti-NIH & Open-Source First）**：严禁在存在经过广泛工程验证的开源标杆（如 MMS-300m CTC、Japan7/yohane）的专业垂直领域（如歌声音频对齐），自负地使用通用大模型加几行 Python 启发式规则（如手动能量阈值跳变、静态时长垫片、贪婪吸附修正）去拼凑“低劣自研胶水算法”。面对领域难题，必须首先深度调研成熟开源方案的数学原理与工程架构，以开源标杆为唯一可信底座。
13. **严禁使用通用语音 ASR 模型（如 Whisper）替代歌声专用 CTC 对齐模型（Anti-Speech ASR for Singing）**：语音 ASR（如 Whisper）基于日常朗读/会话训练，其交叉注意力（Cross-Attention）矩阵在歌声的长元音持续拖音、颤音及伴奏混响下必然发生能量弥散，导致音节边界严重漂移。歌声对齐必须严格使用在歌声/卡拉OK数据上微调的 CTC 概率发射模型（`NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn`）。
14. **严禁推土机式串行时间累积与人工垫片膨胀（Anti-Bulldozer Stacking）**：严禁采用 `delay_cs = max(prev_end_cs, target_delay_cs)` 或对短音素施加暴力保底（如 `max(15cs, raw)`），导致后续所有音节被强制向后推土机式挤压积累延迟。所有字词必须基于物理绝对声学时间戳完全解耦计算。
15. **严禁使用私有经验参数或能量垫片替代声学概率解码（Anti-Acoustic Heuristic Patching）**：严禁通过手动硬编码能量阈值跳变、经验时间窗口偏移或暴力静态时长垫片去猜测修正起唱点与音素边界。必须严格依赖 MMS Wav2Vec2 CTC 声学发射概率矩阵与维特比最优路径解码，辅以物理守恒的双向时长借还规则，确保全曲时间戳具备确定性声学可解释性。
16. **严禁长间奏静音区尾字时间轴无限拖曳（Anti-Silence Bleed）**：严禁在后方存在大段无声乐句伴奏空白时，任由对齐算法将尾字延伸数秒侵占伴奏间隙，必须依据摩拉上限强制收束声学释放点。
17. **严禁使用多假名合并Token进行声学对齐（Anti-Multi-Kana Token Merging）**：严禁在 `mono_lyrics_db.py` 中将多个平假名/片假名合并为单一 Token（如 `ける`、`られ`、`なく`）；必须严格解构为单字级别 Token，保证每个字符与 MMS CTC 声学时间戳及 ASS `\kf` 擦色标签实现 1:1 绝对映射。
18. **严禁静态时间截断破坏长音释放（Anti-Static Slice Clamping）**：严禁使用固定的简陋静态上限（如 `t_lrc + 8.5s`）暴力切断音频对齐切片，导致长尾音或慢歌多小节吟唱被腰斩；必须依据字符数与乐节间距动态计算声学切片右边界。
19. **严禁直接使用汉字文本送入声学模型对齐（Anti-Kanji Acoustic Alignment）**：严禁直接将包含汉字的歌词送入声学对齐模型，汉字在分词器与声学特征空间中会严重压缩内部假名摩拉并在行尾产生虚假声学拉伸。必须严格先将整句转换为单字罗马音音素序列，对齐后再映射回汉字注音结构。
20. **严禁施加视觉超前偏置（Anti-Visual Lead Offset）**：严禁在 ASS 擦色标签生成中使用任何非零负偏置（如 `LEAD_OFFSET > 0`）；擦色起点必须精确锁定真实声学时间戳，严禁人为提前染色。
21. **严禁主调度 Agent（Orchestrator）违规越权全干（Anti-Monolithic Agent Work）**：主 Agent 角色是工程调度与工作流管理（Workflow Manager），绝非默认实现工人。必须严格遵循 `oh-my-opencode-slim` 多智能体协同协议：调研派发给 `@librarian`，代码检索派发给 `@explorer`，具体代码实现/脚本重构派发给 `@fixer`，重大架构设计与深层复盘派发给 `@oracle`，视觉设计派发给 `@designer`。严禁在主会话中直接大包大揽执行全套编码与测试任务！
22. **严禁声学切片窗口链式依赖与感受野剥夺（Anti-Window Chaining Bleed）**：严禁将上一乐句的释放时间链式引入当前乐句的切片起始边界（如 $t_{\text{win\_start}} = \max(prev\_line\_release, \dots)$），导致切片前瞻不足摧毁 Wav2Vec2 卷积感受野；必须采用 $t_{\text{win\_start}} = \max(0.0, t_{lrc} - 0.50\text{s})$ 完全解耦切片。
23. **严禁尾元音暴力截断与早衰（Anti-Trailing Vowel Truncation）**：严禁直接采用 CTC 概率发射峰值末端或 0.12s 最小保底截断长元音拖音与共鸣尾音；必须通过两遍扫描架构与声学能量衰减追踪器（-14dB 衰减 / -36dBFS 本底 / 80ms 确认）实现自然声学释放。
24. **严禁标点符号死白留滞（Anti-Dead White Punctuation）**：严禁在字幕擦色阶段将括号等辅助标点孤立为不可擦色的死白文本；必须执行 4cs 伴随擦色标准，前括号继承后接首字起唱，后括号继承前接末字释音。
25. **严禁主唱与和声混杂同轨（Anti-Lead-Backing Monolithic Bleeding）**：严禁将和声伴唱文本（如带有括号的副旋律、合音或伴唱）直接硬塞入主歌词行（Track 1/2）进行混合声学对齐与擦色；必须将主唱（`lead`）与和声（`backing`）彻底解耦，主唱保持 100% 干净歌词，和声独立切片对齐并在右上角（$Y=220$）独立生命周期渲染，100% 杜绝和声拉扯主歌词时间轴导致跨行负间隙与死白死锁。
26. **严禁主唱与和声多轨声学切片互相串音与反向挤压（Anti-Multi-Track Acoustic Bleed & Backward Crushing）**：严禁在主唱与和声共存时使用无约束切片或盲目互相刚性截断。主唱切片右界严禁侵入后接和声起音区（避免行尾字如 Line 6 `覚` 冻结至和声释放点）；和声切片必须具备 +0.40s 卷积感受野前瞻缓冲（杜绝尾字如 Backing 3 `の` 提前坍缩）；在 Pass 2 衰减阶段，和声衰减右界必须识别主唱交叠唱法，严禁在和声与主唱共鸣伴唱时强制反向推挤和声导致字符严重压碎。
27. **严禁全局参数魔改适配局部特例（Anti-Global Patching for Local Corner Cases）**：严禁为了迁就某 1~2 个特殊长音或转音特例，直接修改全局切片前瞻区间、能量本底阈值或全局双向借还正则化参数，引发全曲 95%+ 既有合格句大面积劣化的连带灾难；特异句必须且仅能通过 `mono_lyrics_db.py` 结构化元数据补丁进行局部隔离调整。
28. **严禁无基线比对的盲目验收（Anti-Blind Acceptance without Baseline Diff）**：严禁仅凭单句局部目测或单一指标通过即声称完成优化；必须与调整前的 Baseline JSON 执行全曲毫秒级差分比对（Diff），非目标修复句的起止声学漂移必须 $\le 40\text{ms}$，严禁暗度陈仓式引入静默退化。
29. **严禁层叠经验补丁陷入死循环（Anti-Cascading Patching Spiral）**：严禁在一次失败的补丁代码上未经版本回滚直接追加第二层、第三层启发式垫片（如先加能量阈值，再加时间垫片，再加窗口限制）；一旦尝试失败，必须先 `git restore .` 彻底清空工作树回归基准，再重新思考。

---

## Standard Production SOP (端到端标准作业程序)

```
[Phase 1: 素材与元数据准备] —— 执行主体: @fixer | 调度门禁: Orchestrator
    │   ├── 1.1 执行 `python scripts/new_song.py <song_slug>` 脚手架
    │   ├── 1.2 注入音源 (01_audio/), LRC (02_lyrics/), 封面/视频 (03_video_bg/)
    │   ├── 1.3 运行 `python scripts/separate_vocals.py <project_path>` 提取纯净人声与伴奏
    │   └── 1.4 校验/生成 1080P 满幅环境背景 (ambient_bg_1080p.png)
    ▼
[Phase 2: 声学时间轴对齐与多音字注音] —— 执行主体: @fixer | 质量仲裁: @oracle
    │   ├── 2.1 pykakasi / fugashi 生成 Mono-Ruby 假名映射表并固化单字结构
    │   ├── 2.2 MMS Karaoke CTC 双遍强制对齐引擎（Pass 1 0.50s解耦提取全曲起音，Pass 2 能量衰减追踪自然释放，生成 aligned_full.json）
    │   ├── 2.3 摩拉感知两遍双向借还平滑正则化（Mora-Aware Two-Pass Borrowing），彻底根除压碎碎片与推土机式累积延迟
    │   ├── 2.4 运行 `python scripts/verify_acoustic_alignment.py` 自动化 CI 质量门禁断言
    │   └── 2.5 人工/词典复核义训/熟字训，固化 mono_lyrics_db.py
    ▼
[Phase 3: 纯K级 ASS 动态字幕生成] —— 执行主体: @fixer | 视觉核验: @designer
    │   ├── 3.1 提取首句歌词起唱点 `t_first_lyric_preshow`，固化片头 00:01 浮层事件
    │   ├── 3.2 运行通用间奏算法（阈值 >= 10.0s 判定大段落倒计时）
    │   ├── 3.3 生成双行交替轨道、字级 \kf 擦色、注音对齐的 timing.ass
    ▼
[Phase 4: 60秒标准化预览版与机器视觉门禁抽检 (Gatekeeper)] —— 执行主体: @fixer | 视觉审查: @designer | 门禁裁决: Orchestrator
    │   ├── 4.1 提取代表性 60 秒区间 (如 01:42 至 02:42，含片头淡出、倒计时与主歌连续换行)
    │   ├── 4.2 自动清理历史废弃旧预览资产与临时碎屑 (硬跳过加锁标杆版本)
    │   ├── 4.3 渲染 60s 预览视频 (preview_<song>_60s_*.mp4) 与 1080P 无损单帧关键截图
    │   ├── 4.4 自动化图像与时序断言 (检查对比度、无容器残留、擦色与人声起音吻合)
    │   ├── 4.5 提交用户审核，等待明确确认指令 ("通过" / "确认")
    │   └── 4.6 获批版本标记 _LOCKED_BENCHMARK_ 并持久化注册至 locked_versions.json
    ▼
[Phase 5: 全量长视频合成与交付自检] —— 执行主体: @fixer | 交付门禁: Orchestrator
    │   ├── 5.1 执行 `python scripts/build_ktv_video.py <project_path> --mode on_vocal`
    │   ├── 5.2 检验流媒体与容器格式 (FastStart moov 前置、yuv420p、AAC 320k)
    │   └── 5.3 提取全轴代表性关键帧，输出成片交付要素核验简报
```

---

## Deliverable Quality Baseline Checklist (生产交付验收清单)

每次卡拉OK视频交付前，必须严格对照以下检查单逐项核实：

- [ ] **视觉画幅**：背景是否为满幅 1920×1080，专辑封面是否严格处于中间 1080×1080（无上下黑边），两侧光学模糊是否自然平滑。
- [ ] **片头信息**：是否在第 1 秒（`00:01.00`）起平滑显现，是否完全无边框/无底色卡片自然悬浮，是否平滑显示至首句歌词出现点才消失。
- [ ] **声学时序与咬合**：是否采用 0.50s 独立解耦前瞻切片与双遍对齐架构，尾元音是否经过能量衰减追踪自然释放，字级擦色节奏是否与人声物理发音毫秒级贴合，无任何提前抢跑或滞后拖沓；是否经摩拉感知双向借还平滑正则化且 100% 通过全曲 CI 质量断言（`verify_acoustic_alignment.py`）。
- [ ] **时间轴无损回归比对**：是否已与本次修改前的 Baseline JSON 进行全曲毫秒级差分比对（Diff），确保非目标修复句的起止漂移严格 $\le 40\text{ms}$，非目标句误伤率为 0。
- [ ] **标点与退场**：括号等辅助标点是否执行 4cs 伴随擦色，字幕退场时间是否与真实声学释放自然联动，无死白残留与提前闪退。
- [ ] **歌词字幕**：主字 124px / 假名 62px 层次是否分明，双行交替轨道交接是否瞬时利落无残留。
- [ ] **和声与伴唱字幕**：是否执行商业级 DAM/JOYSOUND 和声标准，主唱词条是否 100% 清理括号和声，和声是否在右上角（$Y=220$）使用 64px 薰衣草紫（`#D896FF`）独立双层擦色与独立生命周期显隐。
- [ ] **段落导唱**：三点倒计时动效是否仅在首句起唱及 $\ge 10.0\text{s}$ 的重大间奏大段落触发，普通呼吸换气是否全程保持整洁双行交替。
- [ ] **预览验收与标杆锁定**：是否通过严格 60.0s 标准化预览版验收，旧废弃预览是否自动清理，达标标杆是否已赋予 `_LOCKED_BENCHMARK_` 并登记于 `locked_versions.json`。
- [ ] **规范自主运维闭环**：本次任务产出的有效经验是否已主动固化落盘至 `./AGENTS.md`，失效旧规是否已彻底修剪，是否完成交付前自检声明。
- [ ] **流媒体标准**：视频是否采用 H.264 High@L4.1 + `yuv420p` + 30fps CFR，音频是否为 AAC 320kbps 48kHz，MP4 是否具备 FastStart 属性（`moov` 原子位于首部）。
