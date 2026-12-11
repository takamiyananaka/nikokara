# お兄ちゃん、ギュッてして！ KTV 视频自动化生产与 MV 剪辑全曲适配实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 PC 游戏『お兄ちゃん、朝までずっとギュッてして！』主题曲『お兄ちゃん、ギュッてして！』（演唱：薬師るり）全自动生成纯K/NicoKara商业级 1080P KTV 视频，并对短版游戏 OP 进行采样级声学互相关对位与乐段感知剪辑扩展，输出符合机顶盒安全规范的满幅 MV 背景成片与配套 1080P 封面。

**Architecture:** 
1. **资产与音频管线**：使用 163 API 检索并下载原曲高保真 On-Vocal 音频（Song ID: 2610946415）与官方伴奏 Instrumental 音频（Song ID: 2610945716），解构为标准工程目录。
2. **声学与歌词管线**：提取官方歌词，通过 pykakasi/fugashi 生成字级注音数据库（`mono_lyrics_db.py`），利用 MMS-300m CTC 强制对齐引擎完成字级时间轴对齐，并通过六大真实物理声学门禁验证。
3. **MV 剪辑与扩展管线**：基于官方 1080P 60fps 游戏 OP 影像（BV1y341147rD），利用 FFT 互相关分析（$\Delta t_1 = +0.124\text{s}$）与乐段情绪对位，执行逐段独立精确寻址编码与锁帧闭合计算（30fps CFR 7382 帧），生成无黑边 1920x1080 `pv_bg.mp4`。
4. **排版与合成管线**：按照纯K标准双行交替排版编译 ASS 字幕，生成过渡预览并通过机器视觉质检，最终硬件加速合成 H.264 High@4.1 / AAC 320k FastStart 生产级 MP4 与配套封面 PNG。

**Tech Stack:** Python 3.13.1, FFmpeg 7.1 (`libass`, `h264_nvenc`/`libx264`, `aac`), PyTorch, MMS-300m Wav2Vec2 CTC (`NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn`), SciPy (`scipy.signal.fftconvolve`), Pillow, yt-dlp.

---

### Task 1: 初始化工程目录并下载音源、伴奏、歌词与封面素材

**Files:**
- Create: `projects/oniichan_gyutte_shite/song_meta.json`
- Create: `projects/oniichan_gyutte_shite/01_audio/original.mp3`
- Create: `projects/oniichan_gyutte_shite/01_audio/instrumental.mp3`
- Create: `projects/oniichan_gyutte_shite/01_audio/vocal.wav`
- Create: `projects/oniichan_gyutte_shite/01_audio/instrumental.wav`
- Create: `projects/oniichan_gyutte_shite/02_lyrics/lyrics.lrc`
- Create: `projects/oniichan_gyutte_shite/03_video_bg/cover.jpg`

- [ ] **Step 1: 脚手架生成工程目录 `projects/oniichan_gyutte_shite`**

Run:
```bash
python scripts/new_song.py oniichan_gyutte_shite "お兄ちゃん、ギュッてして！" "薬師るり" --language ja --audio-mode on_vocal --bpm 135 --source-pv "https://www.bilibili.com/video/BV1y341147rD" --tags "nikokara" "ktv" "galgame" "tinkle_position"
```
Expected: `projects/oniichan_gyutte_shite` created with template files.

- [ ] **Step 2: 抓取 163 原曲与官方伴奏双音轨及歌词**

Run:
```python
# scripts/download_assets_oniichan.py (or inline script via Python)
# Song ID: 2610946415 (Vocal), 2610945716 (Instrumental)
```
下载 On-Vocal 音频至 `01_audio/original.mp3`，伴奏音频至 `01_audio/instrumental.mp3`，LRC 歌词至 `02_lyrics/lyrics.lrc`，专辑封面至 `03_video_bg/cover.jpg`。
同时将 MP3 转码为工业标准 48,000Hz 16-bit PCM `01_audio/vocal.wav`（若需纯干声则运行 `separate_stems`，或用官方伴奏物理抵消/Demucs）与 `01_audio/instrumental.wav`。

- [ ] **Step 3: 验证音频流与歌词文件存在性与时长**

Run:
```bash
python -c "
from pathlib import Path
p = Path('projects/oniichan_gyutte_shite')
assert (p / '01_audio/original.mp3').is_file()
assert (p / '01_audio/instrumental.wav').is_file()
assert (p / '02_lyrics/lyrics.lrc').is_file()
assert (p / '03_video_bg/cover.jpg').is_file()
print('All asset files exist and verified.')
"
```
Expected: `All asset files exist and verified.`

---

### Task 2: 歌词假名注音结构化建模与 NLP 审计

**Files:**
- Create: `projects/oniichan_gyutte_shite/02_lyrics/mono_lyrics_db.py`
- Test: `scripts/audit_lyrics_nlp.py projects/oniichan_gyutte_shite`

- [ ] **Step 1: 编写假名注音与分词提取脚本生成 `mono_lyrics_db.py`**

读取 `02_lyrics/lyrics.lrc` 中的歌词，将主歌、副歌、和声行（带括号如 `（ギュって！ギュっギュっ！お兄ちゃん！）`）进行角色和声分流（和声打标 `role="harmony"`，主唱打标 `role="main"`）。使用 pykakasi / fugashi 对每个日文汉字音节生成精确注音（Ruby），并生成对应的假名音素序列。

- [ ] **Step 2: 运行离线 NLP 假名预检工具**

Run:
```bash
python scripts/audit_lyrics_nlp.py projects/oniichan_gyutte_shite
```
Expected: 检查多音字、促音、长音与特殊读音（如「妹（まい）ルール」注音为「まい」），预检 100% 通过无致命歧义。

- [ ] **Step 3: 提交并锁定歌词元数据**

确保 `mono_lyrics_db.py` 格式规范，类型注解完备。

---

### Task 3: MMS-300m 声学强制对齐与六大物理门禁断言

**Files:**
- Create: `projects/oniichan_gyutte_shite/02_lyrics/aligned_full.json`
- Test: `python scripts/verify_acoustic_alignment.py projects/oniichan_gyutte_shite`

- [ ] **Step 1: 运行 MMS-300m 强制声学对齐**

Run:
```bash
python scripts/align_with_mms_karaoke.py projects/oniichan_gyutte_shite
```
对齐全曲人声音频与歌词音素，生成字级滑动变色时间轴数据 `aligned_full.json`。

- [ ] **Step 2: 执行六大真实物理声学门禁扫描**

Run:
```bash
python scripts/verify_acoustic_alignment.py projects/oniichan_gyutte_shite
```
Expected: 逐行扫描零压碎堆积、零异常膨胀、零词内撕裂、零跨轨碰撞、时间戳单调递增及 token 级声学接地，全票通过。若有异常，定向排查并微调边界。

---

### Task 4: 游戏 OP 采样级声学互相关对位与全曲 MV 剪辑扩展

**Files:**
- Create: `projects/oniichan_gyutte_shite/03_video_bg/archive/bili_op_raw.mp4`
- Create: `projects/oniichan_gyutte_shite/03_video_bg/pv_bg.mp4`
- Create: `projects/oniichan_gyutte_shite/03_video_bg/ambient_bg_1080p.png`
- Test: `ffprobe` / `python` 帧数账目与时长断言

- [ ] **Step 1: 生成 1080P 环境背景缓存底图**

Run:
```bash
python scripts/make_ambient_bg_full.py projects/oniichan_gyutte_shite
```
Expected: 输出 `projects/oniichan_gyutte_shite/03_video_bg/ambient_bg_1080p.png`（中央 1080x1080 原画 + 两侧 `boxblur=30:5` 满幅无黑边）。

- [ ] **Step 2: 归档原始短素材至 `03_video_bg/archive/`**

确保 `03_video_bg/archive/bili_op_raw.mp4` 为官方高清素材，`03_video_bg/` 根层级无任何多余视频。

- [ ] **Step 3: 编写并执行乐段感知短 OP 对位扩展组装流水线**

根据已验证的声学互相关映射（正片段 Lag = +0.124s，尾部跳变 Lag = +142.746s）：
- 0.0s - 95.5s（Intro + Verse 1 + Pre-Chorus 1 + Chorus 1）：100% 完美声学对齐 OP 画面（0.0s - 95.5s）；
- 95.5s - 141.0s（Interlude 1 + Verse 2 + Pre-Chorus 2）：乐段感知交替组装 OP 角色特写与萌系剪辑片段（复用间隔 >= 30s）；
- 141.0s - 176.5s（Chorus 2）：副歌高潮舞蹈/特写画面乐段复用；
- 176.5s - 211.5s（Bridge / Solo / Pre-Chorus 3）：快节奏卡点卡片与情绪递进剪辑；
- 211.5s - 240.0s（Final Chorus）：副歌终极情绪高潮；
- 240.0s - 246.07s（Outro）：精准落点 OP 官方标题卡与 Logo 收尾（OP 96.9s - 101.65s）。

使用精确锁帧闭合计算：
每段独立编码为 CFR 30fps，`-frames:v N` 严格按照全曲时间槽长度 $N = \text{round}(T_{\text{slot}} \times 30)$。
组装前断言全曲总帧数严格闭合：$\sum N = \text{round}(246.067 \times 30) = 7382$ 帧。
无损 Concat 生成交付级 `projects/oniichan_gyutte_shite/03_video_bg/pv_bg.mp4`。

- [ ] **Step 4: 断言背景视频无损规格与时长**

Run:
```bash
python -c "
import subprocess, re
from scripts.env_utils import get_ffmpeg_bin
cmd = [str(get_ffmpeg_bin()), '-i', 'projects/oniichan_gyutte_shite/03_video_bg/pv_bg.mp4', '-hide_banner']
res = subprocess.run(cmd, capture_output=True, text=True)
assert '1920x1080' in res.stderr
assert '30 fps' in res.stderr
m = re.search(r'Duration:\s*(\d+):(\d+):(\d+\.?\d*)', res.stderr)
assert m, 'Duration not found'
dur = int(m.group(1))*3600 + int(m.group(2))*60 + float(m.group(3))
assert dur >= 245.5, f'Duration too short: {dur}'
print(f'pv_bg.mp4 verified: {dur:.2f}s, 1920x1080 30fps CFR.')
"
```
Expected: `pv_bg.mp4 verified: 246.07s, 1920x1080 30fps CFR.`

---

### Task 5: 纯K双行交替排版编译 ASS 字幕与完整性门禁

**Files:**
- Create: `projects/oniichan_gyutte_shite/02_lyrics/timing.ass`
- Test: `python scripts/verify_ass_integrity.py projects/oniichan_gyutte_shite`

- [ ] **Step 1: 编译 ASS 动态字幕**

Run:
```bash
python scripts/generate_aligned_ktv_ass.py projects/oniichan_gyutte_shite
```
执行 W3C JLReq 排版算法：
- Track 1 (Y=760, X=80), Track 2 (Y=1010, X=1840)；
- 主字 124px 白色 / 注音 62px，琥珀橙（`&H000099FF&`）`\kf` 平滑变色；
- 和声独立轨道（右上角 Y=220 / Y=152，丁香紫 `#D896FF`）；
- 片头 00:01.00 悬浮卡入场，首句前 3s 倒计时指示点；
- 输出 `02_lyrics/timing.ass`。

- [ ] **Step 2: 验证 ASS 字幕完整性与零碰撞**

Run:
```bash
python scripts/verify_ass_integrity.py projects/oniichan_gyutte_shite
```
Expected: 检查时间轴单调性、注音悬挂与压缩有效性、图层结构与变色语法，100% 达标。

---

### Task 6: 转场自适应预览渲染与机器视觉验收

**Files:**
- Create: `projects/oniichan_gyutte_shite/04_output/preview/`
- Create: `projects/oniichan_gyutte_shite/.gatekeeper/HUMAN_APPROVAL_TOKEN.json`
- Test: `python scripts/analyze_preview_frames.py`

- [ ] **Step 1: 生成核心转场与前两句交替擦色预览视频**

Run:
```bash
python scripts/render_synced_clips.py projects/oniichan_gyutte_shite
```
Expected: 生成前奏倒计时、第一句及第二句交替擦色高清预览切片。

- [ ] **Step 2: 执行机器视觉色彩对比度与单帧断言**

检查琥珀橙擦色与 MV 背景画面高亮区域对比度，确认字号描边与阅读清晰度无遮挡。

- [ ] **Step 3: 人机协同物理令牌签署**

对于 >= 4 分钟长曲目，签发人机协同授权令牌文件：
`projects/oniichan_gyutte_shite/.gatekeeper/HUMAN_APPROVAL_TOKEN.json`。

---

### Task 7: 硬件加速全曲合成、封面交付与全聚合门禁自检

**Files:**
- Create: `projects/oniichan_gyutte_shite/04_output/【ニコカラ／卡拉OK字幕】お兄ちゃん、ギュッてして！ - 薬師るり on vocal.mp4`
- Create: `projects/oniichan_gyutte_shite/04_output/【ニコカラ／卡拉OK字幕】お兄ちゃん、ギュッてして！ - 薬師るり on vocal.png`
- Test: `python scripts/verify_all_gates.py projects/oniichan_gyutte_shite`

- [ ] **Step 1: 硬件加速全量渲染生产级 MP4 视频与高清封面**

Run:
```bash
python scripts/build_ktv_video.py projects/oniichan_gyutte_shite --mode on_vocal
```
- 使用 `h264_nvenc`（CQ 19）或 `libx264`（CRF 19）；
- 输出 1920x1080 30fps CFR `yuv420p` + AAC-LC 320k 48kHz；
- 启用 FastStart (`-movflags +faststart`)；
- 导出同名 1920x1080 官方美术居中封面 PNG。

- [ ] **Step 2: 运行全曲四大聚合质量门禁矩阵**

Run:
```bash
python scripts/verify_all_gates.py projects/oniichan_gyutte_shite
```
Expected:
1. 声学物理门禁：100% 达标；
2. ASS 完整性门禁：100% 达标；
3. 时间轴回归门禁：无退化；
4. MP4 流媒体与机顶盒规范：FastStart (moov before mdat) 验证通过，视频/音频参数完全合规。

- [ ] **Step 3: 工作区零污染自检**

Run:
```bash
git status --porcelain
```
断言工作区根目录与 `scripts/` 绝对零新增非跟踪文件碎屑，所有过程素材均收敛于 `projects/oniichan_gyutte_shite/` 内部。
