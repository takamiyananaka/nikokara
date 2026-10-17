# NicoKara / 纯K KTV 投屏视频制作工作区 (nikokara)

这是一个面向 **NicoKara（ニコカラ）** 与 **纯K 实体 KTV 投屏** 的卡拉OK视频制作工作区与工程化工具流。提供从伴奏人声分离、逐字变色字幕制作（`\kf` 平滑擦除）、背景合成到最终高兼容性视频压制的全流程脚手架与自动化脚本。

---

## 目录结构

```
nikokara/
├── AGENTS.md                  # AI 智能体规范与上下文约束
├── README.md                  # 项目总览与使用说明
├── projects/                  # 歌曲工程目录
│   ├── _template/             # 新建工程脚手架模板
│   │   ├── song_meta.json     # 歌曲元数据与音轨模式配置
│   │   ├── 01_audio/          # 音频资源（原曲、人声、伴奏）
│   │   ├── 02_lyrics/         # 歌词文件与打轴 ASS 字幕
│   │   ├── 03_video_bg/       # 背景视频（原曲 PV、动效动态背景）
│   │   └── 04_output/         # 压制导出的成品 MP4 视频
│   └── <song_slug>/           # 具体的歌曲工程
├── templates/                 # 预置 ASS 字幕样式模板
│   └── ass/
│       ├── nicokara_standard.ass     # 日系标准 NicoKara（汉字+假名/罗马音+倒计时点）
│       ├── ktv_chinese_classic.ass   # 中文经典上下两行交替变色 KTV 样式
│       └── ktv_bilingual.ass         # 中日双语对照样式（日文逐字变色+中文译文）
├── scripts/                   # 自动化工程脚本 (Python 3.10+)
│   ├── new_song.py            # 快速创建歌曲工程
│   ├── build_ktv_video.py     # FFmpeg 自动化视频压制 CLI
│   └── ffmpeg_presets.bat     # 常用 FFmpeg 命令行速查与调试批处理
└── docs/                      # 深度指南与硬件投屏实测方案
    ├── workflow_guide.md      # 四步完整工作流（音频->打轴->合成->压制）
    └── chun_k_projection_tips.md # 纯K 包厢实战投屏避坑指南（DLNA / HDMI / U盘）
```

---

## 快速上手

### 1. 环境准备
- **Python**: 推荐 Python 3.10+（当前系统为 Python 3.13.1）。
- **FFmpeg**: 
  - 本工作区支持自动读取系统 `PATH` 中的 FFmpeg。
  - 若系统未配置环境变量，脚本会自动回退检测 CapCut 剪映自带的 FFmpeg：`D:\AAAtools\CapCut\6.3.0.2438\ffmpeg.exe`。
  - 也可通过 `--ffmpeg-path` 显式指定。

### 2. 创建新歌曲工程
使用 `scripts/new_song.py` 根据模板初始化工程：

```bash
# 基本用法：指定工程名称与歌曲信息
python scripts/new_song.py --name "melt_ryo" --title "メルト" --artist "supercell feat. 初音ミク" --lang ja --mode off_vocal

# 更多参数支持
python scripts/new_song.py -h
```

创建后，工程目录结构为：
```
projects/melt_ryo/
├── song_meta.json
├── 01_audio/
├── 02_lyrics/
├── 03_video_bg/
└── 04_output/
```

### 3. 准备工程素材
1. **音频** (`01_audio/`)：
   - 放入原曲 `original.flac` / `original.mp3`。
   - 使用 UVR5 分离得到伴奏 `instrumental.wav` 与人声 `vocal.wav`。
2. **字幕** (`02_lyrics/`)：
   - 参考 `templates/ass/` 中的模板，在 Aegisub 中进行 K-timing（逐字打轴），保存为 `timing.ass`。
3. **背景** (`03_video_bg/`)：
   - 放入背景视频 `pv_bg.mp4`，或使用纯黑/动态 VJ 循环视频。

### 4. 一键合成压制 KTV 视频
使用 `scripts/build_ktv_video.py` 进行音画字幕压制：

```bash
# 模式 1：纯伴奏消音版（DLNA / 乐播投屏最稳方案）
python scripts/build_ktv_video.py projects/melt_ryo --mode off_vocal

# 模式 2：传统左伴右唱（左声道伴奏，右声道原唱，适合实体混音器调音）
python scripts/build_ktv_video.py projects/melt_ryo --mode lr_channel

# 模式 3：双独立立体声轨道（Track 0=伴奏, Track 1=原唱，适合本地播放器切换）
python scripts/build_ktv_video.py projects/melt_ryo --mode dual_stream

# 仅生成 FFmpeg 命令行进行预览检查（不执行）
python scripts/build_ktv_video.py projects/melt_ryo --dry-run
```

合成后的成品视频将保存在对应工程的 `04_output/` 目录下。

---

## 音频模式对比与行业标准

| 音频模式 | 标识 (`--mode`) | 编码结构 | 适用场景 | 纯K 实体投屏表现 |
| :--- | :--- | :--- | :--- | :--- |
| **原唱立体声版** | `on_vocal` | 2.0 立体声原曲 (原唱+伴奏) | 听歌确认、节奏练习、带垫音跟唱 | **极佳**：全景立体声，电视音响音质最饱满 |
| **纯伴奏消音版** | `off_vocal` | 2.0 立体声纯伴奏 (UVR5 分离) | 正式 K 歌、包厢欢唱 | **极佳**：DLNA / AirPlay 无脑直投，绝不串音 |
| **传统左伴右唱** | `lr_channel` | 左声道伴奏，右声道原唱 (单声道拼接) | 实体硬件混音器调音、nPlayer 左右声道滑块切换 | **受限**：若电视不支持声道平衡，会听到一边伴奏一边人声 |
| **双独立立体声** | `dual_stream` | Track 0: 伴奏，Track 1: 原唱 | 本地播放器 (VLC/PotPlayer/Kodi) 切换音轨 | **部分支持**：部分电视机顶盒 DLNA 投屏会强制锁死第一轨 |
| **纯伴奏 (Off-Vocal)** | `off_vocal` | 单条双声道立体声 (纯伴奏) | 手机 DLNA 投屏、乐播投屏、隔空播放 AirPlay | **强烈推荐**。投屏芯片通常无法选音轨，纯伴奏即投即唱。 |
| **左伴右唱** | `lr_channel` | 单条双声道立体声 (L=伴奏, R=人声) | 传统点歌机、老式 AV 功放左右声道切换旋钮 | 可用。若投屏端无法调节声道平衡，需借助外接音频分离线或调音台。 |
| **双立体声双轨** | `dual_stream` | 独立音频流 1 (立体声伴奏) + 独立音频流 2 (立体声原唱) | 电脑端 PotPlayer/VLC 播放、支持多音轨切换的专业点播盒 | 部分电视/点歌盒子在投屏模式下会忽略第二轨或强制混音，需实测。 |

---

## 视频编码硬性标准（纯K 投影机/机顶盒安全规范）

为保证在纯K包厢机顶盒、电视盒及老旧点歌系统中流畅硬解播放，所有输出视频默认采用以下安全参数：
- **封装格式**：MP4 (`-movflags +faststart`，Moov Atom 前置，提升投屏首帧秒开速度)
- **视频编码**：H.264 / AVC (`libx264`，High Profile @ Level 4.1)
- **像素格式**：`yuv420p`（**禁止** 10-bit 或 4:4:4，会导致嵌入式机顶盒绿屏或黑屏）
- **分辨率与帧率**：1920x1080 (16:9)，固定帧率 (CFR) 30fps 或 60fps（禁止可变帧率 VFR）
- **音频编码**：AAC-LC (`aac`)，48,000 Hz，码率 320 kbps

---

## 进阶文档

- [完整制作工作流指南](docs/workflow_guide.md)：从 UVR5 伴奏提取、Aegisub `\kf` 变色打轴到背景合成全步骤。
- [纯K 实战投屏技巧与避坑全解](docs/chun_k_projection_tips.md)：无线投屏延时优化、Type-C/HDMI 有线零延时方案、U盘播放格式陷阱与音轨切换现实情况。
