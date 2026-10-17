# NicoKara / 纯K 视频制作全流程工作流指南 (Workflow Guide)

本指南系统性介绍从一首歌曲的原始素材开始，制作出可以在实体纯K包厢大屏、家用投影及网络播放的高品质 NicoKara（逐字平滑变色卡拉OK视频）的标准生产流程。

---

## 全流程概览

```
[原始音视频素材]
       │
       ├──> 音频阶段：UVR5 人声伴奏分离 ──> 导出 instrumental.wav + vocal.wav
       │
       ├──> 字幕阶段：Aegisub / Sayatoo K-Timing 逐字打轴 ──> 导出 timing.ass (\kf 特效)
       │
       ├──> 背景阶段：PV 画面清洗 / 动态 VJ 循环 ──> 导出 pv_bg.mp4
       │
       └──> 合成阶段：build_ktv_video.py 压制 ──> 输出 1080p H.264/AAC 纯K 投屏标准成品
```

---

## 阶段一：音频准备与 UVR5 AI 人声伴奏分离

高质量的伴奏和干声是制作 KTV 视频的前提。商业伴奏（Off-Vocal）通常伴随官方单曲发布，若无官方伴奏，则需使用 **UVR5 (Ultimate Vocal Remover GUI)** 进行 AI 分离。

### 1.1 音频准备
- 尽可能使用无损格式（FLAC / WAV）或 320kbps MP3。
- 采样率统一重采样为 **48,000 Hz**（视频生产工业标准）。

### 1.2 UVR5 推荐模型与参数配置
在 UVR5 主界面中推荐使用以下模型组合：

1. **主干伴奏分离（提取高保真乐器轨）**：
   - **Choose Process Method**: `MDX-Net`
   - **Choose MDX-Net Model**: `UVR-MDX-NET Main` 或 `UVR-MDX-NET Inst HQ 3`
   - **参数设置**：
     - `Segment Size`: 256（显存小选 128，显存 >= 8G 选 256）
     - `Overlap`: 0.25
     - 勾选 `Save Vocals` 与 `Save Instrumental`

2. **复杂编曲/交响/摇滚曲目（辅助方案）**：
   - **Choose Process Method**: `Demucs`
   - **Choose Demucs Model**: `htdemucs_ft` (Fine-tuned 4-stems)

3. **人声残余混响消除（若原声残留在伴奏中）**：
   - **Choose Process Method**: `VR Architecture`
   - **Choose VR Model**: `5_HP-Karaoke-UVR` 或 `UVR-De-Echo-Normal`
   - 对初步分离出的伴奏做二次清理。

### 1.3 导出要求
- 伴奏文件命名为 `instrumental.wav`（立体声 48kHz 24bit/16bit PCM）。
- 人声音轨命名为 `vocal.wav`（用于左伴右唱、双轨模式或打轴时辅助波形对齐）。
- 保存至对应工程的 `01_audio/` 目录下。

---

## 阶段二：歌词文本整理与 K-Timing 逐字变色打轴

卡拉OK视频的核心是字随声动。NicoKara 标准要求音节滑动擦除平滑（`\kf`），而非生硬跳字（`\k`）。

### 2.1 歌词文本整理
在 `02_lyrics/lyrics.txt` 中整理歌词：
- **日文歌曲**：日文汉字、平假名/罗马音注音、中文翻译（若制作双语）。
- **中文歌曲**：分句清晰，建议每行字数控制在 8-14 字，方便大屏阅读。

### 2.2 Aegisub 逐字打轴实操步骤
1. 打开 Aegisub，导入 `01_audio/vocal.wav`（人声音频波形最清晰，极大降低打轴难度）。
2. 在波形显示区右键切换为 **频谱图（Spectrum Mode）**，音节爆破点一目了然。
3. 导入 `templates/ass/` 对应的模板文件（例如 `nicokara_standard.ass`）。
4. 选中歌词行，点击顶部工具栏的 **卡拉OK模式（Karaoke mode）** 图标。
5. 在下方文本框中点击文字之间的间隔，将整句切分为单个音节（日文中汉字根据读音切分，假名逐字切分）。
6. 按快捷键 `Space` 试听当前音节，拖动频谱图中的切分标记使其与人声发音起止严格贴合。
7. 点击右侧对勾保存当前行的时间戳。

### 2.3 `\k` 变色标签类型解析
- `{\k30}`：阶跃变色（到了时间点瞬间整字变色，老式点歌机风格）。
- `{\kf30}`：**平滑擦除变色（Continuous fill wipe）**。文字从左向右平滑充填高亮颜色。**NicoKara 的黄金标准**。
- `{\ko30}`：描边变色（仅描边产生动画）。

> **最佳实践**：Aegisub 打轴后通常默认生成 `\k`，可通过 Aegisub 菜单 `自动化 -> 应用卡拉OK模板` 或全局替换将 `\k` 替换为 `\kf`。

### 2.4 双层字幕结构（Dual Layer Architecture）
为确保视频在明亮/复杂背景下依然清晰：
- **底层（Layer 0）**：基础样式（白色字体 + 深色粗描边 + 阴影），全句未唱之前就已经完整显现，提示歌者接下来的歌词。
- **顶层（Layer 1）**：变色高亮（亮青色/金橙色），使用 `\kf` 渐进变色跟随演唱节奏向前滑动。

### 2.5 前奏与间奏倒计时点
当前奏或间奏长于 4-5 秒时，歌者极易在包厢中抢拍或漏拍。
模板中预置了 3 颗节奏指示点：
```ass
Dialogue: 0,0:00:05.50,0:00:06.50,Nico_Countdown,,0,0,150,,{\fad(200,0)\an2\c&H00555555&}●  ●  ●
Dialogue: 0,0:00:06.50,0:00:07.50,Nico_Countdown,,0,0,150,,{\an2\c&H0000D7FF&}●  {\c&H00555555&}●  ●
Dialogue: 0,0:00:07.50,0:00:08.50,Nico_Countdown,,0,0,150,,{\an2\c&H0000D7FF&}●  ●  {\c&H00555555&}●
Dialogue: 0,0:00:08.50,0:00:09.50,Nico_Countdown,,0,0,150,,{\fad(0,200)\an2\c&H0000D7FF&}●  ●  ●
```
在开唱前 3 秒以节拍点亮，指示开唱瞬间。

---

## 阶段三：背景视频准备与处理

### 3.1 背景视频来源
- **官方原版 PV / MV**：放入 `03_video_bg/pv_bg.mp4`。
- **动态 VJ 循环**：若歌曲无官方 MV，可采用无版权动态 VJ 循环视频（星空、霓虹城市、复古波、粒子动效）。

### 3.2 原版 PV 去除硬字幕
若原版 PV 底部自带硬字幕，直接叠加 KTV 字幕会严重穿帮干扰视线：
1. **轻度干扰**：在 ASS 样式中适当提高下边距（`MarginV: 120`），使 KTV 字幕避开底部原生字幕。
2. **深度清理**：导入剪映专业版，在底部添加一层带羽化的半透明黑色磨砂遮罩（Alpha 0.5-0.7），弱化背景字幕；或使用剪映自带的“智能消除/画中画蒙版”。

### 3.3 规格对齐
背景视频应处理为：
- 分辨率：1920x1080
- 帧率：30fps 或 60fps 固定帧率 (CFR)

---

## 阶段四：视频合成、编码与质量检验

### 4.1 使用自动化工具合成
使用工作区内置的 `scripts/build_ktv_video.py`：

```bash
# 1. 投屏最稳纯伴奏版
python scripts/build_ktv_video.py projects/<song_name> --mode off_vocal

# 2. 传统双声道左伴右唱版
python scripts/build_ktv_video.py projects/<song_name> --mode lr_channel

# 3. 独立双轨版（PC端试听）
python scripts/build_ktv_video.py projects/<song_name> --mode dual_stream
```

### 4.2 质量核验清单（Checklist）

完成压制后，在放入 U 盘或投屏前进行以下核查：

1. **容器与首帧检查**：
   - 使用 `mediainfo` 查看视频文件：
     - 格式应为 `MPEG-4`。
     - 是否包含 `IsTruncated: No`，`movflags: faststart`。
2. **硬件硬解兼容性**：
   - 编码是否为 `AVC (H.264) High@L4.1`。
   - 色彩空间是否为 `yuv420p`（若是 `yuv420p10le` 或 `yuv444p`，在部分机顶盒上会黑屏）。
3. **音画同步与字轨对齐**：
   - 拖动至高潮副歌部分，确认人声开唱与字幕擦除变色起止点是否有时间轴偏差。
   - 检查左右声道音量是否平衡（左声道伴奏与右声道人声音量是否相当，避免一边声音过小）。
