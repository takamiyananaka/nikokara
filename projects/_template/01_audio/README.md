# 01_audio 音频资源目录

存放本歌曲的音频文件：

- `original.flac` / `original.mp3`: 原始音频（带完整人声与伴奏）。
- `instrumental.wav`: 使用 UVR5 分离出的纯伴奏音轨（48kHz 24/16bit PCM）。
- `vocal.wav`: 使用 UVR5 分离出的纯人声音轨（供双轨模式、左伴右唱模式或打轴对齐参考使用）。

推荐 UVR5 模型：
- 伴奏提取首选：`MDX-Net: UVR-MDX-NET Main / Inst HQ 3` 或 `Demucs v4 6-stems / htdemucs_ft`
- 人声去混响：`VR Architecture: 5_HP-Karaoke-UVR`
