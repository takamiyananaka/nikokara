# 04_output 导出成品目录

存放使用 `scripts/build_ktv_video.py` 生成的最终成品 KTV 视频：

- 典型输出文件名示例：
  - `output_off_vocal.mp4`: 纯伴奏版（最适合纯K无线投屏）。
  - `output_lr_channel.mp4`: 左伴右唱立体声版。
  - `output_dual_stream.mp4`: 独立伴奏/原唱双音轨版。

兼容性核查标准：
- 编码：H.264 / AVC High@L4.1 + AAC-LC 320kbps
- 封装：MP4 (FastStart 结构)
- 像素格式：`yuv420p`
