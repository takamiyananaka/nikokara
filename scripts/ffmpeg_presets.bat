@echo off
chcp 65001 >nul
title NicoKara / 纯K FFmpeg 常用预设命令集

echo ================================================================
echo        NicoKara / 纯K KTV 常用 FFmpeg 命令行预设与速查
echo ================================================================
echo.
echo 检测可用 FFmpeg 路径...

set "FFMPEG_CMD=ffmpeg"
where ffmpeg >nul 2>&1
if %errorlevel% neq 0 (
    if exist "D:\AAAtools\CapCut\6.3.0.2438\ffmpeg.exe" (
        set "FFMPEG_CMD=D:\AAAtools\CapCut\6.3.0.2438\ffmpeg.exe"
        echo [OK] 检测到剪映内置 FFmpeg: D:\AAAtools\CapCut\6.3.0.2438\ffmpeg.exe
    ) else (
        echo [WARN] 未在 PATH 或默认目录找到 ffmpeg，以下命令请手动替换 ffmpeg 路径。
    )
) else (
    echo [OK] 检测到系统环境变量中的 FFmpeg.
)

echo.
echo ----------------------------------------------------------------
echo [预设 1: 纯伴奏版 Off-Vocal (最兼容 DLNA / AirPlay 投屏)]
echo "%FFMPEG_CMD%" -y -i "03_video_bg/pv_bg.mp4" -i "01_audio/instrumental.wav" -vf "subtitles=02_lyrics/timing.ass" -map 0:v:0 -map 1:a:0 -c:v libx264 -preset medium -crf 19 -pix_fmt yuv420p -c:a aac -b:a 320k -ar 48000 -metadata:s:a:0 title="伴奏 / Instrumental" -shortest -movflags +faststart "04_output/output_off_vocal.mp4"
echo.
echo ----------------------------------------------------------------
echo [预设 2: 左伴右唱版 LR-Channel (左声道伴奏，右声道人声，单条立体声)]
echo "%FFMPEG_CMD%" -y -i "03_video_bg/pv_bg.mp4" -i "01_audio/instrumental.wav" -i "01_audio/vocal.wav" -filter_complex "[0:v]subtitles=02_lyrics/timing.ass[vout];[1:a]pan=mono|c0=0.5*c0+0.5*c1[inst_mono];[2:a]pan=mono|c0=0.5*c0+0.5*c1[voc_mono];[inst_mono][voc_mono]join=inputs=2:channel_layout=stereo[aout]" -map "[vout]" -map "[aout]" -c:v libx264 -preset medium -crf 19 -pix_fmt yuv420p -c:a aac -b:a 320k -ar 48000 -metadata:s:a:0 title="左伴右唱 / L:Inst R:Vocal" -shortest -movflags +faststart "04_output/output_lr_channel.mp4"
echo.
echo ----------------------------------------------------------------
echo [预设 3: 独立立体声双轨 Dual-Stream (Track 0=伴奏, Track 1=原唱)]
echo "%FFMPEG_CMD%" -y -i "03_video_bg/pv_bg.mp4" -i "01_audio/instrumental.wav" -i "01_audio/vocal.wav" -vf "subtitles=02_lyrics/timing.ass" -map 0:v:0 -map 1:a:0 -map 2:a:0 -c:v libx264 -preset medium -crf 19 -pix_fmt yuv420p -c:a:0 aac -b:a:0 320k -metadata:s:a:0 title="伴奏 / Instrumental" -c:a:1 aac -b:a:1 320k -metadata:s:a:1 title="原唱 / Guide Vocal" -shortest -movflags +faststart "04_output/output_dual_stream.mp4"
echo.
echo ----------------------------------------------------------------
echo [预设 4: 快速截取前 30 秒片段做试唱/对齐预览 (添加 -t 30)]
echo "%FFMPEG_CMD%" -y -t 30 -i "03_video_bg/pv_bg.mp4" -t 30 -i "01_audio/instrumental.wav" -vf "subtitles=02_lyrics/timing.ass" -map 0:v:0 -map 1:a:0 -c:v libx264 -preset veryfast -crf 22 -c:a aac -b:a 192k "preview_30s.mp4"
echo.
echo ----------------------------------------------------------------
echo [预设 5: 从原曲视频中无损提取音频为 WAV (供 UVR5 伴奏分离)]
echo "%FFMPEG_CMD%" -y -i "raw_video.mp4" -vn -acodec pcm_s16le -ar 48000 "01_audio/original.wav"
echo.
echo ================================================================
echo 提示：推荐直接使用 scripts/build_ktv_video.py 自动化脚本，会自动识别路径与模式。
echo 按任意键退出...
pause >nul
