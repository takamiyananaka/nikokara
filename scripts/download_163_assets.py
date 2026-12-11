"""Helper script to download 163 assets for a song project.

Usage:
    python scripts/download_163_assets.py <project_slug> <song_id>
"""

import argparse
import json
import sys
from pathlib import Path
import requests

def download_assets(project_slug: str, song_id: int) -> None:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Referer": "https://music.163.com/",
    }

    project_dir = Path("projects") / project_slug
    if not project_dir.exists():
        raise FileNotFoundError(f"Project directory '{project_dir}' does not exist.")

    audio_dir = project_dir / "01_audio"
    lyrics_dir = project_dir / "02_lyrics"
    bg_dir = project_dir / "03_video_bg"
    audio_dir.mkdir(parents=True, exist_ok=True)
    lyrics_dir.mkdir(parents=True, exist_ok=True)
    bg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch metadata
    print(f"[1/4] Fetching metadata for song ID {song_id}...")
    detail_url = f"http://music.163.com/api/song/detail/?id={song_id}&ids=[{song_id}]"
    r_detail = requests.get(detail_url, headers=headers, timeout=15).json()
    song_info = r_detail.get("songs", [{}])[0]
    title = song_info.get("name", "Unknown Title")
    artists = ", ".join(a.get("name", "") for a in song_info.get("artists", []))
    album_name = song_info.get("album", {}).get("name", "Unknown Album")
    pic_url = song_info.get("album", {}).get("picUrl", "")
    print(f"  Title:   {title}")
    print(f"  Artist:  {artists}")
    print(f"  Album:   {album_name}")

    # Update song_meta.json
    meta_path = project_dir / "song_meta.json"
    meta_data = {}
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta_data = json.load(f)
        except Exception:
            pass
    meta_data.update({
        "slug": project_slug,
        "title": title,
        "artist": artists,
        "album": album_name,
        "source": album_name,
        "audio_mode": "on_vocal",
    })
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2, ensure_ascii=False)
    print(f"  Saved metadata to {meta_path}")

    # 2. Fetch Audio URL (exhigh / 320k)
    print(f"[2/4] Fetching audio URL (320 kbps)...")
    player_url = f"https://interface.music.163.com/api/song/enhance/player/url/v1?ids=[{song_id}]&level=exhigh&encodeType=flac"
    r_player = requests.get(player_url, headers=headers, timeout=15).json()
    data = r_player.get("data", [{}])[0]
    audio_url = data.get("url")
    if not audio_url:
        fallback_url = f"https://music.163.com/song/media/outer/url?id={song_id}.mp3"
        print(f"  Primary player URL empty, falling back to outer URL...")
        audio_url = fallback_url
    
    out_audio = audio_dir / "original.mp3"
    print(f"  Downloading audio to {out_audio}...")
    r_audio = requests.get(audio_url, headers=headers, stream=True, timeout=60)
    with open(out_audio, "wb") as f:
        for chunk in r_audio.iter_content(chunk_size=1024 * 64):
            if chunk:
                f.write(chunk)
    print(f"  Audio downloaded: {out_audio.stat().st_size / 1024 / 1024:.2f} MB")

    # 3. Fetch Lyrics
    print(f"[3/4] Fetching lyrics...")
    lyric_url = f"http://music.163.com/api/song/lyric?os=pc&id={song_id}&lv=-1&kv=-1&tv=-1"
    r_lyric = requests.get(lyric_url, headers=headers, timeout=15).json()
    lrc_text = r_lyric.get("lrc", {}).get("lyric", "")
    out_lrc = lyrics_dir / "lyrics.lrc"
    with open(out_lrc, "w", encoding="utf-8") as f:
        f.write(lrc_text)
    print(f"  Lyrics saved to {out_lrc} ({len(lrc_text)} chars)")

    # 4. Fetch Album Cover Image
    if pic_url:
        print(f"[4/4] Fetching album cover...")
        out_cover = bg_dir / "cover.jpg"
        r_pic = requests.get(pic_url, headers=headers, timeout=30)
        with open(out_cover, "wb") as f:
            f.write(r_pic.content)
        print(f"  Album cover saved to {out_cover} ({out_cover.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"[4/4] Warning: No cover picUrl found in metadata.")

    print("\n[SUCCESS] Asset download completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download assets from 163 for song project")
    parser.add_argument("slug", help="Project slug (e.g. asatsumei_menhe_raw)")
    parser.add_argument("song_id", type=int, help="163 Song ID (e.g. 2650758031)")
    args = parser.parse_args()
    download_assets(args.slug, args.song_id)
