"""Song project scaffolding tool for NicoKara / KTV production.

This module creates a standardized song workspace under `projects/<slug>`
by cloning `projects/_template` and populating its `song_meta.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class SongConfig:
    """Configuration parameters for a newly initialized song project.

    Attributes:
        slug: Normalized directory name for the song workspace.
        title: Display title of the track.
        artist: Name of the performing or original artist.
        language: Language code (e.g., 'ja', 'zh', 'en').
        audio_mode: Audio track mode ('off_vocal', 'lr_channel', 'dual_stream').
        bpm: Beats per minute of the track.
        source_pv: Optional URL or note indicating the source PV video.
        tags: List of categorization tags.
    """

    slug: str
    title: str
    artist: str
    language: str
    audio_mode: str
    bpm: int
    source_pv: str
    tags: list[str]
    composer: str = ""
    vocal: str = ""
    source: str = ""


def sanitize_slug(name: str) -> str:
    """Normalize input name into a safe filesystem folder slug.

    Args:
        name: Raw project folder name provided by the user.

    Returns:
        Sanitized string containing only alphanumeric characters, underscores,
        and hyphens.

    Raises:
        ValueError: If the sanitized string evaluates to empty.
    """
    cleaned = re.sub(r'[\\/*?:"<>|]', "", name).strip()
    slug = re.sub(r"\s+", "_", cleaned)
    if not slug:
        raise ValueError(f"Project name '{name}' resulted in an empty slug.")
    return slug


def create_project(
    workspace_root: Path,
    config: SongConfig,
    *,
    force: bool = False,
) -> Path:
    """Scaffold a new song workspace based on `projects/_template`.

    Args:
        workspace_root: Root directory of the repository (`nikokara`).
        config: Song metadata configuration.
        force: If True, overwrite an existing project folder.

    Returns:
        Path to the newly initialized song directory.

    Raises:
        FileNotFoundError: If `projects/_template` does not exist.
        FileExistsError: If destination folder already exists and force is False.
        OSError: If copying files or writing metadata fails.
    """
    template_dir = workspace_root / "projects" / "_template"
    if not template_dir.is_dir():
        raise FileNotFoundError(
            f"Template directory does not exist at '{template_dir}'."
        )

    destination_dir = workspace_root / "projects" / config.slug
    if destination_dir.exists():
        if not force:
            raise FileExistsError(
                f"Project folder '{destination_dir}' already exists. Use --force to overwrite."
            )
        shutil.rmtree(destination_dir)

    try:
        shutil.copytree(template_dir, destination_dir)
    except OSError as err:
        raise OSError(
            f"Failed to copy template tree to '{destination_dir}': {err}"
        ) from err

    meta_file = destination_dir / "song_meta.json"
    meta_payload = {
        "title": config.title,
        "artist": config.artist,
        "composer": config.composer,
        "vocal": config.vocal,
        "source": config.source,
        "language": config.language,
        "audio_mode": config.audio_mode,
        "source_pv": config.source_pv,
        "bpm": config.bpm,
        "tags": config.tags,
        "created_at": date.today().isoformat(),
        "notes": f"Scaffolded with new_song.py on {date.today().isoformat()}.",
    }

    try:
        with meta_file.open("w", encoding="utf-8") as file_handle:
            json.dump(meta_payload, file_handle, ensure_ascii=False, indent=2)
    except OSError as err:
        raise OSError(
            f"Failed to write metadata to '{meta_file}': {err}"
        ) from err

    return destination_dir


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for new song creation.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="new_song.py",
        description="Scaffold a new NicoKara / KTV project from projects/_template.",
    )
    parser.add_argument(
        "--name",
        "-n",
        required=True,
        help="Folder name for the project (e.g. 'melt_ryo', 'dry_flower').",
    )
    parser.add_argument(
        "--title",
        "-t",
        default="",
        help="Song display title (e.g. 'メルト'). Defaults to project name.",
    )
    parser.add_argument(
        "--artist",
        "-a",
        default="Unknown Artist",
        help="Artist name (e.g. 'supercell feat. 初音ミク').",
    )
    parser.add_argument(
        "--composer",
        "-c",
        default="",
        help="Composer name (e.g. 'Taishi').",
    )
    parser.add_argument(
        "--vocal",
        "-v",
        default="",
        help="Vocalist name (e.g. 'みとせのりこ').",
    )
    parser.add_argument(
        "--source",
        "-s",
        default="",
        help="Source work or album name (e.g. 'Missing-X-Link').",
    )
    parser.add_argument(
        "--lang",
        "-l",
        choices=["ja", "zh", "en", "ko"],
        default="ja",
        help="Primary lyrics language (default: ja).",
    )
    parser.add_argument(
        "--mode",
        "-m",
        choices=["on_vocal", "off_vocal", "lr_channel", "dual_stream"],
        default="on_vocal",
        help="Default audio mode: 'on_vocal' (with original vocals), 'off_vocal' (pure inst), 'lr_channel' (L inst / R vocal), 'dual_stream' (2 stereo tracks).",
    )
    parser.add_argument(
        "--bpm",
        type=int,
        default=120,
        help="Song tempo in BPM (default: 120).",
    )
    parser.add_argument(
        "--source-pv",
        default="",
        help="URL or note about source PV video.",
    )
    parser.add_argument(
        "--tags",
        default="nikokara,ktv",
        help="Comma-separated tag list (default: 'nikokara,ktv').",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing song project directory if it already exists.",
    )
    return parser


def main() -> int:
    """CLI entrypoint for song project scaffolding.

    Returns:
        Exit code: 0 for success, non-zero for failure.
    """
    parser = build_parser()
    args = parser.parse_args()

    workspace_root = Path(__file__).resolve().parent.parent
    try:
        slug = sanitize_slug(args.name)
        title = args.title.strip() if args.title.strip() else slug
        tag_list = [tag.strip() for tag in args.tags.split(",") if tag.strip()]

        config = SongConfig(
            slug=slug,
            title=title,
            artist=args.artist.strip(),
            language=args.lang,
            audio_mode=args.mode,
            bpm=args.bpm,
            source_pv=args.source_pv.strip(),
            tags=tag_list,
            composer=args.composer.strip(),
            vocal=args.vocal.strip(),
            source=args.source.strip(),
        )

        project_path = create_project(workspace_root, config, force=args.force)
        print(f"[OK] Successfully initialized project: {project_path}")
        print("     Metadata saved to: song_meta.json")
        print("\nNext steps:")
        print(f"  1. Copy audio to:    projects/{slug}/01_audio/ (instrumental.wav, vocal.wav)")
        print(f"  2. Create lyrics at: projects/{slug}/02_lyrics/ (timing.ass)")
        print(f"  3. Add background:   projects/{slug}/03_video_bg/ (pv_bg.mp4)")
        print(f"  4. Build video:      python scripts/build_ktv_video.py projects/{slug} --mode {args.mode}")
        return 0

    except (ValueError, FileNotFoundError, FileExistsError, OSError) as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
