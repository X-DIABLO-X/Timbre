"""
FFmpeg libass Offline Burn-In Wrapper
Reference: docs/07_client_and_rendering/ffmpeg_ass_burnin.md (Section 3)
"""

from pathlib import Path
import subprocess
from typing import List

try:
    from backend.schemas.caption_spec import CaptionSpec
except ImportError:
    from typing import Any
    CaptionSpec = Any  # type: ignore

from frontend_renderer.offline_burnin.ass_compiler import compile_captionspec_to_ass


def _escape_ffmpeg_filter_path(p: Path) -> str:
    """Escape path for FFmpeg libass filter (handles Windows drive colons like D:/...)."""
    s = p.resolve().as_posix()
    return s.replace(":", "\\:").replace("'", "\\'")


def burn_captions_into_video(
    input_video_path: str,
    output_video_path: str,
    specs: List[CaptionSpec],
    fonts_dir: str = "frontend_renderer/assets/fonts",
    video_width: int = 1920,
    video_height: int = 1080,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    use_nvenc: bool = False,
) -> Path:
    """
    Executes ffmpeg -vf "ass=...:fontsdir=..." to burn-in deterministic CWI captions.
    Supports optional clip rendering (start_sec, duration_sec) and NVENC GPU encoding.
    """
    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path = out_path.with_suffix(".ass")

    ass_content = compile_captionspec_to_ass(
        specs=specs, video_width=video_width, video_height=video_height
    )
    ass_path.write_text(ass_content, encoding="utf-8")

    ass_escaped = _escape_ffmpeg_filter_path(ass_path)
    fonts_path = Path(fonts_dir)
    if fonts_path.exists():
        fonts_escaped = _escape_ffmpeg_filter_path(fonts_path)
        vf_filter = f"ass='{ass_escaped}':fontsdir='{fonts_escaped}'"
    else:
        vf_filter = f"ass='{ass_escaped}'"

    vcodec_args = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
    )

    if start_sec is not None:
        # Clipped render with exact 0.000000 s A/V & subtitle sync:
        # - Place -ss BEFORE -i for fast, frame-accurate seeking that resets both video and audio PTS to 0.
        # - Temporarily offset video PTS by +start_sec before libass so original ASS timestamps match
        #   to the exact millisecond, then reset output video PTS to 0 via setpts=PTS-STARTPTS.
        # - Re-encode audio cleanly with aresample=async=1:first_pts=0 (eliminating HE-AAC copy 40 ms offset).
        clipped_vf = f"setpts=PTS+{start_sec}/TB,{vf_filter},setpts=PTS-STARTPTS"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(start_sec),
            "-i",
            str(input_video_path),
        ]
        if duration_sec is not None:
            cmd.extend(["-t", str(duration_sec)])
        cmd.extend([
            "-vf",
            clipped_vf,
            *vcodec_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-af",
            "aresample=async=1:first_pts=0",
            "-sn",
            str(out_path),
        ])
    else:
        # Full-movie render: stream-copy audio cleanly with zero re-encoding loss
        cmd = ["ffmpeg", "-y", "-i", str(input_video_path)]
        if duration_sec is not None:
            cmd.extend(["-t", str(duration_sec)])
        cmd.extend([
            "-vf",
            vf_filter,
            *vcodec_args,
            "-c:a",
            "copy",
            "-sn",
            str(out_path),
        ])

    subprocess.run(cmd, check=True)
    return out_path
