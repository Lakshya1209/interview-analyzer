import json
import subprocess
from pathlib import Path

FFMPEG_PATH    = r"D:\ffmpeg\bin\ffmpeg.exe"
FFPROBE_PATH   = r"D:\ffmpeg\bin\ffprobe.exe"
VIDEOS_DIR     = Path(__file__).resolve().parent.parent / "data" / "videos"
FRAMES_OUT_DIR = Path(__file__).resolve().parent.parent / "extracted" / "frames"

TARGET_FRAMES = 1000
DEFAULT_FPS   = 5.0
MIN_FPS       = 0.1
MAX_FPS       = 30.0


def get_video_duration(video_path: Path) -> float | None:
    cmd = [
        FFPROBE_PATH, "-v", "quiet",
        "-print_format", "json", "-show_streams",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
        data = json.loads(result.stdout)
        for stream in data.get("streams", []):
            if duration := stream.get("duration"):
                return float(duration)
    except Exception:
        pass
    return None


def calculate_fps(duration: float) -> float:
    fps = TARGET_FRAMES / duration if duration > 0 else DEFAULT_FPS
    return round(max(MIN_FPS, min(MAX_FPS, fps)), 4)


def extract_frames(video_path: Path, output_dir: Path) -> bool:
    video_folder = output_dir / video_path.stem
    video_folder.mkdir(parents=True, exist_ok=True)

    existing = list(video_folder.glob("frame_*.jpg"))
    if existing:
        print(f"  [SKIP] {video_path.stem}/ already has {len(existing)} frame(s).")
        return True

    print(f"  Extracting frames from {video_path.name}")

    duration = get_video_duration(video_path)
    fps = calculate_fps(duration) if duration else DEFAULT_FPS
    print(f"    Duration: {duration:.1f}s | FPS: {fps} | ~{int(duration * fps)} frames" if duration else f"    FPS: {fps} (default)")

    cmd = [
        FFMPEG_PATH, "-y",
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-q:v", "2",
        str(video_folder / "frame_%04d.jpg"),
    ]

    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if result.returncode != 0:
        print(f"  [ERROR] FFmpeg failed for {video_path.name}")
        return False

    count = len(list(video_folder.glob("frame_*.jpg")))
    print(f"  [OK] {count} frames → {video_path.stem}/")
    return True


def run() -> None:
    FRAMES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(VIDEOS_DIR.glob("*.mp4"))

    if not videos:
        print("[WARN] No .mp4 files found.")
        return

    print(f"\n{'='*45}\n  FRAME EXTRACTION ({len(videos)} video(s))\n{'='*45}")

    success = sum(extract_frames(v, FRAMES_OUT_DIR) for v in videos)
    print(f"\n  Done. {success}/{len(videos)} processed.\n")


if __name__ == "__main__":
    run()
