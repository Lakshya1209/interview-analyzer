import subprocess
from pathlib import Path

FFMPEG_PATH   = r"D:\ffmpeg\bin\ffmpeg.exe"
VIDEOS_DIR    = Path(__file__).resolve().parent.parent / "data" / "videos"
AUDIO_OUT_DIR = Path(__file__).resolve().parent.parent / "extracted" / "audio"

SAMPLE_RATE = 16000
CHANNELS    = 1


def extract_audio(video_path: Path, output_dir: Path) -> bool:
    wav_name   = video_path.stem + ".wav"
    output_wav = output_dir / wav_name

    if output_wav.exists():
        print(f"  [SKIP] {wav_name} already exists.")
        return True

    print(f"  Extracting audio from {video_path.name}")

    cmd = [
        FFMPEG_PATH,
        "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(SAMPLE_RATE),
        "-ac", str(CHANNELS),
        str(output_wav),
    ]

    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if result.returncode != 0:
        print(f"  [ERROR] FFmpeg failed for {video_path.name}")
        return False

    print(f"  [OK] {output_wav.name}")
    return True


def run() -> None:
    AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(VIDEOS_DIR.glob("*.mp4"))

    if not videos:
        print("[WARN] No .mp4 files found.")
        return

    print(f"\n{'='*45}\n  AUDIO EXTRACTION ({len(videos)} video(s))\n{'='*45}")

    success = sum(extract_audio(v, AUDIO_OUT_DIR) for v in videos)
    print(f"\n  Done. {success}/{len(videos)} extracted.\n")


if __name__ == "__main__":
    run()