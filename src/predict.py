

import sys
import subprocess
import shutil
import tempfile
import numpy as np
from pathlib import Path

# ── Resolve project root so imports work regardless of CWD ────────────────────
ROOT = Path(__file__).resolve().parent.parent
SRC  = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from features import extract_audio_features, extract_frame_features  

# ── Constants ─────────────────────────────────────────────────────────────────
FFMPEG_PATH  = r"D:\ffmpeg\bin\ffmpeg.exe"
MODEL_PATH   = ROOT / "model.pkl"

SAMPLE_RATE  = 16000   # Hz — must match training
CHANNELS     = 1       # mono
FRAMES_FPS   = 5       # approximate fps for frame extraction

# Feature order MUST match model.py → COMBINED_FEATURES
FEATURE_ORDER = [
    "energy_mean", "energy_var",
    "zcr_mean",    "zcr_var",
    "spectral_centroid_mean", "spectral_centroid_var",
    "pause_ratio", "speech_rate",
    "face_ratio",  "smile_ratio",
]

TARGET_LABELS = [
    "confidence",
    "nervousness",
    "professionalism",
    "friendliness",
    "communication",
]


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def extract_video_data(video_path: Path, tmp_audio: Path, tmp_frames: Path) -> bool:
    """
    Extract audio (WAV 16kHz mono) and frames (~5 fps) from *video_path*
    into the provided temporary paths.

    Parameters
    ----------
    video_path : Path   — input video file
    tmp_audio  : Path   — destination WAV file (will be created)
    tmp_frames : Path   — destination folder for JPEG frames (will be created)

    Returns True on success, False on any FFmpeg failure.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        print(f"  [ERROR] Video file not found: {video_path}")
        return False

    # ── Audio ─────────────────────────────────────────────────────────────────
    print(f"  Extracting audio → {tmp_audio.name}")
    audio_cmd = [
        FFMPEG_PATH,
        "-y",                          # overwrite without prompt
        "-i",  str(video_path),
        "-vn",                         # no video
        "-acodec", "pcm_s16le",        # uncompressed PCM
        "-ar",  str(SAMPLE_RATE),      # 16 kHz
        "-ac",  str(CHANNELS),         # mono
        str(tmp_audio),
    ]
    result = subprocess.run(audio_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode != 0:
        print("  [ERROR] FFmpeg failed during audio extraction.")
        return False
    print("  [OK] Audio extracted.")

    # ── Frames ────────────────────────────────────────────────────────────────
    tmp_frames.mkdir(parents=True, exist_ok=True)
    print(f"  Extracting frames (~{FRAMES_FPS} fps) → {tmp_frames.name}/")
    frames_cmd = [
        FFMPEG_PATH,
        "-y",
        "-i",  str(video_path),
        "-vf", f"fps={FRAMES_FPS}",
        "-q:v", "2",                   # high quality JPEG
        str(tmp_frames / "frame_%04d.jpg"),
    ]
    result = subprocess.run(frames_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode != 0:
        print("  [ERROR] FFmpeg failed during frame extraction.")
        return False

    frame_count = len(list(tmp_frames.glob("frame_*.jpg")))
    print(f"  [OK] {frame_count} frame(s) extracted.")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def get_features(tmp_audio: Path, tmp_frames: Path) -> np.ndarray | None:
    """
    Run extract_audio_features() and extract_frame_features() and return a
    flat 1-D numpy array in the exact order defined by FEATURE_ORDER.

    Returns None if either feature set is unavailable.
    """
    print("\n  ── Feature extraction ──")

    audio_feats = extract_audio_features(tmp_audio)
    if audio_feats is None:
        print("  [ERROR] Audio feature extraction failed.")
        return None
    print("  [OK] Audio features extracted.")

    frame_feats = extract_frame_features(tmp_frames)
    if frame_feats is None:
        print("  [ERROR] Frame feature extraction failed.")
        return None
    print("  [OK] Frame features extracted.")

    # Merge and enforce ordering
    combined = {**audio_feats, **frame_feats}

    missing = [k for k in FEATURE_ORDER if k not in combined]
    if missing:
        print(f"  [ERROR] Missing features: {missing}")
        return None

    vector = np.array([combined[k] for k in FEATURE_ORDER], dtype=np.float64)
    return vector


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — LOAD MODEL
# ═══════════════════════════════════════════════════════════════════════════════

def load_model(model_path: Path = MODEL_PATH):
    """
    Load a trained scikit-learn model from *model_path* using joblib (preferred)
    or pickle as a fallback.

    Returns the model object, or None on failure.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        print(f"  [ERROR] Model file not found: {model_path}")
        print("  Hint: run the training pipeline first (main.py) and save the model.")
        return None

    # Try joblib first (faster for sklearn objects)
    try:
        import joblib
        mdl = joblib.load(model_path)
        print(f"  [OK] Model loaded via joblib ← {model_path.name}")
        return mdl
    except Exception:
        pass

    # Fallback to pickle
    try:
        import pickle
        with open(model_path, "rb") as f:
            mdl = pickle.load(f)
        print(f"  [OK] Model loaded via pickle ← {model_path.name}")
        return mdl
    except Exception as e:
        print(f"  [ERROR] Failed to load model: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 5 — PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════

def predict_scores(model, feature_vector: np.ndarray) -> dict | None:
    """
    Run inference and return a dict mapping each TARGET_LABEL to a score (0–100).

    Parameters
    ----------
    model          — trained sklearn-compatible model
    feature_vector — 1-D numpy array with shape (len(FEATURE_ORDER),)
    """
    if model is None or feature_vector is None:
        return None

    # sklearn expects shape (n_samples, n_features)
    X = feature_vector.reshape(1, -1)

    try:
        raw = model.predict(X)          # shape: (1, n_targets)
    except Exception as e:
        print(f"  [ERROR] Model prediction failed: {e}")
        return None

    predictions = raw[0]

    scores = {}
    for label, value in zip(TARGET_LABELS, predictions):
        # Clamp to [0, 100] and round to nearest integer
        score = int(round(float(np.clip(value, 0.0, 100.0))))
        scores[label] = score

    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 6 — OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

def print_results(scores: dict, video_name: str) -> None:
    """Pretty-print the prediction results."""
    bar_width = 30

    print(f"\n{'='*50}")
    print(f"  INTERVIEW SCORE REPORT")
    print(f"  Video : {video_name}")
    print(f"{'='*50}")

    for label in TARGET_LABELS:
        score = scores.get(label, 0)
        filled = int(round(score / 100 * bar_width))
        bar    = "█" * filled + "░" * (bar_width - filled)
        print(f"  {label.capitalize():<18} [{bar}]  {score:>3}/100")

    print(f"{'='*50}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 7 — CLEANUP
# ═══════════════════════════════════════════════════════════════════════════════

def _cleanup(tmp_audio: Path, tmp_frames: Path) -> None:
    """Remove temporary audio file and frames folder silently."""
    try:
        if tmp_audio.exists():
            tmp_audio.unlink()
    except Exception:
        pass
    try:
        if tmp_frames.exists():
            shutil.rmtree(tmp_frames, ignore_errors=True)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API — orchestrates all phases
# ═══════════════════════════════════════════════════════════════════════════════

def predict_video(
    video_path: str | Path,
    model_path: str | Path = MODEL_PATH,
    verbose: bool = True,
) -> dict | None:
    """
    End-to-end prediction for a single interview video.

    Parameters
    ----------
    video_path : path to the input MP4 (or any FFmpeg-supported format)
    model_path : path to the saved model file (default: project root/model.pkl)
    verbose    : whether to print progress and results

    Returns
    -------
    dict with keys matching TARGET_LABELS, values in [0, 100],
    or None if any phase fails.
    """
    video_path = Path(video_path)
    model_path = Path(model_path)

    if verbose:
        print(f"\n{'='*50}")
        print(f"  INTERVIEW ANALYZER — PREDICTION")
        print(f"{'='*50}")
        print(f"  Input : {video_path}")

    # Use a system temp directory so we never pollute the project tree
    tmp_dir = Path(tempfile.mkdtemp(prefix="interview_pred_"))
    tmp_audio  = tmp_dir / (video_path.stem + "_audio.wav")
    tmp_frames = tmp_dir / (video_path.stem + "_frames")

    try:
        # ── Phase 2: Preprocessing ────────────────────────────────────────────
        if verbose:
            print("\n  ── Preprocessing ──")
        ok = extract_video_data(video_path, tmp_audio, tmp_frames)
        if not ok:
            return None

        # ── Phase 3: Feature extraction ───────────────────────────────────────
        feature_vector = get_features(tmp_audio, tmp_frames)
        if feature_vector is None:
            return None

        # ── Phase 4: Load model ───────────────────────────────────────────────
        if verbose:
            print("\n  ── Loading model ──")
        model = load_model(model_path)
        if model is None:
            return None

        # ── Phase 5: Predict ─────────────────────────────────────────────────
        if verbose:
            print("\n  ── Running prediction ──")
        scores = predict_scores(model, feature_vector)
        if scores is None:
            return None

        # ── Phase 6: Output ───────────────────────────────────────────────────
        if verbose:
            print_results(scores, video_path.name)

        return scores

    finally:
        # ── Phase 7: Cleanup ─────────────────────────────────────────────────
        _cleanup(tmp_audio, tmp_frames)
        try:
            tmp_dir.rmdir()         # remove now-empty parent temp dir
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
# CLI entry-point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Interview Analyzer — predict scores for a new video."
    )
    parser.add_argument(
        "video",
        help="Path to the input video file (e.g. data/videos/my_interview.mp4)",
    )
    parser.add_argument(
        "--model",
        default=str(MODEL_PATH),
        help=f"Path to the trained model file (default: {MODEL_PATH})",
    )
    args = parser.parse_args()

    result = predict_video(args.video, model_path=args.model)

    if result is None:
        print("\n  [FAILED] Could not produce a prediction. Check errors above.\n")
        sys.exit(1)
    else:
        sys.exit(0)
