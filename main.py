import sys
import time
import argparse
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

import extract_audio
import extract_frames
import features
import model


def run_training_pipeline() -> None:
    """Run the full training pipeline: audio → frames → features → model."""
    start = time.time()

    print("\n" + "="*45)
    print("  INTERVIEW ANALYZER — PREPROCESSING PIPELINE")
    print("="*45)

    print("\n─── Phase 1: Audio Extraction ───")
    t = time.time()
    extract_audio.run()
    print(f"  Completed in {time.time() - t:.1f}s")

    print("─── Phase 2: Frame Extraction ───")
    t = time.time()
    extract_frames.run()
    print(f"  Completed in {time.time() - t:.1f}s")

    print("─── Phase 3: Feature Extraction ───")
    t = time.time()
    features.run()
    print(f"  Completed in {time.time() - t:.1f}s")

    print("─── Phase 4: Model Training ───")
    t = time.time()
    model.run()
    print(f"  Completed in {time.time() - t:.1f}s")

    print(f"\n{'='*45}")
    print(f"  DONE  — Total: {time.time() - start:.1f}s")
    print(f"{'='*45}\n")


def run_prediction(video_path: str, model_path: str | None = None) -> None:
    """Run the prediction module on a single video."""
    from predict import predict_video, MODEL_PATH

    mp = model_path if model_path else str(MODEL_PATH)
    result = predict_video(video_path, model_path=mp)

    if result is None:
        print("\n  [FAILED] Prediction could not be completed.\n")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Interview Analyzer — training pipeline and prediction tool."
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Sub-command: train
    subparsers.add_parser("train", help="Run the full training pipeline")

    # Sub-command: predict
    pred_parser = subparsers.add_parser("predict", help="Predict scores for a new video")
    pred_parser.add_argument(
        "video",
        help="Path to the input video (e.g. data/videos/my_interview.mp4)",
    )
    pred_parser.add_argument(
        "--model",
        default=None,
        help="Path to the saved model.pkl (default: project root/model.pkl)",
    )

    args = parser.parse_args()

    if args.command == "predict":
        run_prediction(args.video, args.model)
    else:
        # Default behaviour (no sub-command, or "train"): run the full pipeline
        run_training_pipeline()
