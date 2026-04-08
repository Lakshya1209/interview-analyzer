import json
import numpy as np
import librosa
import cv2
from pathlib import Path

AUDIO_DIR    = Path(__file__).resolve().parent.parent / "extracted" / "audio"
FRAMES_DIR   = Path(__file__).resolve().parent.parent / "extracted" / "frames"
OUTPUT_FILE  = Path(__file__).resolve().parent.parent / "extracted" / "features.json"

FRAME_SAMPLE_STEP  = 10       # process every Nth frame
PAUSE_ENERGY_THRESHOLD = 0.01 # RMS below this → considered a pause

CASCADE_DIR  = cv2.data.haarcascades
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_DIR + "haarcascade_frontalface_default.xml")
SMILE_CASCADE = cv2.CascadeClassifier(CASCADE_DIR + "haarcascade_smile.xml")


# ── Audio ──────────────────────────────────────────────────────────────────────

def extract_audio_features(audio_path: Path) -> dict | None:
    try:
        y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    except Exception as e:
        print(f"  [ERROR] Could not load audio: {e}")
        return None

    duration = librosa.get_duration(y=y, sr=sr)

    rms      = librosa.feature.rms(y=y)[0]
    zcr      = librosa.feature.zero_crossing_rate(y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]

    pause_frames = np.sum(rms < PAUSE_ENERGY_THRESHOLD)
    pause_ratio  = float(pause_frames / len(rms)) if len(rms) > 0 else 0.0
    speech_rate  = round(len(rms) / duration, 4) if duration > 0 else 0.0

    return {
        "duration":                round(float(duration), 3),
        "energy_mean":             round(float(np.mean(rms)), 6),
        "energy_var":              round(float(np.var(rms)), 8),
        "zcr_mean":                round(float(np.mean(zcr)), 6),
        "zcr_var":                 round(float(np.var(zcr)), 8),
        "spectral_centroid_mean":  round(float(np.mean(centroid)), 3),
        "spectral_centroid_var":   round(float(np.var(centroid)), 3),
        "pause_ratio":             round(pause_ratio, 4),
        "speech_rate":             speech_rate,
    }


# ── Video frames ───────────────────────────────────────────────────────────────

def extract_frame_features(frame_folder: Path) -> dict | None:
    frames = sorted(frame_folder.glob("frame_*.jpg"))

    if not frames:
        print(f"  [WARN] No frames found in {frame_folder.name}/")
        return None

    sampled = frames[::FRAME_SAMPLE_STEP]
    total   = len(sampled)

    face_count  = 0
    smile_count = 0

    for frame_path in sampled:
        try:
            img  = cv2.imread(str(frame_path))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            faces = FACE_CASCADE.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            if len(faces) > 0:
                face_count += 1

                for (x, y, w, h) in faces:
                    roi = gray[y:y + h, x:x + w]
                    smiles = SMILE_CASCADE.detectMultiScale(
                        roi, scaleFactor=1.7, minNeighbors=22, minSize=(25, 25)
                    )
                    if len(smiles) > 0:
                        smile_count += 1
                        break

        except Exception:
            continue

    return {
        "face_ratio":  round(face_count  / total, 4) if total > 0 else 0.0,
        "smile_ratio": round(smile_count / total, 4) if total > 0 else 0.0,
    }


# ── Pipeline ───────────────────────────────────────────────────────────────────

def run() -> dict:
    audio_files  = {p.stem: p for p in sorted(AUDIO_DIR.glob("*.wav"))}
    frame_folders = {p.name: p for p in sorted(FRAMES_DIR.iterdir()) if p.is_dir()}

    all_names = sorted(set(audio_files) | set(frame_folders))

    if not all_names:
        print("[WARN] No audio or frame data found.")
        return {}

    print(f"\n{'='*45}\n  FEATURE EXTRACTION ({len(all_names)} video(s))\n{'='*45}")

    results = {}

    for name in all_names:
        print(f"\n  Processing {name}...")
        flat = {}

        if name in audio_files:
            audio_feats = extract_audio_features(audio_files[name])
            if audio_feats:
                flat.update(audio_feats)
                print("    Audio features extracted.")
            else:
                print("    [SKIP] Audio features failed.")
        else:
            print(f"    [WARN] No audio file for {name}.")

        if name in frame_folders:
            frame_feats = extract_frame_features(frame_folders[name])
            if frame_feats:
                flat.update(frame_feats)
                print("    Frame features extracted.")
            else:
                print("    [SKIP] Frame features failed.")
        else:
            print(f"    [WARN] No frame folder for {name}.")

        if flat:
            results[name] = flat

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Saved → {OUTPUT_FILE}")
    print(f"  Done. {len(results)}/{len(all_names)} video(s) processed.\n")

    return results


if __name__ == "__main__":
    run()
