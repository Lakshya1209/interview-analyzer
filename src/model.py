import json
import warnings
import numpy as np
from pathlib import Path
import joblib

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput     import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics         import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent
FEATURES_FILE = ROOT / "extracted" / "features.json"
LABELS_FILE   = ROOT / "labels.json"

# ── Feature groups ─────────────────────────────────────────────────────────────
AUDIO_FEATURES = [
    "energy_mean", "energy_var",
    "zcr_mean",    "zcr_var",
    "spectral_centroid_mean", "spectral_centroid_var",
    "pause_ratio", "speech_rate",
]
VIDEO_FEATURES   = ["face_ratio", "smile_ratio"]
COMBINED_FEATURES = AUDIO_FEATURES + VIDEO_FEATURES

TARGET_COLS = ["confidence", "nervousness", "professionalism", "friendliness", "communication"]


# ── Phase 1 & 2: Load + align data ────────────────────────────────────────────

def load_data() -> tuple[dict, dict]:
    with open(FEATURES_FILE) as f:
        features = json.load(f)
    with open(LABELS_FILE) as f:
        labels = json.load(f)
    return features, labels


def prepare_datasets(features: dict, labels: dict) -> tuple:
    common = sorted(set(features) & set(labels))

    if not common:
        raise ValueError("No common video names found between features.json and labels.json.")

    print(f"  Matched videos: {common}")

    X_all = np.array([[features[n][k] for k in COMBINED_FEATURES] for n in common])
    Y     = np.array([[labels[n][t]   for t in TARGET_COLS]        for n in common])

    audio_idx    = [COMBINED_FEATURES.index(f) for f in AUDIO_FEATURES]
    video_idx    = [COMBINED_FEATURES.index(f) for f in VIDEO_FEATURES]

    X_audio    = X_all[:, audio_idx]
    X_video    = X_all[:, video_idx]
    X_combined = X_all

    return X_audio, X_video, X_combined, Y


# ── Phase 3–5: Train + evaluate ────────────────────────────────────────────────

def make_models() -> dict:
    return {
        "Linear Regression":  MultiOutputRegressor(LinearRegression()),
        "Random Forest":      MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42)),
        "Gradient Boosting":  MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, random_state=42)),
    }


def train_and_evaluate(X: np.ndarray, Y: np.ndarray, label: str, results: list) -> None:
    n = len(X)

    # With only 3 samples train_test_split(test_size=0.2) would leave 0 test samples.
    # We fall back to leave-one-out when the dataset is tiny.
    if n <= 5:
        print(f"\n  [NOTE] Only {n} sample(s) — using leave-one-out cross-validation.")
        use_loo = True
    else:
        use_loo = False

    for model_name, model in make_models().items():
        tag = f"{model_name} | {label}"

        if use_loo:
            maes, r2s = [], []
            for i in range(n):
                idx_train = [j for j in range(n) if j != i]
                idx_test  = [i]
                X_tr, X_te = X[idx_train], X[idx_test]
                Y_tr, Y_te = Y[idx_train], Y[idx_test]
                model.fit(X_tr, Y_tr)
                Y_pred = model.predict(X_te)
                maes.append(mean_absolute_error(Y_te, Y_pred))
                # R² is undefined for a single sample; use 0.0 as placeholder
                r2s.append(0.0)
            mae = float(np.mean(maes))
            r2  = float(np.mean(r2s))
        else:
            X_tr, X_te, Y_tr, Y_te = train_test_split(
                X, Y, test_size=0.2, random_state=42
            )
            model.fit(X_tr, Y_tr)
            Y_pred = model.predict(X_te)
            mae = mean_absolute_error(Y_te, Y_pred)
            r2  = r2_score(Y_te, Y_pred)

        print(f"\n  [{tag}]")
        print(f"    MAE : {mae:.4f}")
        print(f"    R²  : {r2:.4f}")

        results.append({
            "model":   model_name,
            "dataset": label,
            "mae":     round(mae, 4),
            "r2":      round(r2, 4),
        })


# ── Phase 7: Summary table ─────────────────────────────────────────────────────

def print_summary(results: list) -> None:
    col_w = [22, 12, 8, 8]
    header = f"{'Model':<{col_w[0]}} {'Dataset':<{col_w[1]}} {'MAE':>{col_w[2]}} {'R²':>{col_w[3]}}"
    sep    = "─" * sum(col_w)

    print(f"\n\n{'='*50}")
    print("  RESULTS SUMMARY")
    print(f"{'='*50}")
    print(header)
    print(sep)

    for r in results:
        row = (
            f"{r['model']:<{col_w[0]}} "
            f"{r['dataset']:<{col_w[1]}} "
            f"{r['mae']:>{col_w[2]}.4f} "
            f"{r['r2']:>{col_w[3]}.4f}"
        )
        print(row)

    print(sep)

    best_mae = min(results, key=lambda r: r["mae"])
    best_r2  = max(results, key=lambda r: r["r2"])

    print(f"\n  Best MAE → [{best_mae['model']} | {best_mae['dataset']}]  MAE={best_mae['mae']}")
    print(f"  Best R²  → [{best_r2['model']}  | {best_r2['dataset']}]  R²={best_r2['r2']}")
    print(f"\n  ⚠  Dataset has only 3 samples — metrics indicate pipeline")
    print(f"     correctness, not real predictive power.\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def run() -> list:
    print(f"\n{'='*50}")
    print("  MODEL TRAINING & EVALUATION")
    print(f"{'='*50}")

    features, labels = load_data()
    X_audio, X_video, X_combined, Y = prepare_datasets(features, labels)

    datasets = [
        (X_audio,    "Audio-Only"),
        (X_video,    "Video-Only"),
        (X_combined, "Combined"),
    ]

    results = []
    for X, label in datasets:
        print(f"\n{'─'*50}")
        print(f"  Feature set: {label}  (shape: {X.shape})")
        print(f"{'─'*50}")
        train_and_evaluate(X, Y, label, results)

    print_summary(results)
    return results


if __name__ == "__main__":
    run()
