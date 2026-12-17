"""2차 Sim 로그와 최종 라벨로 데모용 2특성 모델을 학습한다."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import process_file  # noqa: E402
from sim_logistic import (  # noqa: E402
    FEATURE_EXTRACTION, FEATURES, REGULARIZATION_C, THRESHOLD, SimLogistic,
)


def unpack_training_data(source, folder):
    """라벨 표와 학습 로그만 고정된 임시 디렉터리에 푼다."""
    with ZipFile(source) as archive:
        for entry in archive.infolist():
            name = Path(entry.filename).name
            if name == "labels.csv" or (name.startswith("episode_") and name.endswith(".csv")):
                target = folder / name
                if target.exists():
                    raise ValueError(f"ZIP 내부에 파일 이름이 중복됩니다: {name}")
                target.write_bytes(archive.read(entry))


def load_training_data(folder):
    paths = sorted(folder.rglob("labels.csv"))
    if len(paths) != 1:
        raise ValueError("최종 라벨 열이 있는 labels.csv가 한 개 필요합니다.")
    labels = pd.read_csv(paths[0], encoding="utf-8-sig")
    if (not {"episode", "최종_라벨"} <= set(labels.columns)
            or labels.episode.duplicated().any()
            or not labels["최종_라벨"].isin(["success", "fail"]).all()):
        raise ValueError("labels.csv의 에피소드 또는 최종 라벨이 유효하지 않습니다.")
    by_episode = {}
    for path in folder.rglob("episode_*.csv"):
        if path.stem in by_episode:
            raise ValueError(f"동일 에피소드의 CSV가 중복됩니다: {path.stem}")
        by_episode[path.stem] = path
    if set(labels.episode) != set(by_episode):
        raise ValueError("최종 라벨과 Sim 로그의 에피소드 목록이 일치하지 않습니다.")
    features = []
    for episode in labels.episode:
        row = process_file(by_episode[episode], include_sim_features=True)["sim_features"]
        if row is None:
            raise ValueError(f"놓기 전 운반 특성을 계산할 수 없습니다: {episode}")
        features.append([row[name] for name in FEATURES])
    return np.asarray(features), (labels["최종_라벨"] == "success").to_numpy(), labels.episode.tolist()


def fit_model(x, y, episodes):
    if len(set(y)) != 2:
        raise ValueError("성공과 실패 라벨이 모두 있어야 학습할 수 있습니다.")
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    classifier = LogisticRegression(C=REGULARIZATION_C, max_iter=5000, tol=1e-10).fit(z, y)
    model = {
        "features": list(FEATURES),
        "feature_extraction": FEATURE_EXTRACTION,
        "regularization_C": REGULARIZATION_C,
        "threshold": THRESHOLD,
        "min": x.min(axis=0).tolist(),
        "max": x.max(axis=0).tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "trial_count": len(y),
        "successful_trials": int(y.sum()),
        "training_episodes": episodes,
    }
    restored = SimLogistic(model)
    logits = [restored.evaluate(dict(zip(FEATURES, row)))[0] for row in x]
    np.testing.assert_allclose(logits, classifier.decision_function(z), atol=1e-10)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="최종 라벨이 포함된 Sim ZIP 또는 압축을 푼 디렉터리")
    parser.add_argument("--out", type=Path, default=ROOT / "models_sim_logistic.json")
    args = parser.parse_args()
    if args.dataset.is_dir():
        x, y, episodes = load_training_data(args.dataset)
    else:
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            unpack_training_data(args.dataset, folder)
            x, y, episodes = load_training_data(folder)
    model = fit_model(x, y, episodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Sim {len(y)}건(성공 {int(y.sum())}건) → {args.out}")


if __name__ == "__main__":
    main()
