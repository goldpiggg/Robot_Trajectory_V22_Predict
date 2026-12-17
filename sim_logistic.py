"""Sim 전용 2특성 L2 로지스틱 회귀의 저장 형식과 실행 계산."""

import json
import math
from pathlib import Path


FEATURES = ("speed_mean_carry", "wr_p_med_carry")
FEATURE_EXTRACTION = "raw_carry_before_release"
REGULARIZATION_C = 0.1
THRESHOLD = 0.5
SCORE_SCALE = 20.0


class SimLogistic:
    def __init__(self, model):
        self.features = tuple(model["features"])
        self.bounds = tuple(zip(model["min"], model["max"]))
        self.mean = tuple(model["mean"])
        self.scale = tuple(model["scale"])
        self.coef = tuple(model["coef"])
        self.intercept = model["intercept"]
        if (self.features != FEATURES or model["feature_extraction"] != FEATURE_EXTRACTION
                or model["threshold"] != THRESHOLD
                or model["regularization_C"] != REGULARIZATION_C
                or any(len(model[key]) != len(FEATURES)
                       for key in ("min", "max", "mean", "scale", "coef"))
                or not all(math.isfinite(v) for v in (
                    *model["min"], *model["max"], *self.mean, *self.scale,
                    *self.coef, self.intercept
                ))
                or any(sd <= 0 for sd in self.scale)
                or any(lo > hi for lo, hi in self.bounds)):
            raise ValueError("Sim 로지스틱 모델의 특성 또는 파라미터가 유효하지 않습니다.")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def evaluate(self, features):
        """성공 점수용 로그오즈, 특성별 로그오즈 기여, 잘린 특성 이름."""
        contributions = []
        clipped = []
        for name, (lo, hi), mean, sd, coef in zip(
            self.features, self.bounds, self.mean, self.scale, self.coef
        ):
            value = features[name]
            if not math.isfinite(value):
                raise ValueError(f"Sim 특성 계산 실패: {name}")
            limited = min(hi, max(lo, value))
            if limited != value:
                clipped.append(name)
            contributions.append(coef * (limited - mean) / sd)
        return self.intercept + sum(contributions), contributions, clipped
