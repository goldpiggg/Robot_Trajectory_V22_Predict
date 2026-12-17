"""
v4 데모 실행 파일 (12/10) — 폴더 안 CSV 전부에 판정·점수·군집을 낸다. 학습하지 않고 저장된 모델만 쓴다.

실행: python predict.py <폴더> [--out results/predictions.csv]
출력 열: file, domain, domain_confidence, domain_reason, arm, pred, prob_success, score, confidence, reason,
         score_detail, cluster_name, cluster_evidence, cluster_far, cluster_note, warning, error
"""
import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KOR, REAL_DT_MAX, EpisodeError, process_file  # noqa: E402
from sim_logistic import SCORE_SCALE, SimLogistic  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_MODEL_PATH = os.path.join(HERE, "models_sim_logistic.json")


def decide_domain(dt, gap, gap_sim):
    """09 #1: 작업 팔은 쓰지 않는다. 손가락 명령−state 차가 우선, 기록 간격은 보조.
    둘이 같으면 '확정', 엇갈리거나 하나만 있으면 손가락 차(없으면 간격)를 따르고 '추정', 둘 다 없으면 '불확실'."""
    c_gap = None if not np.isfinite(gap) else ("sim" if gap > gap_sim else "real")
    c_dt = None if not np.isfinite(dt) else ("real" if dt < REAL_DT_MAX else "sim")
    reason = f"손가락 명령−state {gap:.2f}→{c_gap or '?'}, 기록 간격 {dt:.3f}초→{c_dt or '?'}"
    if c_gap and c_dt:
        if c_gap == c_dt:
            return c_gap, "확정", reason
        return c_gap, "추정", reason + " (엇갈림: 손가락 차를 따름)"
    if c_gap or c_dt:
        return (c_gap or c_dt), "추정", reason + " (단서 1개)"
    return "real", "불확실", reason + " (단서 없음)"


def level(p):
    d = abs(p - 0.5)
    return "높음" if d >= 0.3 else ("보통" if d >= 0.15 else "낮음")


def contributions(model, X):
    est = model.best_estimator_
    return est.named_steps["lr"].coef_[0] * est.named_steps["sc"].transform(X)[0]


def assign_cluster(cl, x19):
    P = cl["space"].transform(x19)
    dist = np.linalg.norm(cl["kmeans"].cluster_centers_ - P, axis=1)
    c = int(np.argmin(dist))
    note = "; ".join(n for n in (cl["notes"][c], "구조 약함" if cl["weak"] else "") if n)
    return cl["names"][c], cl["evidence"][c], bool(dist[c] > cl["far_q95"]), note


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default=os.path.join("results", "predictions.csv"))
    ap.add_argument("--model", default=os.path.join(HERE, "models_v4.joblib"))
    ap.add_argument("--sim-model", default=SIM_MODEL_PATH, help="Sim 2특성 로지스틱 모델 JSON")
    ap.add_argument("--legacy-sim", action="store_true", help="지정한 v4 번들의 기존 Sim 분기 사용")
    a = ap.parse_args()
    B = joblib.load(a.model)
    sim_logistic = None if a.legacy_sim else SimLogistic.load(a.sim_model)
    F = B["features"]
    files = sorted(Path(a.folder).rglob("*.csv"))
    rows = []
    for p in files:
        r = dict(file=p.name, domain="", domain_confidence="", domain_reason="", arm="", pred="", prob_success=np.nan,
                 score=np.nan, confidence="", reason="", score_detail="", cluster_name="", cluster_evidence="",
                 cluster_far="", cluster_note="", warning="", error="")
        try:
            res = process_file(p, include_sim_features=sim_logistic is not None)
            dom, dconf, why = decide_domain(res["dt"], res["gap"], B["gap_sim"])
            r.update(domain=dom, domain_confidence=dconf, domain_reason=why, arm=res["arm"])
            f = res["feats"]
            if f is None:
                r.update(pred="실패", score=0.0, prob_success=0.0, confidence="규칙", reason="쥐기 명령이 없음 → 규칙상 실패 0점",
                         cluster_name="(쥐기 없음)")
                rows.append(r); continue
            use_sim_logistic = dom == "sim" and sim_logistic is not None
            X = None if use_sim_logistic else np.array([[f[c] for c in F]], float)
            x19 = np.array([[f[c] for c in B["clusters"][dom]["features"]]], float)
            if X is not None and not np.all(np.isfinite(X)):
                raise EpisodeError("특징 계산 실패(NaN)")
            model, k = B["real_model"], B["k_score"]
            warn = ""
            if not use_sim_logistic and not (dom == "sim" and B["step"] == 3):
                if dom == "sim" and B["step"] == 1:
                    clip, cols = B["sim_model"].named_steps["clip"], [B["sim_feature"]]
                    xc = np.array([[f[B["sim_feature"]]]], float)
                else:
                    clip, cols, xc = model.best_estimator_.named_steps["clip"], F, X
                out_i = np.where(clip.outside(xc)[0])[0]
                if len(out_i):
                    warn = "학습 범위 밖 → 잘림: " + ", ".join(KOR.get(cols[i], cols[i]) for i in out_i)
            if use_sim_logistic:
                sim_features = res["sim_features"]
                if sim_features is None:
                    raise EpisodeError("놓기 전 운반 구간의 유효한 관절 샘플이 부족합니다.")
                L, contrib, clipped = sim_logistic.evaluate(sim_features)
                k, names = SCORE_SCALE, sim_logistic.features
                if clipped:
                    warn = "학습 범위 밖 → 잘림: " + ", ".join(KOR.get(c, c) for c in clipped)
                why_m = "sim 2특성 L2 로지스틱 회귀 (놓기 전 관절 로그)"
            elif dom == "real":
                L = float(np.log(np.clip(model.predict_proba(X)[0, 1], 1e-6, 1 - 1e-6) /
                                 np.clip(model.predict_proba(X)[0, 0], 1e-6, 1)))
                why_m = "real 모델"
                contrib, names = contributions(model, X), F
            elif B["step"] == 1:
                xs = np.array([[f[B["sim_feature"]]]], float)
                pr = B["sim_model"].predict_proba(xs)[0, 1]
                L, k = float(np.log(pr / (1 - pr))), B["k_sim"]
                why_m = f"sim ①: {KOR.get(B['sim_feature'], B['sim_feature'])} 1개 모델"
                contrib, names = np.array([L]), [B["sim_feature"]]
            elif B["step"] == 2:
                pr = np.clip(model.predict_proba(X)[0, 1], 1e-6, 1 - 1e-6)
                L = float(np.log(pr / (1 - pr)) + B["sim_shift"])
                why_m = f"sim ②: real 모델 적용, 성공 비율만 sim에 맞춤(로그오즈 {B['sim_shift']:+.3f})"
                contrib, names = contributions(model, X), F
            else:
                L = None
            if L is None:       # sim ③
                score, prob, conf = B["step3_score"], 1 / (1 + np.exp(-(B["step3_score"] - 50) / 20)), "낮음"
                why_m, detail = "sim ③: sim 궤적 신호 없음 → 학습 성공 비율로 전부 실패 쪽", "고정 점수"
            else:
                score = float(np.clip(50 + k * L, 0, 100))
                prob = 1 / (1 + np.exp(-L))
                conf = level(prob)
                order = np.argsort(-np.abs(contrib))[:3]
                detail = ", ".join(f"{KOR.get(names[i], names[i])} {contrib[i] * k:+.1f}" for i in order)
            if dom == "sim" and (use_sim_logistic or B["step"] in (1, 2)) and conf == "높음":
                conf = "보통"
            if dconf != "확정":
                conf, why_m = "낮음", why_m + f" / 도메인 {dconf}"
            cname, cev, cfar, cnote = assign_cluster(B["clusters"][dom], x19)
            success = L >= 0 if use_sim_logistic else score > 50
            show_prob = use_sim_logistic or B["prob_display"] == "number"
            r.update(pred="성공" if success else "실패",
                     prob_success=round(prob, 3) if show_prob else np.nan,
                     score=round(score, 1), confidence=conf, reason=why_m, score_detail=detail,
                     cluster_name=cname, cluster_evidence=cev, cluster_far=cfar, cluster_note=cnote, warning=warn)
        except EpisodeError as e:
            r["error"] = str(e)
        except Exception as e:      # 데모가 멈추지 않도록
            r["error"] = f"예상 못 한 오류: {type(e).__name__}: {e}"
        rows.append(r)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    show = out[["file", "domain", "domain_confidence", "pred", "score", "confidence", "cluster_name", "cluster_far", "error"]]
    print(show.to_string(index=False))
    print(f"\n{len(out)}개 파일 → {a.out}  (오류 {int((out.error != '').sum())}개)")


if __name__ == "__main__":
    main()
