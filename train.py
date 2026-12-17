"""
v4 학습·평가 (12/10) — 09 2.4 결정 규칙 + 11 군집 기준 + 규제 로지스틱

  [결과를 보기 전에 정한 것 — 09·11 문서 값]
  · 분류 모델: StandardScaler → LogisticRegression(L2, class_weight 없음). C 는 안쪽 5-fold log-loss 로 고름.
    GNB 는 같은 평가에 '비교 행'으로만 넣는다.
  · Real 특징: 구간 특징 19개. 09 2.4 타이밍 규칙 — 시간 분할 2종(ep1–32→33–48, ep17–48→1–16)에서
    타이밍 4개를 뺀 버전보다 둘 다 나을 때만 유지.
  · 확률 표시(09 2.4): real Brier 가 0.25 보다 나쁘면 확률 숫자 대신 높음/보통/낮음만.
  · Sim 대체 순서(09 2.4, 3절 #17):
      ①  후보 특징 목록(STEP1_CANDIDATES) 중 1개 고르기까지 fold 안에서 한 nested AUC ≥ 0.6
          그리고 고른 특징의 큐브 색 분할 두 방향(빨강→초록, 초록→빨강) AUC 모두 ≥ 0.55
      ②  real 모델을 sim 에 그대로(거울 반전만, sim 으로 아무것도 고르거나 학습하지 않음)
          sim 43개 전체 AUC ≥ 0.6, 빨강·초록 안 AUC 각각 ≥ 0.55
          L_sim = L_real − ln(real 학습 성공/실패) + ln(sim 학습 성공/실패), 점수 k 는 real 과 같음
      ③  전부 실패 쪽, 점수 = 50 + 20·ln(16/27) = 39.5, 신뢰도 낮음
  · 점수 = clip(50 + k·L, 0, 100). k 는 real OOF 로그오즈 95% 분위가 ±40점이 되게(퍼짐만 조절, 경계 50 유지).
  · 군집(11 문서): 환경별, 19특징(타이밍 규칙 적용 안 함) → 결측 중앙값 → z(±3 자름) → PCA 80%(2–6차원)
    → K-Means(n_init 200, seed 0, 번호는 크기순). k = 2..5 중 다섯 조건(크기 ≥ 5, 80% 부분표본 100회 ARI ≥ 0.6,
    K-Means–Ward ARI ≥ 0.5, group ARI < 0.5, 이름 구별)을 모두 통과한 가장 큰 k.
    통과한 k 가 없으면 크기 조건을 지키는 k 중 부분표본 ARI 가 가장 높은 k + '구조 약함'.

실행: python train.py [--labels final|original]   → models_v4.joblib, report_v4.md, results/cluster_*.csv
"""
import argparse
import glob
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, kruskal, spearmanr
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, balanced_accuracy_score, brier_score_loss,
                             log_loss, roc_auc_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, LeaveOneOut, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import F19, KOR, Clipper, ClusterSpace, process_file

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REAL_DIR = os.path.join(ROOT, "data", "raw")
SIM_DIR = os.path.join(ROOT, "data", "sim_raw", "26_2_machinelearning_2nd_data", "data")
OUT = os.path.join(HERE, "results")

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]
SEEDS = range(5)                     # 09 #10: 반복 층화 5-fold, 시드 5
SIM_FIXES = {21: 0}                  # 최종 라벨: sim ep21 success → fail (09 #4·#28, A 블라인드 확인 후 확정)
RED = range(3, 25)                   # 빨간 큐브 = 녹화 전반 (ep 3–24), 초록 = ep 25–55
TIMING = ["dur_approach", "dur_carry", "grip_close_frames", "grip_open_frames"]
# 09 2.4 ①: 후보 목록은 결과를 보기 전에 고정. 10 문서 8.2절 원문이 없어 기준→신호 표(12 문서 1.2절)의
# 놓는 순간 높이(팔꿈치·어깨 pitch)·팔 속도·손 펴기 + 운반 중 손목 자세로 정했다(12/10).
STEP1_CANDIDATES = ["speed_mean_carry", "speed_max_carry", "speed_at_release", "el_p_at_release",
                    "sh_p_at_release", "wr_p_med_carry", "wr_r_med_carry"]      # 기준 담당 7개 (12/10)
STEP1_NESTED_MIN, STEP1_SPLIT_MIN = 0.60, 0.55      # 09 2.4 (a)·(b)
STEP2_ALL_MIN, STEP2_COLOR_MIN = 0.60, 0.55         # 09 2.4 ②
# 09 2.4 (c): ①·② 는 표본 밖 정확도가 sim 다수 기준선(최종 라벨 27/43 = 0.628, 원래 라벨 26/43 = 0.605)을 넘어야 씀
BRIER_MAX = 0.25                                     # 09 2.4 확률 표시
STEP3_K = 20                                         # 09 2.4 ③: 50 + 20·ln(성공/실패)
GAP_SIM = 0.3                        # 도메인 단서: 손가락 명령−state 차 경계 (학습: real ≤ 0.003, sim ≥ 0.70)
CL_K = range(2, 6)
CL_MIN_SIZE, CL_BOOT, CL_WARD, CL_GROUP = 5, 0.6, 0.5, 0.5   # 11 4절
CL_BOOT_N, CL_BOOT_FRAC = 100, 0.8

# 11 7.1 이름 사전: 특징 → (높을 때, 낮을 때, 영상 확인)
NAMES = {
    "dur_approach": ("오래 걸려 다가감", "빠르게 다가감", "가능"),
    "speed_mean_approach": ("빠르게 다가감", "천천히 다가감", "가능"),
    "speed_max_approach": ("다가갈 때 순간 속도가 큼", "다가갈 때 순간 속도가 작음", "일부"),
    "jerk_mean_approach": ("다가갈 때 움직임 변화가 큼(저크)", "다가갈 때 부드럽게 움직임", "불가"),
    "path_approach": ("다가갈 때 팔을 많이 움직임", "다가갈 때 팔을 적게 움직임", "가능"),
    "track_err_approach": ("다가갈 때 팔이 명령을 늦게 따라감", "다가갈 때 팔이 명령을 바로 따라감", "불가"),
    "dur_carry": ("오래 옮김", "빠르게 옮김", "가능"),
    "speed_mean_carry": ("빠르게 옮김", "천천히 옮김", "가능"),
    "speed_max_carry": ("옮길 때 순간 속도가 큼", "옮길 때 순간 속도가 작음", "일부"),
    "jerk_mean_carry": ("옮길 때 움직임 변화가 큼(저크)", "옮길 때 부드럽게 움직임", "불가"),
    "path_carry": ("옮길 때 팔을 많이 움직임", "옮길 때 팔을 적게 움직임", "가능"),
    "track_err_carry": ("옮길 때 팔이 명령을 늦게 따라감", "옮길 때 팔이 명령을 바로 따라감", "불가"),
    "grip_close_frames": ("천천히 쥠(손 명령 기준)", "빠르게 쥠(손 명령 기준)", "어려움"),
    "grip_open_frames": ("천천히 놓음(손 명령 기준)", "빠르게 놓음(손 명령 기준)", "어려움"),
    "thumb_max": ("엄지 명령 각도가 큼", "엄지 명령 각도가 작음", "불가"),
    "speed_at_release": ("놓을 때 팔이 움직임", "팔을 멈추고 놓음", "일부"),
    "wr_y_range_carry": ("옮길 때 손목 yaw를 크게 움직임", "옮길 때 손목 yaw를 거의 안 움직임", "일부"),
    "wr_p_range_carry": ("옮길 때 손목 pitch를 크게 움직임", "옮길 때 손목 pitch를 거의 안 움직임", "일부"),
    "wr_r_range_carry": ("옮길 때 손목 roll을 크게 움직임", "옮길 때 손목 roll을 거의 안 움직임", "일부"),
}


# ── 데이터 ────────────────────────────────────────────────────────────────────
def load_table():
    rows = []
    for dom, root in (("real", REAL_DIR), ("sim", SIM_DIR)):
        for lab in ("success", "fail"):
            for p in sorted(glob.glob(os.path.join(root, lab, "*.csv"))):
                ep = int(os.path.basename(p).split("_")[1].split(".")[0])
                r = process_file(p)
                if r["feats"] is None:
                    raise SystemExit(f"쥠을 못 찾음: {p}")
                y0 = int(lab == "success")
                y1 = SIM_FIXES.get(ep, y0) if dom == "sim" else y0
                rows.append(dict(domain=dom, ep=ep, label_final=y1, label_orig=y0,
                                 arm=r["arm"], dt=r["dt"], gap=r["gap"], **r["feats"]))
    d = pd.DataFrame(rows).sort_values(["domain", "ep"]).reset_index(drop=True)
    # group (11 4절): real = 녹화 3등분, sim = 큐브 색
    d["group"] = np.where(d.domain == "sim", np.where(d.ep.isin(RED), "빨강", "초록"),
                          pd.cut(d.ep, [0, 16, 32, 10 ** 6], labels=["초반", "중반", "후반"]).astype(str))
    return d


# ── 모델·평가 ─────────────────────────────────────────────────────────────────
def logit_model():
    pipe = Pipeline([("clip", Clipper()), ("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=5000))])
    return GridSearchCV(pipe, {"lr__C": C_GRID}, scoring="neg_log_loss",
                        cv=StratifiedKFold(5, shuffle=True, random_state=0))


def gnb_model():
    return Pipeline([("clip", Clipper()), ("sc", StandardScaler()), ("nb", GaussianNB())])


def to_L(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def metrics(y, p):
    return dict(auc=roc_auc_score(y, p), acc=accuracy_score(y, p >= 0.5),
                bacc=balanced_accuracy_score(y, p >= 0.5), brier=brier_score_loss(y, p),
                logloss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))


def oof_proba(make, X, y, splitter):
    p = np.zeros(len(y))
    for tr, te in splitter.split(X, y):
        p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def repeated_cv(make, X, y):
    ms, Ls = [], []
    for s in SEEDS:
        p = oof_proba(make, X, y, StratifiedKFold(5, shuffle=True, random_state=s))
        ms.append(metrics(y, p)); Ls.append(to_L(p))
    df = pd.DataFrame(ms)
    return df.mean(), df.std(), np.mean(Ls, axis=0)


def split_eval(make, X, y, train_mask, test_mask):
    m = make().fit(X[train_mask], y[train_mask])
    p = m.predict_proba(X[test_mask])[:, 1]
    yt = y[test_mask]
    return dict(auc=roc_auc_score(yt, p) if len(np.unique(yt)) == 2 else np.nan,
                acc=accuracy_score(yt, p >= 0.5), base=max(yt.mean(), 1 - yt.mean()))


def perm_p(make, X, y, n=100, seed=0):
    rng = np.random.default_rng(seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    a = roc_auc_score(y, oof_proba(make, X, y, cv))
    null = [roc_auc_score(yy, oof_proba(make, X, yy, cv)) for yy in (rng.permutation(y) for _ in range(n))]
    return a, (1 + sum(v >= a for v in null)) / (n + 1)


def auc_or_nan(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


# ── Sim ① : 1개 고르기를 fold 안에서 ─────────────────────────────────────────
def one_feat():
    return Pipeline([("clip", Clipper()), ("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=2000))])


def pick_feature(S, y, cands):
    """안쪽 5-fold AUC 가 가장 높은 후보 1개"""
    best, best_auc = None, -1
    for c in cands:
        x = S[[c]].to_numpy(float)
        try:
            a = roc_auc_score(y, oof_proba(one_feat, x, y, StratifiedKFold(5, shuffle=True, random_state=1)))
        except ValueError:
            continue
        if a > best_auc:
            best, best_auc = c, a
    return best, best_auc


def nested_select_auc(S, y, cands, seed):
    p = np.zeros(len(y)); chosen = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(S, y):
        c, _ = pick_feature(S.iloc[tr], y[tr], cands)
        chosen.append(c)
        m = one_feat().fit(S.iloc[tr][[c]].to_numpy(float), y[tr])
        p[te] = m.predict_proba(S.iloc[te][[c]].to_numpy(float))[:, 1]
    return roc_auc_score(y, p), chosen, accuracy_score(y, p >= 0.5)


# ── 군집 (11 문서) ───────────────────────────────────────────────────────────
def kmeans_sorted(P, k, n_init=200):
    km = KMeans(k, init="k-means++", n_init=n_init, random_state=0).fit(P)
    order = np.argsort(-np.bincount(km.labels_, minlength=k))          # 0 = 가장 큰 군집
    remap = np.empty(k, int); remap[order] = np.arange(k)
    km.cluster_centers_ = km.cluster_centers_[order]
    km.labels_ = remap[km.labels_]
    return km


def name_of(center_z, feats):
    words, used = [], []
    for i in np.argsort(-np.abs(center_z)):
        if abs(center_z[i]) < 0.5 or len(words) == 2:
            break
        hi, lo, _ = NAMES[feats[i]]
        w = hi if center_z[i] > 0 else lo
        if w not in words:
            words.append(w); used.append(i)
    return (" · ".join(words) if words else "표준형"), used


def name_status(used, feats):
    vis = [NAMES[feats[i]][2] for i in used]
    if not vis:
        return "가설(영상 확인 전)"
    if all(v == "불가" for v in vis):
        return "영상으로 확인 불가"
    return "가설(영상 확인 전)" + (" · 일부 문구 영상으로 확인 불가" if "불가" in vis else "")


def cluster_env(part, feats, ylab, score):
    X = part[feats].to_numpy(float)
    space = ClusterSpace().fit(X)
    P, Z = space.transform(X), space.z(X)
    group = part.group.to_numpy()
    rng = np.random.default_rng(0)
    rows, fits = [], {}
    for k in CL_K:
        km = kmeans_sorted(P, k)
        lab = km.labels_
        sizes = np.bincount(lab, minlength=k)
        boot = []
        for _ in range(CL_BOOT_N):
            i = rng.choice(len(P), int(round(CL_BOOT_FRAC * len(P))), replace=False)
            kb = KMeans(k, n_init=20, random_state=0).fit(P[i])
            boot.append(adjusted_rand_score(lab[i], kb.labels_))
        ward = adjusted_rand_score(lab, AgglomerativeClustering(k, linkage="ward").fit_predict(P))
        g_ari = adjusted_rand_score(group, lab)
        centers_z = np.array([Z[lab == c].mean(0) for c in range(k)])
        names = [name_of(cz, feats)[0] for cz in centers_z]
        ok = dict(c크기=sizes.min() >= CL_MIN_SIZE, c안정성=np.mean(boot) >= CL_BOOT, c방법일치=ward >= CL_WARD,
                  c시기물체무관=g_ari < CL_GROUP, c이름구별=len(set(names)) == k)
        kw = kruskal(*[part.ep.to_numpy()[lab == c] for c in range(k)]).pvalue
        rows.append(dict(k=k, 크기="/".join(map(str, sizes)), 부분표본ARI=f"{np.mean(boot):.2f} ± {np.std(boot):.2f}",
                         KMeans_Ward_ARI=round(ward, 2), group_ARI=round(g_ari, 2),
                         실루엣=round(silhouette_score(P, lab), 2), 에피소드_KW_p=round(kw, 4),
                         라벨ARI=round(adjusted_rand_score(ylab, lab), 2), 이름=" / ".join(names),
                         **{c: "✅" if v else "—" for c, v in ok.items()}, 통과="✅" if all(ok.values()) else "—"))
        fits[k] = (km, centers_z, names, np.mean(boot), sizes.min(), all(ok.values()))
    table = pd.DataFrame(rows)
    passed = [k for k in CL_K if fits[k][5]]
    if passed:
        k, weak = max(passed), False
    else:
        cand = [k for k in CL_K if fits[k][4] >= CL_MIN_SIZE] or list(CL_K)
        k, weak = max(cand, key=lambda kk: fits[kk][3]), True
    km, centers_z, names, _, _, _ = fits[k]
    lab = km.labels_
    dist = np.linalg.norm(P - km.cluster_centers_[lab], axis=1)
    far_q95 = float(np.quantile(dist, 0.95))
    # 군집표 (11 9절)
    crow, evid, notes = [], [], []
    is_sim = part.domain.iloc[0] == "sim"
    for c in range(k):
        m = lab == c
        nm, used = name_of(centers_z[c], feats)
        ev = ", ".join(f"{KOR[feats[i]]} {centers_z[c][i]:+.1f}" for i in used) or "두드러진 특징 없음"
        gvals, gcnt = np.unique(group[m], return_counts=True)
        gmax = gcnt.max() / m.sum()
        note = (f"{gvals[gcnt.argmax()]} {'큐브' if is_sim else '녹화분'}과 겹침") if gmax >= 0.8 else ""
        idx = np.where(m)[0]
        rep = part.ep.to_numpy()[idx[np.argsort(dist[idx])[:3]]]
        r = dict(군집=c, 이름=nm, 상태=name_status(used, feats), n=int(m.sum()), 근거=ev,
                 대표_에피소드=", ".join(map(str, rep)), 성공률_최종=f"{part.label_final[m].mean():.0%}",
                 녹화시기_물체=f"{gvals[gcnt.argmax()]} {gmax:.0%}", 주석=note, 평균점수=round(float(np.mean(score[m])), 1))
        if is_sim:
            r["성공률_원래"] = f"{part.label_orig[m].mean():.0%}"
        crow.append(r); evid.append(ev); notes.append(note)
    ctable = pd.DataFrame(crow)
    # 가장 두드러진 군집 1개만 나머지와 Fisher (11 5절)
    rates = np.array([ylab[lab == c].mean() for c in range(k)])
    rest = np.array([ylab[lab != c].mean() for c in range(k)])
    c0 = int(np.argmax(np.abs(rates - rest)))
    m0 = lab == c0
    fp = fisher_exact([[ylab[m0].sum(), (1 - ylab[m0]).sum()], [ylab[~m0].sum(), (1 - ylab[~m0]).sum()]])[1]
    sp = spearmanr(ctable.평균점수, rates).correlation if np.ptp(score) > 0 else np.nan
    extra = dict(fisher=(c0, fp), spearman=sp, label_ari=adjusted_rand_score(ylab, lab))
    model = dict(space=space, kmeans=km, names=names, evidence=evid, notes=notes, far_q95=far_q95, weak=weak, k=k,
                 features=feats)
    return model, table, ctable, extra


# ── 본체 ──────────────────────────────────────────────────────────────────────
def fmt(m, s=None, key="auc"):
    return f"{m[key]:.3f}" + (f" ± {s[key]:.3f}" if s is not None else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", choices=["final", "original"], default="final")
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("--keep-thumb", action="store_true",
                    help="엄지 특징 유지 (09 2.4: TA가 엄지 대응을 확인해 줬을 때만). 기본은 제외")
    a = ap.parse_args()
    BASE = F19 if a.keep_thumb else [f for f in F19 if f != "thumb_max"]
    tag = ("_thumb" if a.keep_thumb else "") + ("_orig" if a.labels == "original" else "")
    os.makedirs(OUT, exist_ok=True)
    d = load_table()
    d["label"] = d.label_final if a.labels == "final" else d.label_orig
    real, sim = d[d.domain == "real"].reset_index(drop=True), d[d.domain == "sim"].reset_index(drop=True)
    yr, ys = real.label.to_numpy(), sim.label.to_numpy()
    R = [f"# v4 결과 (라벨: {a.labels}, 엄지 {'유지' if a.keep_thumb else '제외'}) — 09 2.4 · 11 기준 적용", "",
         f"- real {len(real)}개 (성공 {yr.sum()} / 실패 {len(yr) - yr.sum()}), sim {len(sim)}개 (성공 {ys.sum()} / 실패 {len(ys) - ys.sum()})",
         f"- 도메인 단서: real 기록 간격 {real.dt.min():.3f}–{real.dt.max():.3f}초, 손가락 명령−state {real.gap.min():.3f}–{real.gap.max():.3f} / "
         f"sim {sim.dt.min():.3f}–{sim.dt.max():.3f}초, {sim.gap.min():.2f}–{sim.gap.max():.2f}", ""]

    # ── Real: 타이밍 규칙 (09 2.4, #5) ─────────────────────────────────────────
    A_tr, A_te = (real.ep <= 32).to_numpy(), (real.ep >= 33).to_numpy()
    B_tr, B_te = (real.ep >= 17).to_numpy(), (real.ep <= 16).to_numpy()
    F15 = [f for f in BASE if f not in TIMING]
    tim = {}
    n_all, n_cut = len(BASE), len(F15)
    for nm, fs in ((f"{n_all}개(타이밍 포함)", BASE), (f"{n_cut}개(타이밍 뺌)", F15)):
        X = real[fs].to_numpy(float)
        tim[nm] = (split_eval(logit_model, X, yr, A_tr, A_te), split_eval(logit_model, X, yr, B_tr, B_te))
    (a19, b19), (a15, b15) = tim[f"{n_all}개(타이밍 포함)"], tim[f"{n_cut}개(타이밍 뺌)"]
    keep_timing = a19["auc"] > a15["auc"] and b19["auc"] > b15["auc"]
    FEATS = BASE if keep_timing else F15
    R += ["## Real", "", "### 타이밍 규칙 (09 2.4 · #5)", "",
          "| 특징 | 분할 A (ep1–32 → 33–48) AUC / 정확도 | 분할 B (ep17–48 → 1–16) AUC / 정확도 |", "|---|---|---|"]
    for nm, (sa, sb) in tim.items():
        R.append(f"| {nm} | {sa['auc']:.3f} / {sa['acc']:.3f} | {sb['auc']:.3f} / {sb['acc']:.3f} |")
    R += ["", f"→ **타이밍 {'유지' if keep_timing else '제외'}** (두 분할 모두 {'나음' if keep_timing else '낫지는 않음'}) — 모델 특징 {len(FEATS)}개", ""]

    # ── Real: 성능 (09 #10 형식) ───────────────────────────────────────────────
    Xr = real[FEATS].to_numpy(float)
    mean_lr, sd_lr, oof_L = repeated_cv(logit_model, Xr, yr)
    mean_nb, sd_nb, _ = repeated_cv(gnb_model, Xr, yr)
    loo_lr = metrics(yr, oof_proba(logit_model, Xr, yr, LeaveOneOut()))
    sA, sB = split_eval(logit_model, Xr, yr, A_tr, A_te), split_eval(logit_model, Xr, yr, B_tr, B_te)
    auc0, pp = perm_p(logit_model, Xr, yr, n=a.perm)
    base_r = max(yr.mean(), 1 - yr.mean())
    R += ["### 성능 (대표 = 시간 분할)", "",
          "| 평가 | AUC | 정확도 | 균형 정확도 | Brier | log-loss |", "|---|---|---|---|---|---|",
          f"| 시간 분할 A (ep1–32 → 33–48) | {sA['auc']:.3f} | {sA['acc']:.3f} (다수 {sA['base']:.3f}) | | | |",
          f"| 시간 분할 B (ep17–48 → 1–16) | {sB['auc']:.3f} | {sB['acc']:.3f} (다수 {sB['base']:.3f}) | | | |",
          f"| 반복 층화 5-fold ×5, **로지스틱** | {fmt(mean_lr, sd_lr)} | {fmt(mean_lr, None, 'acc')} | {fmt(mean_lr, None, 'bacc')} | {fmt(mean_lr, None, 'brier')} | {fmt(mean_lr, None, 'logloss')} |",
          f"| 반복 층화 5-fold ×5, GNB (비교) | {fmt(mean_nb, sd_nb)} | {fmt(mean_nb, None, 'acc')} | {fmt(mean_nb, None, 'bacc')} | {fmt(mean_nb, None, 'brier')} | {fmt(mean_nb, None, 'logloss')} |",
          f"| LOOCV, 로지스틱 | {loo_lr['auc']:.3f} | {loo_lr['acc']:.3f} | {loo_lr['bacc']:.3f} | {loo_lr['brier']:.3f} | {loo_lr['logloss']:.3f} |",
          f"| 다수 기준선 | 0.500 | {base_r:.3f} | 0.500 | | |", "",
          f"- C 고르기는 모든 평가에서 fold 안(nested). 라벨 섞기 검정 {a.perm}회: AUC {auc0:.3f}, p = {pp:.3f}"]
    prob_display = "number" if mean_lr["brier"] <= BRIER_MAX else "level"
    R += [f"- 확률 표시 규칙(09 2.4): Brier {mean_lr['brier']:.3f} {'≤' if prob_display == 'number' else '>'} {BRIER_MAX} → "
          f"{'확률 숫자 표시' if prob_display == 'number' else '높음/보통/낮음만 표시'}"]
    real_model = logit_model().fit(Xr, yr)
    k_score = 40.0 / np.quantile(np.abs(oof_L), 0.95)
    coef = real_model.best_estimator_.named_steps["lr"].coef_[0]
    R += [f"- 최종 C = {real_model.best_params_['lr__C']}, 점수 배율 k = {k_score:.2f}",
          "- 가중치(표준화 기준, +면 성공 쪽) 상위 6개: " +
          ", ".join(f"{KOR[FEATS[i]]} {coef[i]:+.2f}" for i in np.argsort(-np.abs(coef))[:6]), ""]

    # ── Sim 대체 순서 (09 2.4, #9) ──────────────────────────────────────────────
    red = (sim.group == "빨강").to_numpy()
    R += ["## Sim 대체 순서 (09 2.4 · #9)", "",
          f"### ① sim 모델: 후보 {len(STEP1_CANDIDATES)}개 중 1개 고르기 — (a) nested AUC ≥ {STEP1_NESTED_MIN}, (b) 색 분할 두 방향 ≥ {STEP1_SPLIT_MIN}", "",
          "| 후보 | 전체 CV AUC(참고) | 빨강→초록 | 초록→빨강 |", "|---|---|---|---|"]
    for c in STEP1_CANDIDATES:
        x = sim[[c]].to_numpy(float)
        cv_auc = roc_auc_score(ys, oof_proba(one_feat, x, ys, StratifiedKFold(5, shuffle=True, random_state=1)))
        s1, s2 = split_eval(one_feat, x, ys, red, ~red), split_eval(one_feat, x, ys, ~red, red)
        R.append(f"| {c} | {cv_auc:.3f} | {s1['auc']:.3f} | {s2['auc']:.3f} |")
    nest = [nested_select_auc(sim, ys, STEP1_CANDIDATES, s) for s in SEEDS]
    nest_auc = np.array([n[0] for n in nest])
    chosen = pd.Series([c for n in nest for c in n[1]]).value_counts()
    rng = np.random.default_rng(0)
    null = [nested_select_auc(sim, rng.permutation(ys), STEP1_CANDIDATES, 0)[0] for _ in range(a.perm)]
    nest_p = (1 + sum(v >= nest_auc[0] for v in null)) / (a.perm + 1)
    sel, _ = pick_feature(sim, ys, STEP1_CANDIDATES)
    xs = sim[[sel]].to_numpy(float)
    b1, b2 = split_eval(one_feat, xs, ys, red, ~red)["auc"], split_eval(one_feat, xs, ys, ~red, red)["auc"]
    nest_acc = np.mean([n[2] for n in nest])
    ok_a, ok_b = nest_auc.mean() >= STEP1_NESTED_MIN, min(b1, b2) >= STEP1_SPLIT_MIN
    MAJORITY_SIM = max(ys.mean(), 1 - ys.mean())
    ok_c1 = nest_acc > MAJORITY_SIM
    R += ["", f"- (a) nested AUC {nest_auc.mean():.3f} ± {nest_auc.std():.3f} (고르기 포함 순열 p = {nest_p:.3f}) → {'통과' if ok_a else '미달'}",
          "  - fold 안에서 고른 특징: " + ", ".join(f"{k} {v}회" for k, v in chosen.items()),
          f"- (b) 전체 데이터로 고른 특징 `{sel}`의 색 분할: 빨강→초록 {b1:.3f}, 초록→빨강 {b2:.3f} → {'통과' if ok_b else '미달'}", ""]
    R += [f"- (c) 표본 밖(nested) 정확도 {nest_acc:.3f} vs 다수 기준선 {MAJORITY_SIM:.3f} → {'통과' if ok_c1 else '미달'}", ""]
    step1_ok = ok_a and ok_b and ok_c1

    # ② real 모델을 sim 에 그대로 (sim 으로 아무것도 학습하지 않음)
    Xs = sim[FEATS].to_numpy(float)
    prior_real = np.log(yr.mean() / (1 - yr.mean()))        # class_weight 없음 → 절편에 real 사전 로그오즈
    prior_sim = np.log(ys.mean() / (1 - ys.mean()))
    shift = prior_sim - prior_real
    Ls = to_L(real_model.predict_proba(Xs)[:, 1]) + shift
    s_all, s_red, s_grn = auc_or_nan(ys, Ls), auc_or_nan(ys[red], Ls[red]), auc_or_nan(ys[~red], Ls[~red])
    yo = sim.label_orig.to_numpy()
    pred2 = Ls > 0
    acc2 = accuracy_score(ys, pred2)
    ok_c2 = acc2 > MAJORITY_SIM
    clipped = real_model.best_estimator_.named_steps["clip"].outside(Xs)
    step2_ok = s_all >= STEP2_ALL_MIN and min(s_red, s_grn) >= STEP2_COLOR_MIN and ok_c2
    R += [f"### ② real 모델을 sim 에 그대로 — 전체 ≥ {STEP2_ALL_MIN}, 빨강·초록 각각 ≥ {STEP2_COLOR_MIN}", "",
          f"- 순위 조건: AUC 전체 {s_all:.3f}, 빨강 {s_red:.3f}, 초록 {s_grn:.3f} → "
          f"{'통과' if s_all >= STEP2_ALL_MIN and min(s_red, s_grn) >= STEP2_COLOR_MIN else '미달'}",
          f"- (c) 판정 정확도 {acc2:.3f} vs 다수 기준선 {MAJORITY_SIM:.3f} → {'통과' if ok_c2 else '미달'}",
          f"- 범위 자르기(#36): sim 43개 중 {int(clipped.any(1).sum())}개가 real 학습 범위 밖 특징을 가짐 → 잘림. 특징별: " +
          ", ".join(f"{KOR[FEATS[i]]} {int(clipped[:, i].sum())}개" for i in np.argsort(-clipped.sum(0)) if clipped[:, i].sum() > 0),
          f"- (원래 라벨 17/26로 보면) 전체 {auc_or_nan(yo, Ls):.3f}, 빨강 {auc_or_nan(yo[red], Ls[red]):.3f}, 초록 {auc_or_nan(yo[~red], Ls[~red]):.3f}",
          f"- 사전확률 보정: L_sim = L_real − ln({yr.sum()}/{len(yr) - yr.sum()}) + ln({ys.sum()}/{len(ys) - ys.sum()}) = L_real {shift:+.3f}",
          f"- 보정 뒤 판정: 정확도 {accuracy_score(ys, pred2):.3f} (다수 기준선 {max(ys.mean(), 1 - ys.mean()):.3f}), "
          f"균형 정확도 {balanced_accuracy_score(ys, pred2):.3f}, 성공 판정 {pred2.sum()}개", ""]
    step3_score = float(50 + STEP3_K * prior_sim)
    if step1_ok:
        step, why = 1, f"① 통과 (`{sel}`)"
    elif step2_ok:
        step, why = 2, "① 미달 → ② 조건 (순위 + (c)) 통과"
    else:
        step, why = 3, "①·② 모두 미달 → ③ 사전확률" + ("  (②는 순위 조건만 넘고 (c) 미달)" if s_all >= STEP2_ALL_MIN and min(s_red, s_grn) >= STEP2_COLOR_MIN else "")
    R += [f"**결정: {step} — {why}**", f"- ③ 이었다면: 전부 실패, 점수 {step3_score:.1f}", ""]
    sim_model, k_sim = None, None
    if step == 1:
        sim_model = one_feat().fit(xs, ys)
        oof_s = to_L(oof_proba(one_feat, xs, ys, StratifiedKFold(5, shuffle=True, random_state=0)))
        k_sim = 40.0 / np.quantile(np.abs(oof_s), 0.95)
        sim_score = np.clip(50 + k_sim * to_L(sim_model.predict_proba(xs)[:, 1]), 0, 100)
    elif step == 2:
        sim_score = np.clip(50 + k_score * Ls, 0, 100)
    else:
        sim_score = np.full(len(ys), step3_score)

    # ── 군집 (11) ─────────────────────────────────────────────────────────────
    real_score = np.clip(50 + k_score * oof_L, 0, 100)
    clusters = {}
    for dom, part, sc in (("real", real, real_score), ("sim", sim, sim_score)):
        model, ktab, ctab, ex = cluster_env(part, BASE, part.label_final.to_numpy(), sc)
        clusters[dom] = model
        ktab.to_csv(os.path.join(OUT, f"cluster_{dom}_k_table{tag}.csv"), index=False, encoding="utf-8-sig")
        ctab.to_csv(os.path.join(OUT, f"cluster_{dom}_clusters{tag}.csv"), index=False, encoding="utf-8-sig")
        R += [f"## 군집: {dom} (11 문서)", "", "### k 점검표", "", ktab.to_markdown(index=False), ""]
        if model["weak"]:
            R += [f"→ 다섯 조건을 모두 통과한 k 없음 → 크기 조건을 지키는 k 중 부분표본 ARI 최고인 **k = {model['k']}, 구조 약함**", ""]
        else:
            R += [f"→ 통과한 k 중 가장 큰 **k = {model['k']}**", ""]
        sp_txt = f"{ex['spearman']:.2f}" if np.isfinite(ex["spearman"]) else "점수가 상수라 계산 안 함"
        R += ["### 군집표 (성공률은 설명용)", "", ctab.to_markdown(index=False), "",
              f"- 라벨 ARI {ex['label_ari']:.2f}{' (0.3 이상: 성공/실패와 크게 겹침)' if ex['label_ari'] >= 0.3 else ''}; "
              f"가장 두드러진 군집 {ex['fisher'][0]} vs 나머지 Fisher p = {ex['fisher'][1]:.3f}; "
              f"평균 점수 순서–성공률 순서 Spearman {sp_txt}",
              f"- 학습 거리 95% 분위수 {model['far_q95']:.2f} (넘으면 cluster_far = True)", ""]

    bundle = dict(features=FEATS, real_model=real_model, k_score=k_score, prob_display=prob_display,
                  step=step, sim_shift=shift, step3_score=step3_score, sim_model=sim_model,
                  sim_feature=sel if step == 1 else None, k_sim=k_sim, gap_sim=GAP_SIM, clusters=clusters,
                  labels=a.labels, trained_on=dict(real=real.ep.tolist(), sim=sim.ep.tolist()))
    joblib.dump(bundle, os.path.join(HERE, f"models_v4{tag}.joblib"))
    d.to_csv(os.path.join(HERE, "features_v4.csv"), index=False, encoding="utf-8-sig")
    txt = "\n".join(R)
    with open(os.path.join(HERE, f"report_v4{tag}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
