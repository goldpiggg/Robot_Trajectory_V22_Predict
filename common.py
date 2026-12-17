"""
v4 공통 처리 (초안, 12/10) — 카톡(13 한눈에 보기) 구조 + 규제 로지스틱

입력 통일 순서
  1. 읽기: UTF-8 BOM·CRLF·열 순서·모르는 열에 상관없이 '이름'으로 읽는다. 메타 열(frame_index 등)은 쓰지 않는다.
  2. 열 이름 통일: 1차(real) 형식이 오면 2차(sim) 형식 이름으로 바꾼다.
       state.l_hand_index → observation.state.left_index,  thumb_y → thumb_aux,  thumb_p → thumb (12/8 TA 공지)
  3. 작업 팔 감지: 손가락 '명령'이 더 크게 닫히는 쪽. 오른팔이면 왼팔 방향으로 거울 반전
       (좌우 열 맞바꿈 + roll·yaw 관절 sh_r, sh_y, wr_y, wr_r 부호 반전).  작업 팔은 도메인 판별에 쓰지 않는다(#1).
  4. 도메인 단서 계산(재표본화 전): 기록 간격, 쥔 동안 손가락 '명령 − 실제' 차이
  5. 30 Hz 재표본화(timestamp 기준) → 프레임 수로 재는 특징도 기록 간격과 무관해진다.
  6. 구간 나누기: 손가락 명령 평균 > GRASP_CMD 인 가장 긴 구간 = 쥔 구간(운반). 그 앞 = 다가가기.
  7. 특징 19개 (팀 PPT 정의: 자세·후퇴 특징 제외)
"""
import re
import numpy as np
import pandas as pd

HZ = 30.0
GRASP_CMD = 1.2          # 손가락 명령 평균이 이보다 크면 '쥐라는 명령' (cluster_video_sheets.py 와 같은 값)
MERGE_GAP_S = 1.5        # 쥔 구간 사이 틈이 이보다 짧으면 하나로 합침 (잠깐 풀었다 다시 쥔 경우)
REAL_DT_MAX = 0.06       # 기록 간격 단서: 이보다 짧으면 real 쪽

ARM = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
ROLL_YAW = ["sh_r", "sh_y", "wr_y", "wr_r"]
FINGERS = ["index", "middle", "ring", "pinky"]
HAND = FINGERS + ["thumb", "thumb_aux"]
META = ["timestamp", "frame_index", "episode_index", "index", "task_index"]

# 표준 내부 이름: s_<관절>, a_<관절> (작업 팔 = 왼팔 방향으로 맞춘 뒤)
S_ARM = [f"s_{j}" for j in ARM]; A_ARM = [f"a_{j}" for j in ARM]
S_FING = [f"s_{j}" for j in FINGERS]; A_FING = [f"a_{j}" for j in FINGERS]

F19 = ["dur_approach", "dur_carry",
       "grip_close_frames", "grip_open_frames", "thumb_max",
       "speed_mean_approach", "speed_max_approach", "jerk_mean_approach", "path_approach", "track_err_approach",
       "speed_mean_carry", "speed_max_carry", "jerk_mean_carry", "path_carry", "track_err_carry",
       "speed_at_release", "wr_y_range_carry", "wr_p_range_carry", "wr_r_range_carry"]

KOR = {"dur_approach": "다가가는 시간", "dur_carry": "옮기는 시간",
       "grip_close_frames": "쥐는 데 걸린 프레임", "grip_open_frames": "펴는 데 걸린 프레임", "thumb_max": "엄지 명령 최대 각도",
       "speed_mean_approach": "다가갈 때 평균 속도", "speed_max_approach": "다가갈 때 최고 속도",
       "jerk_mean_approach": "다가갈 때 움직임 변화(저크)", "path_approach": "다가갈 때 이동량", "track_err_approach": "다가갈 때 명령 추종 오차",
       "speed_mean_carry": "옮길 때 평균 속도", "speed_max_carry": "옮길 때 최고 속도",
       "jerk_mean_carry": "옮길 때 움직임 변화(저크)", "path_carry": "옮길 때 이동량", "track_err_carry": "옮길 때 명령 추종 오차",
       "speed_at_release": "놓는 순간 팔 속도", "wr_y_range_carry": "옮길 때 손목 yaw 변화폭",
       "wr_p_range_carry": "옮길 때 손목 pitch 변화폭", "wr_r_range_carry": "옮길 때 손목 roll 변화폭"}


class EpisodeError(Exception):
    """이 파일은 처리할 수 없음 (사유는 결과의 error 열로)"""


# ── 1~2. 읽기·이름 통일 ─────────────────────────────────────────────────────
def _to_2nd(col):
    """1차 형식 열 이름 → 2차 형식. 2차 형식이면 그대로."""
    m = re.fullmatch(r"(state|action)\.([lr])_hand_(\w+)", col)
    if m:
        kind, side, j = m.groups()
        j = {"thumb_y": "thumb_aux", "thumb_p": "thumb"}.get(j, j)
        head = "observation.state" if kind == "state" else "action"
        return f"{head}.{'left' if side == 'l' else 'right'}_{j}"
    m = re.fullmatch(r"state\.([lr]_\w+)", col)
    if m:
        return f"observation.state.{m.group(1)}"
    return col


def read_episode(path):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        raise EpisodeError("빈 파일")
    except Exception as e:  # 깨진 CSV
        raise EpisodeError(f"CSV를 읽을 수 없음: {type(e).__name__}")
    df.columns = [_to_2nd(str(c).strip()) for c in df.columns]
    if len(df) == 0:
        raise EpisodeError("행이 없음(머리글만)")
    return df


def _side_cols(side):
    """side='l' → (state 열 이름들, action 열 이름들) — 관절 순서는 ARM + HAND"""
    full = "left" if side == "l" else "right"
    st = [f"observation.state.{side}_{j}" for j in ARM] + [f"observation.state.{full}_{j}" for j in HAND]
    ac = [f"action.{side}_{j}" for j in ARM] + [f"action.{full}_{j}" for j in HAND]
    return st, ac


# ── 3. 작업 팔 감지 + 왼팔 방향으로 맞추기 ─────────────────────────────────────
def detect_arm(df):
    score = {}
    for side, full in (("l", "left"), ("r", "right")):
        cols = [f"action.{full}_{f}" for f in FINGERS]
        if all(c in df for c in cols):
            v = df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            score[side] = np.nanmax(v.to_numpy()) if v.notna().any() else -np.inf
    if not score:
        raise EpisodeError("손가락 명령 열이 없음")
    return max(score, key=score.get)


def canonical(df):
    """작업 팔 쪽 관절만 꺼내 표준 이름(s_*, a_*)으로. 오른팔이면 거울 반전. → (DataFrame, arm, t)"""
    if "timestamp" not in df:
        raise EpisodeError("timestamp 열이 없음")
    arm = detect_arm(df)
    st, ac = _side_cols(arm)
    missing = [c for c in st + ac if c not in df]
    if missing:
        raise EpisodeError(f"필요한 열이 없음: {', '.join(missing[:3])}{' 외' if len(missing) > 3 else ''}")
    names = ARM + HAND
    out = pd.DataFrame({f"s_{n}": pd.to_numeric(df[c], errors="coerce").to_numpy() for n, c in zip(names, st)})
    for n, c in zip(names, ac):
        out[f"a_{n}"] = pd.to_numeric(df[c], errors="coerce").to_numpy()
    if arm == "r":                       # 오른팔 → 왼팔 방향 (거울 대칭 가정, URDF 미확인)
        for j in ROLL_YAW:
            out[f"s_{j}"] *= -1
            out[f"a_{j}"] *= -1
    t = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy()
    return out, ("left" if arm == "l" else "right"), t


# ── 4. 도메인 단서 ────────────────────────────────────────────────────────────
def domain_clues(x, t):
    """재표본화 전 값으로 계산. dt = 기록 간격 중앙값, gap = 쥔 동안 (명령 − 실제) 손가락 평균 차이"""
    ok = np.isfinite(t)
    d = np.diff(t[ok]); d = d[d > 0]
    dt = float(np.median(d)) if len(d) else np.nan
    cmd = x[A_FING].mean(axis=1).to_numpy()
    act = x[S_FING].mean(axis=1).to_numpy()
    on = cmd > GRASP_CMD
    gap = float(np.nanmean(cmd[on] - act[on])) if on.sum() >= 3 else np.nan
    return dt, gap


# ── 5. 30 Hz 재표본화 ─────────────────────────────────────────────────────────
def resample(x, t, hz=HZ):
    ok = np.isfinite(t)
    t = t[ok]; x = x[ok]
    order = np.argsort(t, kind="stable")
    t = t[order]; x = x.iloc[order]
    keep = np.r_[True, np.diff(t) > 0]
    t = t[keep]; x = x[keep]
    if len(t) < 10 or t[-1] - t[0] < 1.0:
        raise EpisodeError(f"너무 짧음({len(t)}행)")
    nt = np.arange(t[0], t[-1] + 1e-9, 1.0 / hz)
    out = {}
    for c in x.columns:
        v = x[c].to_numpy(float)
        g = np.isfinite(v)
        if g.sum() < 2:
            raise EpisodeError(f"{c} 값이 거의 비어 있음")
        out[c] = np.interp(nt, t[g], v[g])   # NaN 행은 앞뒤 값으로 메움
    return pd.DataFrame(out), nt - nt[0]


# ── 6. 구간 나누기 ────────────────────────────────────────────────────────────
def find_phases(x, hz=HZ):
    """쥔 구간(가장 긴 것, 틈 MERGE_GAP_S 이하는 합침) → (tg, tr, n_grasp). 쥠이 없으면 None."""
    on = x[A_FING].mean(axis=1).to_numpy() > GRASP_CMD
    segs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            segs.append([i, j]); i = j
        else:
            i += 1
    if not segs:
        return None
    merged = [segs[0]]
    for a, b in segs[1:]:
        if (a - merged[-1][1]) / hz <= MERGE_GAP_S:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    tg, tr = max(merged, key=lambda s: s[1] - s[0])
    if tr - tg < 3:
        return None
    return tg, min(tr, n - 1), len(merged)


# ── 7. 특징 19개 ──────────────────────────────────────────────────────────────
def _transition_frames(g, a, b, up):
    """g[a:b] 안에서 10%→90%(up) 또는 90%→10%(down) 걸린 프레임 수 (구간 최댓값 대비 비율이라 sim의 덜 닫힘에 무관)"""
    seg = g[a:b]
    if len(seg) < 2:
        return np.nan
    lo, hi = np.nanmin(g), np.nanmax(seg)
    if hi - lo < 1e-6:
        return np.nan
    r = (seg - lo) / (hi - lo)
    if up:
        i10 = np.argmax(r >= 0.1); i90 = np.argmax(r >= 0.9)
        return float(max(i90 - i10, 0))
    i90 = np.argmax(r <= 0.9); i10 = np.argmax(r <= 0.1) if (r <= 0.1).any() else len(r) - 1
    return float(max(i10 - i90, 0))


def extract_features(x, hz=HZ):
    ph = find_phases(x, hz)
    if ph is None:
        return None
    tg, tr, n_grasp = ph
    T = len(x)
    arm = x[S_ARM].to_numpy(); cmd = x[A_ARM].to_numpy()
    vel = np.gradient(arm, 1.0 / hz, axis=0)
    speed = np.linalg.norm(vel, axis=1)                      # rad/s (관절 공간)
    jerk = np.linalg.norm(np.gradient(np.gradient(vel, 1.0 / hz, axis=0), 1.0 / hz, axis=0), axis=1)
    track = np.abs(arm - cmd).sum(axis=1)
    g = x[S_FING].mean(axis=1).to_numpy()                    # 실제 손가락 닫힘
    f = {"n_grasp": n_grasp, "t_grasp": tg / hz, "t_release": tr / hz}
    f["dur_approach"] = tg / hz
    f["dur_carry"] = (tr - tg) / hz
    w = int(round(0.7 * hz))                                 # 쥐기/펴기 전이를 찾는 창
    f["grip_close_frames"] = _transition_frames(g, max(tg - w, 0), min(tg + w, tr), up=True)
    f["grip_open_frames"] = _transition_frames(g, max(tr - 2, tg), min(tr + 2 * w, T), up=False)
    f["thumb_max"] = float(np.nanmax(x["s_thumb"].to_numpy()))
    for name, (a, b) in {"approach": (0, max(tg, 2)), "carry": (tg, tr)}.items():
        f[f"speed_mean_{name}"] = float(speed[a:b].mean())
        f[f"speed_max_{name}"] = float(speed[a:b].max())
        f[f"jerk_mean_{name}"] = float(jerk[a:b].mean())
        f[f"path_{name}"] = float(np.linalg.norm(np.diff(arm[a:b], axis=0), axis=1).sum())
        f[f"track_err_{name}"] = float(track[a:b].mean())
    f["speed_at_release"] = float(speed[max(tr - 2, 0):min(tr + 3, T)].mean())   # 놓는 순간 앞뒤 2프레임(5프레임) 평균
    for j in ("wr_y", "wr_p", "wr_r"):
        f[f"{j}_range_carry"] = float(np.ptp(x[f"s_{j}"].to_numpy()[tg:tr]))
    # sim 1단계 후보 신호 (기준 문서 8절: 놓는 높이·비스듬히 잡음·놓을 때 팔 움직임·천천히 미끄러짐)
    f["el_p_at_release"] = float(x["s_el_p"].iloc[tr])
    f["sh_p_at_release"] = float(x["s_sh_p"].iloc[tr])
    f["wr_p_mean_carry"] = float(x["s_wr_p"].iloc[tg:tr].mean())
    f["wr_r_mean_carry"] = float(x["s_wr_r"].iloc[tg:tr].mean())
    f["wr_p_med_carry"] = float(x["s_wr_p"].iloc[tg:tr].median())      # 09 ① 후보: 운반 중 손목 pitch 중앙값
    f["wr_r_med_carry"] = float(x["s_wr_r"].iloc[tg:tr].median())      # 09 ① 후보: 운반 중 손목 roll 중앙값
    return f


def sim_pre_release_features(x, t, grasp, release):
    """원본 관절 로그에서 놓기 시점보다 앞선 운반 샘플만 사용한다."""
    valid = np.isfinite(t)
    times = t[valid]
    arm = x.loc[valid, S_ARM].to_numpy()
    order = np.argsort(times, kind="stable")
    times, arm = times[order], arm[order]
    times = times - times[0]
    keep = np.r_[True, np.diff(times) > 0]
    carry = keep & (times >= grasp) & (times < release - 1e-8)
    times, arm = times[carry], arm[carry]
    if len(times) < 2 or not np.isfinite(arm).all():
        return None
    path = np.linalg.norm(np.diff(arm, axis=0), axis=1).sum()
    return {
        "speed_mean_carry": float(path / (times[-1] - times[0])),
        "wr_p_med_carry": float(np.median(arm[:, ARM.index("wr_p")])),
    }


def process_file(path, *, include_sim_features=False):
    """파일 하나 → dict(arm, dt, gap, feats 또는 None). 처리 불가면 EpisodeError."""
    df = read_episode(path)
    x, arm, t = canonical(df)
    dt, gap = domain_clues(x, t)
    xr, _ = resample(x, t)
    feats = extract_features(xr)
    result = {"arm": arm, "dt": dt, "gap": gap, "feats": feats}
    if include_sim_features:
        result["sim_features"] = None if feats is None else sim_pre_release_features(
            x, t, feats["t_grasp"], feats["t_release"]
        )
    return result


# ── 군집 공간 (11 문서 3절; train·predict 공용이라 여기 둔다) ─────────────────
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402


class Clipper(BaseEstimator, TransformerMixin):
    """09 #36 안전장치: 특징을 학습 데이터의 최소~최대로 자른다. 학습 범위 안의 값은 그대로."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_, self.hi_ = np.nanmin(X, 0), np.nanmax(X, 0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)

    def outside(self, X):
        X = np.asarray(X, float)
        return (X < self.lo_) | (X > self.hi_)


class ClusterSpace:
    """결측 중앙값 → z(학습 평균·표준편차, ±3 자름) → PCA 80%(2–6차원). 학습 데이터로만 fit."""

    def fit(self, X):
        self.med = np.nanmedian(X, 0)
        X = np.where(np.isfinite(X), X, self.med)
        sd = X.std(0)
        self.keep = sd > 1e-12
        self.mu, self.sd = X.mean(0), np.where(self.keep, sd, 1.0)
        Z = self.z(X)
        full = PCA().fit(Z[:, self.keep])
        n = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), 0.80) + 1)
        self.pca = PCA(int(np.clip(n, 2, 6)), random_state=0).fit(Z[:, self.keep])
        return self

    def z(self, X):
        X = np.where(np.isfinite(X), X, self.med)
        return np.clip((X - self.mu) / self.sd, -3, 3)

    def transform(self, X):
        return self.pca.transform(self.z(X)[:, self.keep])
