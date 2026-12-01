#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analyze_track.py —— 自适应前端 v0：任意游戏 BGM → 特征 JSON → 形变参数

设计原则（0805 路线图 §4.1）:
  归一化的是"效果"，不是"参数"。
  参数不是常数，是从可测量的音乐特征解出来的函数。
  目标 = 零人耳介入（zero human listening in the loop），不是零预分析。

用法:
  # 分析单曲 -> JSON 到 stdout 或 --out
  python analyze_track.py 30_实验与试听/90_旧评估批次/根目录旧输出_2026-07/chiptune_level1.wav --out analysis/chiptune_level1.json

  # 批量分析一个目录
  python analyze_track.py stimuli/corpus --batch --out analysis/

  # 校准模式: 用一首"已知人耳调好参数"的曲子写参考锚点
  python analyze_track.py 30_实验与试听/90_旧评估批次/根目录旧输出_2026-07/chiptune_level1.wav --make-reference --expect-bpm 90.5

依赖: numpy, scipy, soundfile, librosa（全部已在 requirements.txt）
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 分析参数
# ---------------------------------------------------------------------------
SR_ANALYSIS   = 22050      # 分析用采样率（够用且快；渲染仍走原始 sr）
N_FFT         = 2048
HOP           = 512

# 2026-09-16: reference 1200 Hz mapped to physical power CDF (20 Hz to Nyquist).
# Preserves the reference setting only; equal percentiles do not prove equal perception.
KNEE_PCTL     = 0.9329486488520546  # physical PSD CDF at the reference 1200 Hz
SPECTRAL_SCHEMA = "linear_power_20hz_v1"
HF_EDGE_HZ    = 2500.0     # "高频"起点（与 fusion.py 的 QA 口径一致）
LF_EDGE_HZ    = 120.0      # "低频/心音带"上沿（与 fusion.EQ_LOW_HZ 一致）

PHRASE_CANDS  = (4, 8, 16, 32)
METER_CANDS   = (2, 3, 4)
SEG_MAX_SEC   = 6.0        # 控制粒度上限（demo_calm_morph.SEG_MAX_SEC 同口径）
SEG_MIN_SEC   = 2.0

TARGET_LUFS   = -20.0      # 语料响度归一化目标

# The old 0.02 legacy-weighted threshold has no physical/perceptual calibration.
# Keep only a numerical empty-band guard; subband_effective is a compatibility
# field meaning nonempty power, NOT verified audibility/effectiveness.
SUBBAND_MIN_LF = 1e-6  # numerical near-empty-band guard, NOT an audibility threshold

# ---------------------------------------------------------------------------
# 参考锚点 (REFERENCE ANCHOR)
# ---------------------------------------------------------------------------
# 这些是 30_实验与试听/90_旧评估批次/根目录旧输出_2026-07/chiptune_level1.wav 上【人耳调了三周、确认可用】的参数值，以及该曲的实测特征。
# 新曲子的参数 = 锚点参数 × f(新曲特征 / 锚点特征)。
# 即：我们不假设某组数字普适，我们假设【锚点上达成的效果】是目标，其它曲子解出各自的参数去够到它。
#
# ⚠️ REF_FEAT 里的数值需要用 --make-reference 在 chiptune 上实测覆盖（见文件末 __main__）。
REF_PARAM = {                 # 来自 fusion.py / demo_calm_morph.py 的人耳定稿值
    "perc_fade":     0.85,
    "subband_depth": 0.60,
    "eq_knee_hz":    1200.0,
    "eq_strength":   0.80,
    "eq_low_gain":   1.40,
    "rate_floor":    0.62,
}
REF_FEAT = {                  # 2026-09-16 physical-power recalibration; old parameters retained
    "hpss_ratio":       0.1444,
    "lf_ratio":         0.8239286307446726,
    "hf_ratio":         0.04786800427907215,
    "onsets_per_beat":  4.01,   # = onset_rate 6.047 Hz × 60 / 90.5（用真值 BPM，非误测的 123）
    "knee_hz":          1200.0,
}
# 自洽性检验（A1 的最小版本）：用上面的锚点跑 chiptune 自己，派生参数应≈ REF_PARAM。
#   python analyze_track.py 30_实验与试听/90_旧评估批次/根目录旧输出_2026-07/chiptune_level1.wav --self-check


# ===========================================================================
# 基础工具
# ===========================================================================
def load_mono(path, sr=SR_ANALYSIS):
    import librosa
    x, _sr = librosa.load(path, sr=sr, mono=True)
    return x.astype(np.float64), sr


def avg_power_spectrum(x, sr):
    """平均功率谱（线性频率），用于所有谱形特征。"""
    import librosa
    S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP)) ** 2
    psd = S.mean(axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    return freqs, psd


def octave_weight(freqs, psd):
    """Legacy frequency-weighted PSD on a linear Hz grid, NOT octave integration.

    Retained for the manually calibrated REF_FEAT. Changing this weighting
    requires joint recalibration; the resulting ratios are not physical energy.
    """
    w = psd * np.maximum(freqs, 1e-9)
    w[freqs < 20.0] = 0.0        # 20Hz 以下不计（DC/隆隆声不参与谱形判断）
    return w


def energy_percentile_hz(freqs, psd, pctl):
    """Cumulative physical power on uniform linear bins; exclude below 20 Hz."""
    w = np.where(freqs >= 20, psd, 0.0)
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(freqs[len(freqs) // 2])
    c = c / c[-1]
    i = int(np.searchsorted(c, pctl))
    i = min(max(i, 1), len(freqs) - 1)
    c0, c1 = c[i - 1], c[i]
    t = 0.0 if c1 <= c0 else (pctl - c0) / (c1 - c0)
    return float(freqs[i - 1] + t * (freqs[i] - freqs[i - 1]))


def band_ratio(freqs, psd, lo=None, hi=None):
    """Physical band power / power >=20 Hz, at the analysis sample rate."""
    w = np.where(freqs >= 20, psd, 0.0)
    m = np.ones_like(freqs, dtype=bool)
    if lo is not None:
        m &= freqs >= lo
    if hi is not None:
        m &= freqs < hi
    tot = w.sum()
    return float(w[m].sum() / tot) if tot > 0 else 0.0


def spectral_tilt_db(freqs, psd):
    """与 qa_audio_0729.band_energy 同口径的高/中频倾斜，用于和现有 QA 链交叉校验。"""
    def be(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return float(psd[m].sum()) + 1e-20
    return 10 * np.log10(be(2000, 8000) / be(200, 1000))


# ===========================================================================
# LUFS (ITU-R BS.1770 K-weighting)
# ===========================================================================
def integrated_lufs(x, sr):
    """K 加权积分响度。重采样到 48k 用标准系数，避免引入新依赖。"""
    import librosa
    from scipy.signal import lfilter
    if sr != 48000:
        x = librosa.resample(x, orig_sr=sr, target_sr=48000)
    # stage 1: high shelf
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    # stage 2: RLB high-pass
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, -1.99004745483398, 0.99007225036621]
    y = lfilter(b2, a2, lfilter(b1, a1, x))

    blk = int(0.400 * 48000)
    hopb = blk // 4                      # 75% overlap
    if len(y) < blk:
        return float(-0.691 + 10 * np.log10(np.mean(y ** 2) + 1e-12))
    n = 1 + (len(y) - blk) // hopb
    ms = np.array([np.mean(y[i * hopb:i * hopb + blk] ** 2) for i in range(n)])
    lj = -0.691 + 10 * np.log10(ms + 1e-12)
    keep = lj > -70.0                    # 绝对门限
    if not keep.any():
        return float(lj.max())
    lg = -0.691 + 10 * np.log10(ms[keep].mean() + 1e-12) - 10.0   # 相对门限
    keep2 = keep & (lj > lg)
    if not keep2.any():
        keep2 = keep
    return float(-0.691 + 10 * np.log10(ms[keep2].mean() + 1e-12))


# ===========================================================================
# 节拍 / 结构
# ===========================================================================
def fit_beat_grid(beat_times):
    """Fit locally accumulated beat indices; tolerate isolated missing beats.

    This measures detected-grid regularity, not correctness of musical metre.
    """
    t = np.asarray(beat_times, dtype=float)
    if len(t) < 8 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        return None, None
    dt = np.diff(t)
    period = np.median(dt)
    # Local increments avoid accumulating frame-quantisation bias over the track.
    steps = np.maximum(1, np.rint(dt / period))
    k = np.r_[0, np.cumsum(steps)]
    A = np.column_stack((k, np.ones(len(k))))
    slope, intercept = np.linalg.lstsq(A, t, rcond=None)[0]
    if slope <= 0:
        return None, None
    return 60.0 / slope, float(np.std(t - (slope * k + intercept)) / slope)


def native_peak_stats(path):
    """Decoded original-rate, per-channel near-full-scale counts (not proof of clipping)."""
    count = total = 0
    peak = 0.0
    for block in sf.blocks(path, blocksize=65536, dtype='float64', always_2d=True):
        if not np.all(np.isfinite(block)):
            raise ValueError('Non-finite audio samples')
        count += int(np.count_nonzero(np.abs(block) >= 0.999))
        total += block.size
        peak = max(peak, float(np.max(np.abs(block))))
    return {'clip_frac': count / total if total else 0.0,
            'native_peak': peak, 'clip_measurement': 'decoded_native_rate_all_channels'}


def analyse_rhythm(x, sr, force_bpm=None, check_segments=True):
    import librosa
    x = np.asarray(x, dtype=float)
    if not len(x) or not np.all(np.isfinite(x)) or not np.isfinite(sr) or sr <= 0:
        raise ValueError("Finite, nonempty audio and positive sample rate required")
    if force_bpm is not None and (not np.isfinite(force_bpm) or force_bpm <= 0):
        raise ValueError("force_bpm must be finite and positive")
    onset_env = librosa.onset.onset_strength(y=x, sr=sr, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr,
                                           hop_length=HOP, trim=False, bpm=force_bpm)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)

    # --- BPM 多候选 + 置信度 (v0.2) ---
    # 实测教训: librosa 在 chiptune 上把 90.5 抓成 123 (=×4/3, 三连/附点混淆)，
    # 既不是 ×2 也不是 ×0.5，靠八度校验抓不住。所以必须输出候选集 + 置信度，
    # 低置信度的曲子标记出来走 madmom/人工/provider 已知 BPM，而不是静默用错值。
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    ac = tg.mean(axis=1)
    lags = np.arange(len(ac))
    with np.errstate(divide="ignore"):
        cand_bpm = 60.0 * sr / (HOP * np.maximum(lags, 1e-9))
    ok = (cand_bpm >= 50) & (cand_bpm <= 220)
    idx = np.where(ok)[0]
    order = idx[np.argsort(ac[idx])[::-1]]
    picks, seen = [], []
    for i in order:                       # 取互不相邻的前 3 个峰
        b = float(cand_bpm[i])
        if any(abs(b - s) / s < 0.06 for s in seen):
            continue
        seen.append(b)
        picks.append({"bpm": round(b, 2), "salience": round(float(ac[i]), 4)})
        if len(picks) >= 3:
            break
    top = picks[0]["salience"] if picks else 0.0
    second = picks[1]["salience"] if len(picks) > 1 else 0.0
    bpm_conf = round(float(1.0 - second / top), 3) if top > 0 else 0.0

    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr,
                                        hop_length=HOP, units="time")
    dur = len(x) / sr
    onset_rate = len(onsets) / dur if dur > 0 else 0.0
    onsets_per_beat = onset_rate * 60.0 / tempo if tempo > 0 else 0.0

    # 拍级同步的 onset 强度 -> 自相关求节拍型 (meter) 与乐句长度
    meter, phrase = 4, 8
    if len(beats) > 8:
        bs = librosa.util.sync(onset_env[np.newaxis, :], beats, aggregate=np.mean)[0]
        bs = bs - bs.mean()
        if np.std(bs) > 1e-9:
            def ac(lag):
                if lag >= len(bs):
                    return -np.inf
                a, b = bs[:-lag], bs[lag:]
                d = np.linalg.norm(a) * np.linalg.norm(b)
                return float(np.dot(a, b) / d) if d > 0 else -np.inf
            meter = max(METER_CANDS, key=ac)
            phrase = max([p for p in PHRASE_CANDS if p < len(bs)] or [8], key=ac)

    # Detected-grid regularity only; not an independent musical-tempo truth.
    # Local beat increments avoid the old global rounding drift.
    beat_resid, pulse_sal = None, None
    if len(beat_times) >= 8:
        fitted_bpm, residual = fit_beat_grid(beat_times)
        if fitted_bpm is not None:
            tempo = fitted_bpm
            beat_resid = round(residual, 4)
        pk = onset_env[np.clip(beats, 0, len(onset_env) - 1)]
        pulse_sal = round(float(pk.mean() / (onset_env.mean() + 1e-9)), 3)

    onsets_per_beat = onset_rate * 60.0 / tempo if tempo > 0 else 0.0
    result = {
        "bpm": round(tempo, 2),
        "bpm_candidates": picks,
        "bpm_confidence": bpm_conf,
        "beat_residual": beat_resid,      # <0.08 稳 / 0.08-0.15 尚可 / >=0.20 基本不可信
        "pulse_salience": pulse_sal,      # <1.3 = 可能根本没有脉冲
        "bpm_needs_review": bool(beat_resid is None or beat_resid >= 0.15 or bpm_conf < 0.15),
        "beat_period_s": round(60.0 / tempo, 4) if tempo > 0 else None,
        "n_beats": int(len(beats)),
        "beat_frames": [int(b) for b in beats],
        "beat_times_head": [round(float(t), 3) for t in beat_times[:16]],
        "meter": int(meter),
        "phrase_beats": int(phrase),
        "onset_rate_hz": round(onset_rate, 3),
        "onsets_per_beat": round(onsets_per_beat, 3),
        "beat_level_verified": False,
        "bpm_source": "provider_constrained_grid" if force_bpm is not None else "librosa.beat_track",
    }
    if force_bpm is not None:
        result["bpm_grid_fitted"] = result["bpm"]
        result["bpm"] = float(force_bpm)
        result["beat_period_s"] = 60.0 / force_bpm
        result["onsets_per_beat"] = round(onset_rate * 60.0 / force_bpm, 3)
        result["beat_grid_needs_review"] = beat_resid is None or beat_resid >= .15
    elif check_segments and len(x) >= 24 * sr:
        # ponytail: three windows expose conflicts, not musical truth; annotated beats
        # are required before claiming absolute beat accuracy on polyphonic music.
        n = int(20 * sr)
        offsets = sorted(set([0, (len(x)-n)//2, len(x)-n]))
        segments = [analyse_rhythm(x[o:o+n], sr, check_segments=False) for o in offsets]
        bpms = [r["bpm"] for r in segments]
        valid = all(b > 0 and r["beat_residual"] is not None and r["beat_residual"] < .15
                    for b, r in zip(bpms, segments))
        aligned = [min((b/2, b, b*2), key=lambda v: abs(v-tempo)) for b in bpms]
        spread = (max(aligned)-min(aligned))/np.median(aligned) if valid else None
        conflict = bool(spread is None or spread >= .03)
        if not conflict:
            rebuilt = analyse_rhythm(x, sr, force_bpm=float(np.median(aligned)), check_segments=False)
            # Preserve the unconstrained measurement; constraints must not turn
            # artificial regularity into stronger evidence of eligibility.
            rebuilt.update(bpm_auto=result["bpm"], beat_residual_unconstrained=result["beat_residual"],
                           bpm_confidence=result["bpm_confidence"], bpm_candidates=result["bpm_candidates"],
                           bpm_source="segment_consensus_constrained_grid",
                           bpm_needs_review=result["bpm_needs_review"] or rebuilt["beat_grid_needs_review"])
            result = rebuilt
        result.update(segment_bpms=bpms, segment_spread=spread, segment_conflict=conflict)
        result["bpm_needs_review"] = result["bpm_needs_review"] or conflict
    return result


def analyse_loop(x, sr, min_lag_s=4.0):
    """chroma 自相似求最佳循环长度。游戏 BGM 通常强循环。"""
    import librosa
    C = librosa.feature.chroma_cqt(y=x, sr=sr, hop_length=HOP)
    C = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    fps = sr / HOP
    lo = int(min_lag_s * fps)
    hi = C.shape[1] // 2
    if hi <= lo + 2:
        return {"loop_point_s": None, "loop_strength": None}
    sims = np.array([float(np.mean(np.sum(C[:, :-l] * C[:, l:], axis=0)))
                     for l in range(lo, hi)])
    best = int(np.argmax(sims))
    return {"loop_point_s": round((lo + best) / fps, 3),
            "loop_strength": round(float(sims[best]), 4)}


def analyse_spectrum(x, sr):
    import librosa
    freqs, psd = avg_power_spectrum(x, sr)
    cent = float(np.median(librosa.feature.spectral_centroid(y=x, sr=sr,
                                                             hop_length=HOP)))
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    crest = 20 * np.log10((np.max(np.abs(x)) + 1e-12) / rms)
    return {
        "spectral_schema": SPECTRAL_SCHEMA,
        "spectral_centroid_hz": round(cent, 1),
        "knee_hz": round(energy_percentile_hz(freqs, psd, KNEE_PCTL), 1),
        "hf_ratio": round(band_ratio(freqs, psd, lo=HF_EDGE_HZ), 4),
        "lf_ratio": round(band_ratio(freqs, psd, hi=LF_EDGE_HZ), 4),
        "tilt_hi_mid_db": round(spectral_tilt_db(freqs, psd), 2),
        "crest_db": round(float(crest), 2),
    }


def analyse_percussiveness(x, *, round_result=True):
    """打击性 = HPSS 打击层能量占比。复用 fusion.hpss，口径与渲染链一致。"""
    try:
        from fusion import hpss
    except Exception:
        return {"hpss_ratio": None, "hpss_source": "unavailable"}
    h, p = hpss(x)
    eh, ep = float(np.sum(h ** 2)), float(np.sum(p ** 2))
    tot = eh + ep
    ratio = ep / tot if tot > 0 else None
    return {"hpss_ratio": round(ratio, 4) if ratio is not None and round_result else ratio,
            "hpss_source": "fusion.hpss"}


# ===========================================================================
# 特征 -> 参数（效果归一化）
# ===========================================================================
def _ratio(v, ref, lo=0.10, hi=10.0, compress=0.5):
    """相对锚点的缩放系数。

    ⚠️ v0.4 修正 (2026-08-06)。旧版钳位 [0.4, 2.5] 太窄, 实测 19 首语料里
    hf_ratio 11/19、lf_ratio 14/19、hpss_ratio 10/19 的比值都顶到边界 ——
    也就是说【派生出来的差异有一大半是钳位造的, 不是音乐造的】, 会把 A1 的结论撑虚。
    语料真实跨度: hpss 0.09-6.21x, lf 0.01-2.94x, hf 0.00-1.00x。

    两处改动:
      · 钳位放宽到 [0.10, 10.0], 覆盖真实跨度;
      · **在 log 域压缩** (compress=0.5 -> 取平方根)。能量比/音色比这类量是对数感知的,
        线性比值会让极端值把参数拽到不合理的地方; log 域压缩既保方向又收敛幅度。
        compress=1.0 = 不压缩(纯线性比), 0.5 = 开方, 0 = 全忽略差异。
    """
    if v is None or ref in (None, 0):
        return 1.0
    if not np.isfinite(v) or v < 0 or not np.isfinite(ref) or ref < 0:
        raise ValueError("Invalid feature/reference ratio")
    r = float(np.clip(v / ref, lo, hi))
    return float(np.exp(compress * np.log(r)))


def derive_params(feat, ref_param=REF_PARAM, ref_feat=REF_FEAT):
    if feat.get("spectral_schema") != SPECTRAL_SCHEMA:
        raise ValueError("Legacy/unknown spectral features: recompute before parameter mapping")
    f = feat
    p = {}
    notes = {}
    p["mapping_status"] = "reference_anchored_heuristic_not_perceptually_validated"
    p["beat_dependent_params_provisional"] = not f.get("beat_level_verified", False)

    # --- 分段长度: 乐句长度换算成秒, 夹到控制粒度窗口 ---
    bpm = f["bpm"] or 120.0
    phrase = f.get("phrase_beats", 8)
    beat_s = 60.0 / bpm
    seg_beats = phrase
    while seg_beats * beat_s > SEG_MAX_SEC and seg_beats > 2:
        seg_beats //= 2                     # 乐句太长 -> 对半切, 保持与拍格对齐
    while seg_beats * beat_s < SEG_MIN_SEC:
        seg_beats *= 2
    p["seg_beats"] = int(seg_beats)
    p["seg_sec"] = round(seg_beats * beat_s, 3)
    notes["seg_beats"] = f"phrase={phrase} beats @ {bpm:.1f}BPM -> {p['seg_sec']}s"

    # Historical heuristic; Rubber Band-specific artifact calibration remains pending.
    opb = _ratio(f.get("onsets_per_beat"), ref_feat["onsets_per_beat"])
    p["rate_floor"] = round(float(np.clip(
        ref_param["rate_floor"] + 0.10 * (opb - 1.0), 0.50, 0.85)), 3)
    notes["rate_floor"] = f"onsets/beat 相对锚点 ×{opb:.2f}"

    # --- perc_fade: 打击层能量越多, 心跳越有"位置"可占; 纯和声曲拉高无意义 ---
    # 关于饱和(2026-08-06 查证): 实测 6/19 首顶在上限。**但这一项的饱和与 subband/eq_low_gain
    # 那两个不同, 它是物理正确的, 不是 bug** ——
    #   · subband 的饱和是"频带里没东西可调制却要求 depth→∞" = 假装自适应;
    #   · perc_fade 的饱和是"打击层已经拿掉 ~97%" = 设计意图本身。7/25 定的架构就是
    #     **心跳 REPLACE 打击层**(不是叠加), 所以打击性高的曲子本来就该逼近全量移除。
    #     而且 0.95 与 0.98 的听感差别在 JND 以下 —— 顶格不损失信息。
    # 上限从 0.95 提到 0.98(更贴合"替代"的设计意图), 并输出 saturated 标记, 让 A1 能如实区分
    # 「真正被音乐驱动的差异」和「顶格」, 不把顶格当成自适应的证据。
    hr_ = _ratio(f.get("hpss_ratio"), ref_feat["hpss_ratio"])
    raw_pf = ref_param["perc_fade"] * hr_ ** 0.5
    p["perc_fade"] = round(float(np.clip(raw_pf, 0.30, 0.98)), 3)
    p["perc_fade_saturated"] = bool(raw_pf > 0.98 or raw_pf < 0.30)
    notes["perc_fade"] = (f"hpss_ratio 相对锚点 ×{hr_:.2f}"
                          + ("  [顶格: 打击层近乎全量让位, 符合'心跳替代打击'的设计]"
                             if p["perc_fade_saturated"] else ""))

    # --- subband_depth: 低频随心搏搏动的深度 ---
    # ⚠️ v0.4 重写。旧公式 `ref * comp / max(lf_, 0.5)` 有两个毛病:
    #   ① `max(lf_, 0.5)` 是个魔数地板, 语料里 lf_ 普遍 <0.5, 分母恒等于 0.5 -> 退化成常数;
    #   ② **方向在极端情况下就是错的**: 旧公式说"低频越少 -> 调制越深", 但物理上
    #      子带调制产生的脉冲响度 ≈ 深度 × 该频带能量。频带里本来就没能量时,
    #      调制再深也听不出脉冲(100% 调制一个空频带还是空的), 公式却让 depth→∞,
    #      结果 17/19 首撞上限 0.90 —— 那不是"自适应", 那是饱和。
    # 实测: 语料 lf_ratio 中位 0.022, 只有锚点 chiptune(0.139) 的 16%
    #       —— 这批 chiptune/8-bit/简单合成器音乐【几乎没有低音】。
    # 正确模型: 低频能量低于 SUBBAND_MIN_LF 时, 子带这条轴【失效】, 应当如实标记,
    #           让脉冲改由 perc_fade(打击层让位)+心跳增益承担, 而不是把 depth 拉满自欺。
    lf_raw = f.get("lf_ratio") or 0.0
    lf_ = _ratio(lf_raw, ref_feat["lf_ratio"])
    if lf_raw < SUBBAND_MIN_LF:
        p["subband_depth"] = round(float(ref_param["subband_depth"]), 3)  # 给个中性值, 不参与自适应
        p["subband_effective"] = False
        notes["subband_depth"] = "频带数值上近空，保留中性深度；不是听觉有效性判定"
    else:
        # 有低音时才自适应: 低频越满, 同样深度出的脉冲越响 -> 需要的深度越小(温和的反比)
        p["subband_depth"] = round(float(np.clip(
            ref_param["subband_depth"] * lf_ ** -0.4, 0.20, 0.90)), 3)
        p["subband_effective"] = True
        notes["subband_depth"] = f"低频功率比 ×{lf_:.2f}; 有能量不代表调制可听，映射待试听"

    # --- eq_knee_hz: 用能量分位点(不是固定 Hz) = 跨曲同效果的关键 ---
    # ⚠️ v0.4: 下限从固定 500Hz 改成【跟着这首曲子自己的谱重心走】。
    # 实测语料 knee 中位才 340Hz(锚点 chiptune 是 1200), 14/19 首被固定下限 500 顶住 ——
    # 固定下限对本来就暗的曲子是错的: 它们的 340Hz 是真实的合理值, 不是异常。
    # 但下限仍要有, 否则会把基频一起砍掉 -> 取 "谱重心的 1/8" 作为自适应地板。
    cent = f.get("spectral_centroid_hz") or 2000.0
    knee_floor = max(180.0, cent / 8.0)
    p["eq_knee_hz"] = round(float(np.clip(f.get("knee_hz") or 1200.0,
                                          knee_floor, 6000.0)), 1)
    notes_knee_floor = knee_floor
    notes["eq_knee_hz"] = (f"谱能量 {KNEE_PCTL:.0%} 分位(={f.get('knee_hz')}Hz), "
                           f"自适应地板 {notes_knee_floor:.0f}Hz(=谱重心/8)")

    # --- eq_strength: 目标是"高频能量降到同一相对水平"; 本来就暗 -> 少压 ---
    hf_ = _ratio(f.get("hf_ratio"), ref_feat["hf_ratio"])
    p["eq_strength"] = round(float(np.clip(ref_param["eq_strength"] * hf_ ** 0.7,
                                           0.25, 0.95)), 3)
    notes["eq_strength"] = f"hf_ratio 相对锚点 ×{hf_:.2f}"

    # --- eq_low_gain: 心音带(<120Hz)的搁架抬升 ---
    # ⚠️ v0.4: 和 subband_depth 犯的是同一个错 —— 旧式 `/max(lf_, 0.5)` 的魔数地板
    # 让分母对语料里绝大多数曲子恒等于 0.5, 结果 13/19 首固定输出 1.80(不是自适应, 是退化)。
    # 物理上也同理: 低频带本来就近乎空的时候, 搁架抬升抬起来的主要是底噪, 不是心音。
    # -> 用与子带同一个门限: 低频太少就不抬(中性 1.0), 有低音才按占用度温和反比调整。
    if lf_raw < SUBBAND_MIN_LF:
        p["eq_low_gain"] = 1.0
        notes["eq_low_gain"] = (f"⚠️ 低频能量 {lf_raw:.4f} < {SUBBAND_MIN_LF} "
                                f"-> 不抬(抬起来的是底噪不是心音)")
    else:
        p["eq_low_gain"] = round(float(np.clip(
            1.0 + (ref_param["eq_low_gain"] - 1.0) * lf_ ** -0.4, 1.0, 2.0)), 3)
        notes["eq_low_gain"] = f"低频占用 ×{lf_:.2f} -> 抬升系数 ×{lf_**-0.4:.2f}"

    # --- 响度归一化 ---
    lufs = f.get("lufs_i")
    p["gain_norm_db"] = round(TARGET_LUFS - lufs, 2) if lufs is not None else 0.0
    p["subband_power_present"] = p["subband_effective"]
    notes["gain_norm_db"] = f"目标 {TARGET_LUFS} LUFS"

    return p, notes


# ===========================================================================
# 主流程
# ===========================================================================
FAST_EXCERPT_S = 30.0      # 快速模式取中段这么长做分析


def analyse_file(path, expect_bpm=None, force_bpm=None, fast=False, skip_loop=False):
    """fast=True: 只分析中段 30s + 跳过循环点检测(chroma_cqt 最贵)。
    用于语料初筛(80 首从 ~27min 降到 ~3min); 入选后再跑完整分析。"""
    x, sr = load_mono(path)
    info = sf.info(path)
    full_dur = len(x) / sr
    feat = {
        "file": os.path.basename(path),
        "duration_s": round(full_dur, 2),
        "native_sr": info.samplerate,
        "channels": info.channels,
        "peak": round(float(np.max(np.abs(x))) if len(x) else 0.0, 4),
        "fast_mode": bool(fast),
    }
    feat.update(native_peak_stats(path))
    if fast and full_dur > FAST_EXCERPT_S * 1.5:
        c = len(x) // 2
        h = int(FAST_EXCERPT_S * sr / 2)
        x = x[max(0, c - h):c + h]
    feat.update(analyse_rhythm(x, sr, force_bpm=force_bpm))
    feat.update(analyse_spectrum(x, sr))
    feat.update(analyse_percussiveness(x))
    if not fast and not skip_loop:       # chroma_cqt 是最贵的一步, 初筛不需要
        feat.update(analyse_loop(x, sr))
    feat["lufs_i"] = round(integrated_lufs(x, sr), 2)

    if expect_bpm:
        r = feat["bpm"] / expect_bpm
        octv = min([0.5, 1.0, 2.0], key=lambda o: abs(r - o))
        feat["bpm_check"] = {
            "expected": expect_bpm,
            "ratio": round(r, 3),
            "octave_error": None if abs(r - 1.0) < 0.04 else f"×{octv}",
        }

    params, notes = derive_params(feat)
    return {"features": feat, "params": params, "derivation_notes": notes}


def main():
    ap = argparse.ArgumentParser(description="ARE 自适应前端 v0: 音频 -> 特征 -> 形变参数")
    ap.add_argument("path", help="wav 文件或目录(配合 --batch)")
    ap.add_argument("--out", default=None, help="输出 JSON 路径 / 目录")
    ap.add_argument("--batch", action="store_true", help="批量处理目录")
    ap.add_argument("--expect-bpm", type=float, default=None, help="已知 BPM, 用于八度校验")
    ap.add_argument("--make-reference", action="store_true",
                    help="把本曲实测特征打印成 REF_FEAT 代码块(校准锚点用)")
    ap.add_argument("--self-check", action="store_true",
                    help="自洽性检验: 派生参数 vs 人耳定稿值 REF_PARAM")
    ap.add_argument("--force-bpm", type=float, default=None,
                    help="provider-side 已知 BPM 时直接给定, 跳过自动检测")
    a = ap.parse_args()

    if a.batch:
        files = sorted(f for f in os.listdir(a.path)
                       if f.lower().endswith((".wav", ".flac", ".ogg", ".mp3")))
        allr = {}
        for fn in files:
            print(f"[analyse] {fn} ...", file=sys.stderr)
            try:
                allr[fn] = analyse_file(os.path.join(a.path, fn))
            except Exception as e:
                allr[fn] = {"error": str(e)}
                print(f"  ! {e}", file=sys.stderr)
        out = a.out or "corpus_analysis.json"
        if os.path.isdir(out):
            out = os.path.join(out, "corpus_analysis.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(allr, fh, ensure_ascii=False, indent=2)
        print(f"\n{len(allr)} 首 -> {out}")
        return

    res = analyse_file(a.path, expect_bpm=a.expect_bpm, force_bpm=a.force_bpm)

    if a.self_check:
        print("\n=== 自洽性检验: 自动派生 vs 人耳定稿 ===")
        print(f"{'参数':<16}{'人耳':>10}{'自动':>10}{'相对差':>10}")
        worst = 0.0
        for k, ref in REF_PARAM.items():
            got = res["params"].get(k)
            if got is None:
                continue
            d = abs(got - ref) / abs(ref)
            worst = max(worst, d)
            flag = "  <-- 超 10%" if d > 0.10 else ""
            print(f"{k:<16}{ref:>10.3f}{got:>10.3f}{d:>9.1%}{flag}")
        print(f"\n最大相对差 {worst:.1%} —— " +
              ("✅ 锚点自洽" if worst <= 0.10 else "⚠️ 映射需修正"))

    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(txt)
        print(f"-> {a.out}")
    print(txt)

    if a.make_reference:
        f = res["features"]
        print("\n# ---- 把下面这块粘回 analyze_track.py 的 REF_FEAT ----", file=sys.stderr)
        print("REF_FEAT = {", file=sys.stderr)
        for k in ("hpss_ratio", "lf_ratio", "hf_ratio", "onsets_per_beat", "knee_hz"):
            print(f'    "{k}": {f.get(k)},', file=sys.stderr)
        print("}", file=sys.stderr)


if __name__ == "__main__":
    main()
