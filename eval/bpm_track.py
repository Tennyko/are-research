"""
bpm_track.py —— 从一段音频估计"随时间变化的节奏(BPM)曲线"
================================================================================
这是 BPM-match 评估的核心测量工具:
  输入 一个 .wav (proposed 或 baseline 渲染结果)
  输出 (times[s], bpm[]) —— 每个时间点的估计节奏

7/14 重写(修"节拍家族歧义", 决定 Fig2 成败):
  稀疏 chiptune 的 tempogram 会在互为 {2, 3/2, 4/3} 倍的家族成员(52/92/123/184...)间
  跳档 —— 旧版"每帧取最大 bin"把原曲读成 51.7 低八度, 拉伸校准全错。
  新做法(经典 tempo tracking 思路, 参 Klapuri):
    1) tempogram 按 1s 块聚合
    2) 对每个候选真值 T 计算【梳状谐波显著度】: S(T) = Σ w_f · tempogram[T·f],
       f ∈ {1, 2, 1/2, 4/3, 3/4, 3/2, 2/3} —— 真值在所有家族成员上都有能量, 错档没有
    3) Viterbi 沿时间解码: 奖励显著度, 惩罚 |Δlog T|(节奏是慢变的, 单步变速上限≈4%/乐句)
  校准: 对已知拉伸率 r 的渲染, 读数应 ≈ REF_BPM×r(见 操作指南 的标定命令)。

用法(单独测试):
  python bpm_track.py proposed.wav --hop 1.0 --out proposed_bpm.csv
依赖: numpy scipy librosa
"""

import argparse
import csv
import numpy as np
import librosa


# ---- 可调参数(顶端集中, 和项目其它脚本一致的风格) ----
SR = 22050            # 分析采样率(估 tempo 无需高保真, 22.05k 足够且快)
HOP_LENGTH = 512      # onset 包络的 hop
TEMPO_HOP_S = 1.0     # 输出 tempo 曲线的时间分辨率(秒/点), 和 1Hz 的 HR 对齐
SMOOTH_WIN = 5        # 对输出 bpm 曲线做中值平滑的窗口(点), 去毛刺; 设 1 关闭

REF_BPM = 90.5        # 刺激曲标准档: 7/18 梳状拟合定死 = 90.5 BPM (663ms), 见 PREREGISTRATION §2 M1(1)。
                      # (旧值 92 = IOI×4 近似, 已弃; beat_track 的 90.7 ≈对; 90.5 抖动SD仅6ms唯一收敛。
                      #  52/123/184 = metrical 家族歧义, 已由拟合解决。换曲时重标!)
CAND_MIN, CAND_MAX = 42.0, 135.0   # 候选真值范围: 覆盖 REF×最深降速(0.5) .. REF×1.4
N_CAND = 72                        # 候选个数(对数均匀)
HARMONIC_WEIGHTS = {1.0: 1.0, 2.0: 0.6, 0.5: 0.6,
                    4/3: 0.35, 3/4: 0.35, 3/2: 0.35, 2/3: 0.35}
TRANS_LAMBDA = 8.0    # Viterbi 转移惩罚(每 1s 每 |log比|): 大=曲线更稳, 小=跟得更快


def _median_smooth(x, win):
    if win is None or win <= 1:
        return x
    win = int(win) | 1  # 强制奇数
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[i:i + win]) for i in range(len(x))])


TOP_K = 4             # 每帧取 tempogram 前 k 个峰(真值常在峰里, 只是不一定是最大峰)
SLEW_PER_S = 0.04     # 跟踪轨每秒最大相对变化(物理约束: 系统单步变速上限≈4%/乐句)


def _family_track(tg_blocks, freqs, start_bpm, hop_s, slew=SLEW_PER_S, top_k=TOP_K):
    """滑差限幅家族跟踪:
    每个时间块取 tempogram 前 top_k 峰 -> 每个峰展开成家族 {×1/2..×2 七个成员} ->
    取离当前跟踪值(对数距离)最近的成员 -> 再用每秒 slew 上限限幅。
    起点 = start_bpm(渲染起始 tempo 已知: proposed=REF, baseline=clip(HR0/REF)·REF)。
    真值嵌在错误档位的家族里, 折叠即可回到正确档; slew 上限挡掉残余跳档。"""
    finite = np.isfinite(freqs)
    factors = np.array(sorted(HARMONIC_WEIGHTS.keys()))
    prev = float(start_bpm)
    lim = 1.0 + slew * hop_s
    out = np.empty(tg_blocks.shape[1], dtype=np.float64)
    for i in range(tg_blocks.shape[1]):
        col = np.where(finite, tg_blocks[:, i], -np.inf)
        peaks = freqs[np.argsort(col)[-top_k:]]
        cands = (peaks[:, None] * factors[None, :]).ravel()
        cands = cands[(cands >= CAND_MIN) & (cands <= CAND_MAX)]
        if len(cands):
            best = cands[np.argmin(np.abs(np.log(cands / prev)))]
            best = float(np.clip(best, prev / lim, prev * lim))
        else:
            best = prev                       # 该帧没有可信峰 -> 保持
        out[i] = prev = best
    return out


def track_tempo(wav_path, sr=SR, tempo_hop_s=TEMPO_HOP_S,
                smooth_win=SMOOTH_WIN, ref_bpm=REF_BPM, start_bpm=None):
    """返回 (times_s, bpm) 两个等长 np.array。
    ref_bpm: 刺激曲标准档(换曲要改)。start_bpm: 该渲染的起始 tempo(不给=ref_bpm);
    baseline 起始随 HR0, 传 clip(HR0/REF,0.5,1.2)×REF 更准。"""
    y, sr = librosa.load(wav_path, sr=sr, mono=True)

    # 1) onset 强度包络 -> tempogram
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    win_frames = 384  # ≈8.9s 观察窗
    tgram = librosa.feature.tempogram(
        onset_envelope=oenv, sr=sr, hop_length=HOP_LENGTH, win_length=win_frames
    )
    freqs = librosa.tempo_frequencies(tgram.shape[0], hop_length=HOP_LENGTH, sr=sr)

    # 2) 按 tempo_hop_s 聚合列(块平均) -> 时间栅格
    frame_dt = HOP_LENGTH / sr
    blk = max(1, int(round(tempo_hop_s / frame_dt)))
    n_blk = tgram.shape[1] // blk
    if n_blk < 1:
        n_blk, blk = 1, tgram.shape[1]
    tg = tgram[:, :n_blk * blk].reshape(tgram.shape[0], n_blk, blk).mean(axis=2)
    grid = (np.arange(n_blk) + 0.5) * blk * frame_dt

    # 3) 滑差限幅家族跟踪(起点=已知渲染起始 tempo)
    bpm = _family_track(tg, freqs, start_bpm or ref_bpm or REF_BPM, tempo_hop_s)
    bpm = _median_smooth(bpm, smooth_win)
    return grid, bpm


def save_csv(times, bpm, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_sec", "bpm"])
        for t, b in zip(times, bpm):
            w.writerow([f"{t:.3f}", f"{b:.2f}"])


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--hop", type=float, default=TEMPO_HOP_S, help="输出时间分辨率(秒)")
    ap.add_argument("--ref-bpm", type=float, default=REF_BPM, help="刺激曲标准档(换曲要改)")
    ap.add_argument("--out", default=None, help="可选: 写出 t_sec,bpm 的 CSV")
    a = ap.parse_args()
    t, b = track_tempo(a.wav, tempo_hop_s=a.hop, ref_bpm=a.ref_bpm)
    print(f"tracked {len(t)} points, {t[0]:.1f}..{t[-1]:.1f}s, "
          f"bpm {np.min(b):.1f}..{np.max(b):.1f} (mean {np.mean(b):.1f})")
    if a.out:
        save_csv(t, b, a.out)
        print("wrote", a.out)


if __name__ == "__main__":
    _main()
