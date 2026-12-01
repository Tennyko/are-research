"""
fusion.py —— 心跳"融进"音乐的三轴 DSP 融合 (numpy only, 无 scipy/librosa/神经网络)。
逻辑与已试听通过的 fuse_heartbeat_proto.py 一致:
  (1) HPSS 差分   : 谐波层保留 / 打击层随 α 淡出, 由心跳接管节奏
  (2) 子带包络嵌入: 低频带振幅被心动包络调制 -> 音乐低音随心跳搏动
  (3) 内感受 EQ   : 频谱随 α 塑向心音频段 (压 >2k, 微抬 <120Hz)
供 offline_morph_beatlock.py 的 --fuse 分支调用: 复用它已算好的 A(变速母版) + C(锁相心跳),
所以心跳/拍点相位已由 beat-lock 对齐, 融合不再引入时差。
"""
import numpy as np
try:
    from scipy import ndimage as _ndi          # 用户机有 scipy: C 实现中值滤波, 低内存/快
except Exception:
    _ndi = None

# ==== 融合强度旋钮 (三阶段: α 由 guide 驱动; 心跳"替代拍点"承载 tempo, 音乐随 α 渐退) ====
PERC_FADE     = 0.85   # 打击层随 α 淡出程度 (高=鼓点让位给心跳, 听者通过心跳感知 tempo)
EQ_STRENGTH   = 0.80   # 内感受EQ 混入强度 (随 α 把频谱塑向心音); 7/29 0.60->0.80
# 内感受 EQ 的形状(见 intero_eq_full 的说明): 拐点以上按对数斜率衰减, 与采样率无关。
EQ_KNEE_HZ    = 1200.0 # 从这里开始压高频 (旧版 2000)
EQ_SLOPE      = 1.1    # 对数斜率, 约 -6.6 dB/oct
EQ_FLOOR      = 0.06   # 最深压到 -24 dB
EQ_LOW_HZ     = 120.0  # 心音带微抬: 从这里往下抬满
EQ_LOW_SHELF_HI = 240.0  # 抬升在 240->120 Hz 之间用升余弦过渡(旧版是硬台阶, 会振铃)
EQ_LOW_GAIN   = 1.4
# EQ 只负责音色, 不负责响度。开着这个, 倾斜之后补一个总能量守恒的增益,
# 音乐的电平就只由 MUSIC_RECEDE 决定。关掉会退回 7/29 那版"压高频顺带压音量"的行为。
EQ_LEVEL_COMPENSATE = True
# 同理: 子带调制只负责"低频随心跳搏动", 不负责平均响度。
SUBBAND_LEVEL_COMPENSATE = True
HPSS_HOP      = 512    # 7/29: 1024 -> 512。改过的 STFT 要 75% 交叠重建才干净,
                       # 50% 交叠下掩蔽引入的伪影会直接漏进输出。代价是 HPSS 慢一倍。
SUBBAND_DEPTH = 0.60   # 低音随心跳搏动深度
MUSIC_RECEDE  = 0.70   # 音乐随 α 渐退多少 (α=1 时音乐降到 1-此值, 心跳主导; 三阶段的"C 主导")
MUSIC_END_FLOOR = 0.0  # 结尾音乐淡到的余量 (0=淡到静音只剩心跳; 0.15=留 floor; floor-vs-0 待老师定)
HB_BASE       = 0.20   # 心跳基础增益
HB_GAIN       = 0.95   # 心跳随 α 增益 (α=1 心跳主导)


def _fast_len(n):                               # 补到 2 的幂, 避免怪数长度 FFT 巨慢
    return 1 << int(np.ceil(np.log2(max(2, n))))


# ---- FFT zero-phase lowpass / interoception EQ (补零到快长度) ----
def lowpass(x, sr, cut, order=8):
    N = len(x); nf = _fast_len(N)
    X = np.fft.rfft(x, n=nf); f = np.fft.rfftfreq(nf, 1 / sr)
    return np.fft.irfft(X * (1.0 / (1.0 + (f / cut) ** order)), n=nf)[:N]


def intero_eq_full(x, sr, knee_hz=None, low_gain=None):
    """alpha=1 的完整内感受 EQ; 时变由调用端按 α 与原信号线性混合。

    7/29 改写(老师: 心跳主导段的游戏乐高频再压一些, 会更自然)。两处变化:

    1) 旧版斜坡是【线性于频率、且按 Nyquist 归一】: w = 1 - (f-2000)/(nyq-2000)*0.85。
       这让同一份代码在不同采样率下压制量完全不同 —— 8 kHz 处 22.05k 渲染压到 0.44,
       44.1k 渲染只压到 0.75(约 -1.4 dB, 几乎没压)。视频用的正是 44.1k 那版,
       所以老师听到的高频偏亮不是错觉, 是这个归一化的副作用。
    2) 新版改成【对数斜率】: 拐点以上每倍频程固定衰减, 与采样率无关, 听感上就是
       "把滤波器慢慢关小", 比线性斜坡自然。

    EQ_SLOPE=1.1 约等于 -6.6 dB/oct; 配合 EQ_STRENGTH=0.80, α=1 时净效果约:
       2 kHz -3.7 dB / 4 kHz -7.7 dB / 8 kHz -10.5 dB(与采样率无关)。

    3) 幅频曲线上不留台阶: 频域上的硬台阶 = 时域上的振铃, 落在心音带上会把心跳的瞬态抹糊。
       所以拐点和低频架子都用升余弦过渡, 而不是旧版 `w[f<120] *= 1.4` 那种直接跳变。
    """
    knee_hz = EQ_KNEE_HZ if knee_hz is None else knee_hz
    low_gain = EQ_LOW_GAIN if low_gain is None else low_gain
    N = len(x); nf = _fast_len(N)
    X = np.fft.rfft(x, n=nf); f = np.fft.rfftfreq(nf, 1 / sr)

    tilt = np.clip((np.maximum(f, 1e-9) / knee_hz) ** (-EQ_SLOPE), EQ_FLOOR, 1.0)
    b = np.clip((f - knee_hz * 0.8) / (knee_hz * 0.4), 0.0, 1.0)   # 拐点上下各留 20% 过渡
    b = 0.5 * (1.0 - np.cos(np.pi * b))
    w = (1.0 - b) + b * tilt

    s = np.clip((EQ_LOW_SHELF_HI - f) / (EQ_LOW_SHELF_HI - EQ_LOW_HZ), 0.0, 1.0)
    s = 0.5 * (1.0 - np.cos(np.pi * s))
    w = w * (1.0 + (low_gain - 1.0) * s)

    if EQ_LEVEL_COMPENSATE:
        # 只改音色, 不改响度 —— 补一个使总能量守恒的增益。
        # 7/29 实测(S5, music-only): 不补偿时音乐比 MUSIC_RECEDE 预测的还要低,
        #   α=0.34 低 1.7 dB / α=0.77 低 4.6 dB / α=0.93 低 5.8 dB。
        # 原因: chiptune 高频能量占比大, 从 1.2 kHz 往上倾斜等于顺手把总音量也压了。
        # 后果: EQ 偷偷兼了音量控制, 和 MUSIC_RECEDE 打架, 听感就是
        #   "心跳一浮现, 音乐在一个循环里掉一大块"。
        # 补偿之后音乐电平只由 MUSIC_RECEDE 决定, 一个旋钮管一件事;
        # 高频照压不误(音色照样变暗), 变的只是不再连带掉响度。
        P = np.abs(X) ** 2
        w = w * np.sqrt(P.sum() / (np.sum(P * w * w) + 1e-20))
    return np.fft.irfft(X * w, n=nf)[:N]


# ---- minimal STFT / ISTFT / median-HPSS ----
def _stft(x, n_fft=2048, hop=512):
    win = np.hanning(n_fft).astype(np.float64); pad = n_fft // 2
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad + n_fft)])
    frames = 1 + (len(xp) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    return np.fft.rfft(xp[idx] * win, axis=1), win, pad


def _istft(F, win, hop, length, pad):
    n_fft = len(win); xr = np.fft.irfft(F, n=n_fft, axis=1) * win
    out = np.zeros(pad + length + pad + n_fft); wsum = np.zeros_like(out)
    for i in range(F.shape[0]):
        s = i * hop; out[s:s + n_fft] += xr[i]; wsum[s:s + n_fft] += win ** 2
    out /= np.maximum(wsum, 1e-8)
    return out[pad:pad + length]


def _medfilt_axis(mag, k, axis):
    if k <= 1:
        return mag
    if _ndi is not None:                        # 快路径: scipy, 低内存
        size = [1, 1]; size[axis] = k
        return _ndi.median_filter(mag, size=tuple(size), mode="nearest")
    # numpy 回退 (小信号可用; 长信号内存大, 故优先 scipy)
    m = np.moveaxis(mag, axis, 0); pad = k // 2
    mp = np.pad(m, ((pad, pad),) + ((0, 0),) * (m.ndim - 1), mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(mp, k, axis=0), axis=-1)
    return np.moveaxis(med, 0, axis)


def hpss(x, n_fft=2048, hop=HPSS_HOP, k_h=17, k_p=17):
    F, win, pad = _stft(x, n_fft, hop); mag = np.abs(F)
    H = _medfilt_axis(mag, k_h, axis=0); P = _medfilt_axis(mag, k_p, axis=1)
    eps = 1e-9
    Mh = H ** 2 / (H ** 2 + P ** 2 + eps); Mp = P ** 2 / (H ** 2 + P ** 2 + eps)
    return _istft(F * Mh, win, hop, len(x), pad), _istft(F * Mp, win, hop, len(x), pad)


# ---- cardiac envelope from S1 times ----
def cardiac_env(s1_times, sr, n, sigma=0.12):
    env = np.zeros(n)
    L = int(0.30 * sr); g = np.exp(-(np.arange(-L, L) / sr) ** 2 / (2 * sigma ** 2))
    for b in s1_times:
        i0 = int(b * sr)
        a = max(0, i0 - L)
        if a >= n:                      # 心跳时刻超出本次渲染长度(done 提前触发被截断) -> 跳过
            continue
        seg = g[max(0, L - i0):]
        seg = seg[:max(0, n - a)]       # 注意: n-a 为负时切片会从尾部截取, 必须 clamp 到 0
        if len(seg) == 0:
            continue
        env[a:a + len(seg)] = np.maximum(env[a:a + len(seg)], seg)
    return env


def alpha_from_hr(t_hr, hr, n, sr, smooth_s=4.0):
    """cardiac-morph 进度 α(t): 从峰值向静息恢复了多少 (0=游戏音乐, 1=融成心跳)。
    平滑在稀疏 HR 网格上做(几百点), 再插值到全长 -> O(N), 避免大核 convolve 巨慢。"""
    peak, rest = float(np.max(hr)), float(np.min(hr))
    a = np.clip((peak - hr) / (peak - rest + 1e-9), 0.0, 1.0)
    dt = float(np.median(np.diff(t_hr))) if len(t_hr) > 1 else 1.0
    k = max(1, int(round(smooth_s / max(dt, 1e-6))))
    if k > 1 and len(a) >= k:
        a = np.convolve(a, np.ones(k) / k, mode="same")   # 小核 × 稀疏网格 = 瞬间
    return np.interp(np.arange(n) / sr, t_hr, a)


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def fuse_offline(A, sr, C, s1_times, alpha_t, music_env=None, verbose=True, return_stems=False,
                 *, params=None, axis_progress=None, normalize=True):
    """A=变速音乐母版, C=锁相心跳(已对齐拍点), alpha_t=逐样本 morph 进度。返回融合 mix。"""
    import time
    t = time.time()
    def tick(name):
        nonlocal t
        if verbose:
            print(f"      [fusion] {name}: {time.time()-t:.1f}s", flush=True); t = time.time()
    if verbose:
        print(f"      [fusion] scipy-median={_ndi is not None}  N={len(A)} ({len(A)/sr:.0f}s@{sr})", flush=True)
    n = len(A); C = C[:n]; alpha_t = np.asarray(alpha_t[:n], dtype=float)
    if n == 0 or len(C) != n or len(alpha_t) != n or not np.isfinite(sr) or sr <= 0:
        raise ValueError('Nonempty, matching audio/progress lengths and positive sample rate required')
    if not all(np.all(np.isfinite(v)) for v in (A, C, alpha_t)) or np.any((alpha_t<0)|(alpha_t>1)):
        raise ValueError('Invalid audio or morph progress')
    limits = dict(perc_fade=(0,1), subband_depth=(0,.95), eq_strength=(0,1),
                  eq_knee_hz=(20,sr/2), eq_low_gain=(.5,2), music_recede=(0,1), duck_strength=(0,1))
    settings = dict(perc_fade=PERC_FADE, subband_depth=SUBBAND_DEPTH, eq_strength=EQ_STRENGTH,
                    eq_knee_hz=EQ_KNEE_HZ, eq_low_gain=EQ_LOW_GAIN,
                    music_recede=MUSIC_RECEDE, duck_strength=.35)
    if params is not None:
        if set(params)-set(settings):
            raise ValueError('Unknown fusion parameter')
        settings.update(params)
    for key,value in settings.items():
        if not np.isfinite(value) or not limits[key][0] <= value <= limits[key][1]:
            raise ValueError(f'Invalid parameter {key}: {value}')
    curves = dict.fromkeys(('percussion','subband','eq','heartbeat','music'), alpha_t)
    if axis_progress is not None:
        if set(axis_progress)-set(curves):
            raise ValueError('Unknown morph axis')
        for key,value in axis_progress.items():
            value=np.asarray(value,dtype=float)
            if value.shape != (n,) or not np.all(np.isfinite(value)) or np.any((value<0)|(value>1)):
                raise ValueError(f'Invalid progress curve {key}')
            curves[key]=value
    perc=settings['perc_fade']*curves['percussion']
    sub=settings['subband_depth']*curves['subband']
    eq=settings['eq_strength']*curves['eq']
    env = cardiac_env(s1_times, sr, n); tick("env")
    xh, xp = hpss(A); tick("hpss")                          # (1) HPSS: 打击层轻淡(保住 tempo 可感知)
    m = xh[:n] + (1.0 - perc) * xp[:n]
    low = lowpass(m, sr, 150); rest = m - low               # (2) 子带包络嵌入
    mod = (1 - sub) + sub * env
    if SUBBAND_LEVEL_COMPENSATE:
        # 和 EQ 同一类问题: 这一项本该只让低频"随心跳搏动", 但 env 大部分时间接近 0,
        # 所以它顺带把低频的平均电平也压了(α=0.9 时低频均值只剩 ~0.46, 约 -6.7 dB)。
        # chiptune 的能量重心就在低频, 于是听感变成"心跳一浮现, 音乐在一个循环里掉一大块"。
        # 归一到均值为 1: 搏动的形状原样保留, 平均响度交还给 MUSIC_RECEDE。
        #
        # 注意必须用【随 α 变化的期望均值】, 不能用整条 mod 的全局均值 ——
        # 全局均值会把 α≈0 的开头也一起抬上去, 那是凭空加音量, 等于引入新毛病。
        ref = (1 - sub) + sub * float(env.mean())
        mod = mod / np.maximum(ref, 1e-6)
    m = rest + low * mod; tick("subband")
    m_eq = intero_eq_full(m, sr, settings['eq_knee_hz'], settings['eq_low_gain'])
    m = m * (1 - eq) + m_eq * eq; tick("eq")
    Cn = C / (np.abs(C).max() + 1e-9)                       # 心跳"替代拍点" (锁相 C + ducking)
    duck = 1.0 - settings['duck_strength'] * curves['heartbeat'] * env
    m_gain = 1.0 - settings['music_recede'] * curves['music']
    if music_env is not None:                              # 结尾 fade-out 包络 (音乐淡到 floor/0, 心跳留)
        m_gain = m_gain * music_env[:n]
    music_only = m * m_gain * duck                          # 关掉心跳的同一渲染(sample-exact)
    hb = ((HB_BASE + HB_GAIN)*curves['heartbeat'] if axis_progress is not None
          else HB_BASE + HB_GAIN*alpha_t)
    out = music_only + hb * Cn * _rms(m) / (_rms(Cn) + 1e-9); tick("mix")
    g = 0.95 / (np.abs(out).max() + 1e-9) if normalize else 1.0
    if return_stems:
        return (out * g).astype(np.float32), (music_only * g).astype(np.float32)
    return (out * g).astype(np.float32)
