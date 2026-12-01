"""
tstretch.py —— 全项目统一的时间拉伸(变速)后端: 单一真源(single source of truth)
================================================================================
原则(7/14 立, 8/10 才真正做到): 实时与离线必须用【同一基础算法】, 否则评估测的不是你演示的系统。
  · 2026-09-16: 离线默认 Rubber Band CLI R2/c5；原生 realtime 尚未在本机验证。
  · 顺序渲染请传 `stretcher=` 复用同一个 RealtimeStretcher 实例(跨段不重置相位)。
  · 变速器不是本工作的贡献(贡献 = morph 轨迹 + 等功率淡化 + 信息驱动 pad + HR 追踪控制),
    所有生产请求仅允许 Rubber Band，缺失即报错；不宣称 CLI 与 realtime 完全等价。

约定: rate = 播放速度因子。rate<1 = 变慢(输出更长), rate>1 = 变快。三个后端语义一致。
依赖: PATH 上的 rubberband CLI + 已有 soundfile；原生 realtime 可选 pylibrb，无回退。
"""

import numpy as np
import librosa
import shutil
import subprocess
import tempfile
from pathlib import Path
import soundfile as sf


try:
    import pytsmod as _tsm
    _HAS_TSM = True
except Exception:
    _HAS_TSM = False
try:
    import pyrubberband as _prb
    _HAS_RB = True
except Exception:
    _HAS_RB = False
try:
    import pylibrb as _rbrt          # 原生绑定(nanobind), 进程内调用, 支持 realtime 模式
    _HAS_RBRT = True
except Exception:
    _HAS_RBRT = False

# 全项目默认后端。
# 2026-08-10 定案(LIU 拍板): **统一到 rubberband-rt**, 离线与实时走【完全同一条码路】。
# 演进史(别再改回去, 除非重跑 qa_30_实验与试听/90_旧评估批次/stretch_ab.py):
#   · 7/14 锁 WSOLA: 理由是"实时与离线必须同一算法, 否则 Fig2 测的不是你演示的东西"。
#   · 7/29 离线换 rubberband(CLI): WSOLA 逐段拼接波形, 在方波材料上把 6kHz 以上谱平坦度
#     从 0.198 抬到 0.29-0.39 = "刺啦"声。当时实时用不了 RB(pyrubberband 每次起子进程),
#     于是被迫接受"离线 RB / 实时 WSOLA"两条码路。
#   · 8/5 发现 pylibrb: Rubber Band 库【原生支持实时】(OptionProcessRealTime), 之前的障碍
#     是【绑定方式】不是库本身。实测 RTF 0.0106 / 启动延迟 23ms / 76x 余量。
#   · 8/10 统一: 既然实时也能用 RB, 7/14 那条原则第一次真正做得到 —— 离线也改用
#     rubberband-rt(realtime 模式), 两端同一条码路, "评估≠演示"的风险彻底消失。
# ⚠️ 代价: realtime 模式**不能 study()**(无预分析 pass), 离线音质可能略逊 CLI 版。
#    这是【已知的、有意接受的】权衡, 需用 qa_30_实验与试听/90_旧评估批次/stretch_ab.py 实测+实听坐实后写进论文。
# 2026-09-16: current offline evaluation uses installed CLI R2/c5 only.
# Native realtime is explicit and must fail if unavailable; no algorithm fallback.
DEFAULT_BACKEND = "rubberband"

# —— WSOLA 音质旋钮(7/14 修"中段杂音") ——
# 杂音根因: heavy stretch(rate 低到 ~0.62, s≈1.6)时 WSOLA 用默认小窗(1024≈23ms@44.1k)
# 对音乐性(和声为主)内容做对齐, 窗太短 -> 相位对不齐 -> "颤/抖/金属感"伪影。
# 对策: 窗加大到 2048(~46ms), 搜索容差同步加大 -> 和声内容对齐质量明显提升。
# 代价: 瞬态(鼓点)稍微糊一点 —— 本项目目标本来就是"变平静", 可接受。
WSOLA_WIN = 2048          # 分析/合成窗长(样本)
WSOLA_TOL = 1024          # 对齐搜索容差(样本), 越大越容易找到相位一致的拼接点
# 单步变速幅度上限: 相邻两个控制拍(乐句)之间 rate 最多变这么多。
# 一次猛拉(比如 0.15)会让 WSOLA 突然进入深拉伸区, 伪影一下子冒出来且听感突兀;
# 分几拍走完同样的总量, 每步都待在浅拉伸区, 听感平滑得多。
RATE_MAX_STEP = 0.04

# —— 相位声码器(librosa)的分析窗 ——
# 7/29: WSOLA 的"刺啦"来自逐段波形拼接; 相位声码器不拼接, 所以没有这个杂音,
# 代价是 phasiness(谐波之间的相位一致性丢失) —— 听感就是"糊、少了立体感"。
# phasiness 随频率分辨率变好而减轻: n_fft 越大, 每个 bin 越接近只装一条谐波,
# 相位就越不容易串。chiptune 的谐波稀疏且稳定, 属于最适合放大 n_fft 的材料。
LIBROSA_NFFT = 2048
LIBROSA_HOP = None        # None = librosa 默认(n_fft//4)

# —— Rubber Band 的命令行参数 ——
# 它也是相位声码器一族, 但比 librosa 多两样关键的东西: 相位锁定(phase locking)
# 与瞬态检测+相位重置。前者压 phasiness(librosa 那种"糊"), 后者保住起振(librosa 抹掉了 15% 的瞬态)。
# 所以理论上它同时避开 WSOLA 的拼接刺啦和 librosa 的糊 —— 但必须实听验证。
#   -3 : R3 引擎(Rubber Band 3.x)
#   -c : crispness 0-6, 越高越保瞬态、越低越平滑
#
# 7/29 定稿: 【R2 引擎 + crispness 5】, 即 {"-c": "5"}, 不加 -3。
# 这是逐档试听的结果, 不是照搬"新引擎更好"的直觉:
#   rb-r3-c5 / rb-r3-c3 都试过, R2 反而杂音更少、更顺滑, 立体感更好, 落拍后的拖曳听不到。
#   R3 在这份 chiptune 上会显得更"被处理过"。
# 别因为 R3 版本号更新就改回去 —— 要改先重跑 qa_30_实验与试听/90_旧评估批次/stretch_ab.py 并实听。
RB_ARGS = {"-c": "5"}


def limit_rate_step(prev_rate, target_rate, max_step=RATE_MAX_STEP, max_step_up=None):
    """把目标 rate 夹在 [prev-max_step, prev+上行上限] 内。prev_rate=None 直接放行。
    max_step_up: 默认 None=对称(上行=下行, 诚实跟随)。给更小的值=非对称("易慢难快"),
    听感更自然但对"同步跟随"的主张有公平性问题(上行凭什么更慢?) —— 7/14 决定:
    默认保持对称, 非对称仅作为可评估的选项, 采用与否待 Zempo 确认。"""
    if prev_rate is None:
        return float(target_rate)
    up = max_step if max_step_up is None else max_step_up
    return float(min(max(target_rate, prev_rate - max_step), prev_rate + up))


def available_backends():
    """返回当前环境实际可用的后端(按优先级)。"""
    b = []
    if shutil.which("rubberband"):
        b.append("rubberband")
    if _HAS_RBRT:
        b.append("rubberband-rt")
    return b


def resolve_backend(backend=DEFAULT_BACKEND):
    """Rubber Band only. Missing engines are errors, never silent fallbacks."""
    b = (backend or DEFAULT_BACKEND).lower()
    if b in ("rubberband-rt", "rb-rt", "rbrt"):
        b = "rubberband-rt"
    if b not in ("rubberband", "rubberband-rt"):
        raise ValueError(f"ARE requires Rubber Band, not {backend!r}")
    if b not in available_backends():
        raise RuntimeError(f"Requested {b} is unavailable; no fallback permitted")
    return b


def time_stretch(y, sr, rate, backend=DEFAULT_BACKEND, fix_length=True,
                 stretcher=None):
    """
    统一变速。rate<1 = 变慢, rate>1 = 变快。
    backend: "rubberband-rt"(默认, 离线/实时同一条码路) | "rubberband"(CLI, 有 study)
             | "wsola" | "librosa"(兜底)。
    stretcher: 可选的 RealtimeStretcher 实例。**顺序渲染(逐段/逐拍)时强烈建议传一个持续实例**
             —— 跨段相位不重置, 少一整类接缝。不传则每次开一次性实例: 算法与长度契约一致,
             只是拿不到跨段连续性的好处。
    fix_length=True: 强制输出长度精确 = round(len(y)/rate)。
      —— 这是段边界 timing 对齐的前提: 每段输出长度可预测, beat 网格才不会累积漂移。
      (pytsmod 本身就精确; librosa/rubberband 可能差几个样本, 这里统一裁齐/边沿补齐。)
    不可用的后端报错。返回 float32。rate=1 是明确的 identity 对照。
    """
    y = np.asarray(y, dtype=np.float32).ravel()
    if not np.isfinite(rate) or rate <= 0 or sr <= 0 or not np.all(np.isfinite(y)):
        raise ValueError("Finite audio, positive sample rate and stretch rate required")
    b = resolve_backend(backend)
    if rate == 1.0 or len(y) == 0:
        return y.copy()

    if b == "rubberband-rt":
        st = stretcher or make_realtime_stretcher(sr)
        return st.feed(y, rate).astype(np.float32)
    # Existing executable + stdlib; no Python wrapper dependency required.
    with tempfile.TemporaryDirectory(prefix="are-rb-") as directory:
        source, target = Path(directory) / "in.wav", Path(directory) / "out.wav"
        sf.write(source, y, sr, subtype="FLOAT")
        args = [shutil.which("rubberband"), "-q", "-2", "-t", str(1.0 / rate)]
        args += [item for pair in RB_ARGS.items() for item in pair]
        result = subprocess.run(args + [str(source), str(target)], capture_output=True,
                                timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))
        out, out_sr = sf.read(target, dtype="float32")
        if out_sr != sr or not len(out) or not np.all(np.isfinite(out)):
            raise RuntimeError("Rubber Band returned invalid audio")

    if fix_length:
        n_exp = int(round(len(y) / rate))
        if len(out) > n_exp:
            out = out[:n_exp]
        elif len(out) < n_exp:
            out = np.concatenate([out, np.full(n_exp - len(out), out[-1], dtype=np.float32)])
    return out


# ============================================================
# rubberband-rt: 实时 Rubber Band(持续实例 + 动态 ratio)   —— 2026-08-05 新增
# ------------------------------------------------------------
# 为什么之前认为"实时不能用 Rubber Band"是【绑定方式】的限制, 不是【库】的限制:
#   `pyrubberband` 只是 rubberband 命令行程序的 wrapper —— 每调一次起一个子进程。
#   离线渲染一条轨要调 ~450 次(每拍一次), 慢但能忍; 实时路径当然受不了。
#   但 Rubber Band 库本身原生支持实时模式(OptionProcessRealTime)。用原生绑定
#   `pylibrb`(nanobind, 进程内)即可, 不起进程。
#
# 沙箱实测(60s chiptune, 0.5s 块, ratio 1.00->1.45 连续变化, R2/THREADING_NEVER):
#   启动延迟 1024 samples = 23.2 ms | RTF 0.0131 (76x 余量) | 每块 6.5 ms (块长 500 ms)
#   —— 整条 pipeline 现在 RTF≈0.11, 所以变速这一环换成 RB 后几乎不花钱。
#
# 与"每段独立拉伸"相比的结构性好处:
#   现在(WSOLA/pyrubberband)是把曲子切成 N 段各自独立拉伸, 每个边界都是潜在接缝,
#   靠 crossfade_pair 去补。持续实例只有【一个】相位演化过程, 段边界不再重置相位。
#
# 两个必须知道的限制:
#   ① 实时模式【不能 study()】(无预分析 pass), 音质可能略逊于离线 R2 -> 必须用
#      qa_30_实验与试听/90_旧评估批次/stretch_ab.py 做 A/B 实听, 不要凭本文件的注释下结论。
#   ② Rubber Band 是 GPL v2+ 或商业授权。研究原型/论文没问题; 闭源发布需另购授权。
# ============================================================

# crispness -> Option 的映射(照 rubberband CLI 的表)。
# ⚠️ 只有 5 是与离线定稿(RB_ARGS={"-c":"5"})核对过的; 其余档位是按 CLI 语义best-effort。
def _crispness_options(c):
    if not _HAS_RBRT:
        return 0
    O = _rbrt.Option
    return {
        0: O.TRANSIENTS_SMOOTH | O.PHASE_INDEPENDENT,
        1: O.DETECTOR_SOFT | O.TRANSIENTS_SMOOTH,
        2: O.TRANSIENTS_SMOOTH,
        3: O.TRANSIENTS_MIXED,
        4: O.TRANSIENTS_CRISP,
        5: O.TRANSIENTS_CRISP | O.PHASE_LAMINAR,       # = CLI 默认 = 离线定稿
        6: O.TRANSIENTS_CRISP | O.WINDOW_SHORT,
    }.get(int(c), O.TRANSIENTS_CRISP | O.PHASE_LAMINAR)


class RealtimeStretcher:
    """持续实例的实时变速器。与 time_stretch() 的【无状态每段拉伸】不同, 本类跨段保持
    相位演化, 只改 time_ratio。

    契约与 time_stretch(fix_length=True) 完全一致: feed(src, rate) 返回【恰好】
    round(len(src)/rate) 个样本 —— 这样 realtime_player.Renderer 的段边界/beat 网格
    计算一行都不用改。

    实现要点(不产生漂移):
      · 构造时用 get_preferred_start_pad() 喂静音预热, 并丢掉 get_start_delay() 个输出样本
        -> 消除启动延迟, 之后输入输出对齐。
      · RB 每次吐出的样本数不精确等于请求数(内部按 ~1024 块走), 用 FIFO 吸收抖动,
        每次仍然只弹出 n_exp 个。总时长由 RB 守恒 => 抖动有界、不累积 => 无漂移。
    """

    # FIFO 缓冲垫(样本)。RB 内部按 ~1024 的块吐出, 且 time_ratio 改变时吐出节奏会抖;
    # 若不留垫, feed() 会周期性地要不到足够样本 -> 只能补零 -> 输出里插静音 -> 咔哒。
    # 实测: 不留垫时 10 段里有 5 段 underrun; 留 4096 后归零。
    # 代价 = 一个【固定】延迟 latency_samples(≈93ms @44.1k), 不累积;
    # 调用方(realtime_player.Renderer)必须把它加到 beat_out 位置上, 否则 beat-lock 会差这个常数。
    CUSHION = 4096

    def __init__(self, sr, engine="R2", crispness=5, channels=1, threading=False):
        if not _HAS_RBRT:
            raise RuntimeError("需要 pylibrb: pip install pylibrb")
        O = _rbrt.Option
        eng = O.ENGINE_FINER if str(engine).upper() in ("R3", "FINER") else O.ENGINE_FASTER
        opts = (O.PROCESS_REALTIME | eng | _crispness_options(crispness)
                | (O.THREADING_AUTO if threading else O.THREADING_NEVER))
        self.sr = int(sr)
        self.channels = int(channels)
        self.engine = "R3" if eng == O.ENGINE_FINER else "R2"
        self.crispness = int(crispness)
        self._st = _rbrt.RubberBandStretcher(self.sr, self.channels, opts,
                                             initial_time_ratio=1.0)
        self._fifo = np.zeros(0, dtype=np.float32)
        self._rate = 1.0
        self.start_delay = int(self._st.get_start_delay())
        self.latency_samples = 0      # 缓冲垫带来的固定延迟(见 _prime); 调用方补偿到 beat 上
        self.underruns = 0            # 稳态应恒为 0; >0 = 输出里插过静音, 是必须查的信号
        self._primed = False
        self._prime()

    # -- 内部 --
    def _drain(self):
        a = self._st.retrieve_available()
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 2:
            a = a[0] if a.shape[0] else np.zeros(0, dtype=np.float32)
        if a.size:
            self._fifo = np.concatenate([self._fifo, a])

    def _push(self, x):
        x = np.asarray(x, dtype=np.float32).ravel().reshape(1, -1)
        self._st.process(x, final=False)
        self._drain()

    def _prime(self):
        """两步预热:
        ① 喂 preferred_start_pad 静音并丢掉 start_delay 个输出 -> 消除库本身的启动延迟;
        ② 再攒 CUSHION 个样本【留在 FIFO 里】当缓冲垫 -> 消除 feed() 的周期性 underrun。
        ②带来的固定延迟 = self.latency_samples, 由调用方补偿到 beat 位置上。"""
        pad = int(self._st.get_preferred_start_pad())
        if pad > 0:
            self._push(np.zeros(pad, dtype=np.float32))
        drop, guard = self.start_delay, 0
        while self._fifo.size < drop and guard < 64:
            self._push(np.zeros(1024, dtype=np.float32)); guard += 1
        if drop > 0:
            self._fifo = self._fifo[min(drop, self._fifo.size):]
        guard = 0
        while self._fifo.size < self.CUSHION and guard < 64:
            self._push(np.zeros(1024, dtype=np.float32)); guard += 1
        self.latency_samples = int(self._fifo.size)
        self._primed = True

    # -- 对外 --
    def feed(self, src, rate):
        """喂一段源音频 + 本段的播放速度因子, 返回恰好 round(len(src)/rate) 个样本。
        rate<1 = 变慢(输出更长), 与 time_stretch 语义一致。"""
        src = np.asarray(src, dtype=np.float32).ravel()
        n_exp = int(round(len(src) / float(rate))) if len(src) else 0
        if n_exp <= 0:
            return np.zeros(0, dtype=np.float32)

        if abs(rate - self._rate) > 1e-9:
            self._st.time_ratio = 1.0 / float(rate)   # RB 的 time_ratio = 输出/输入
            self._rate = float(rate)

        self._push(src)
        # 还不够就继续要(RB 内部按块吐), 但不再喂新输入 —— 只 drain。
        guard = 0
        while self._fifo.size < n_exp and guard < 64:
            before = self._fifo.size
            self._drain()
            if self._fifo.size == before:
                break
            guard += 1

        if self._fifo.size < n_exp:                   # 只可能出现在最开头
            self.underruns += 1
            pad = np.zeros(n_exp - self._fifo.size, dtype=np.float32)
            out = np.concatenate([self._fifo, pad])
            self._fifo = np.zeros(0, dtype=np.float32)
            return out.astype(np.float32)

        out = self._fifo[:n_exp].copy()
        self._fifo = self._fifo[n_exp:]
        return out.astype(np.float32)

    def reset(self):
        self._st.reset()
        self._fifo = np.zeros(0, dtype=np.float32)
        self._rate = 1.0
        self._prime()

    def __repr__(self):
        return (f"RealtimeStretcher({self.engine}, crispness={self.crispness}, "
                f"sr={self.sr}, start_delay={self.start_delay}, "
                f"fifo={self._fifo.size}, underruns={self.underruns})")


def make_realtime_stretcher(sr, backend="rubberband-rt", **kw):
    """CLI has no persistent object; explicit realtime must be available."""
    if (backend or "").lower() not in ("rubberband-rt", "rb-rt", "rbrt"):
        resolve_backend(backend)
        return None
    resolve_backend(backend)
    return RealtimeStretcher(sr, **kw)


# ============================================================
# 段边界 crossfade(7/14 修"边界掉坑/鼓包"): 单一真源, demo/实时共用
# ------------------------------------------------------------
# 线性淡化对"不相关"信号 -> 中点功率掉 ~3dB(能听到"吸一口气"的坑);
# 纯 cos/sin 等功率对"强相关"信号 -> 中点鼓 ~3dB。
# 我们的边界两侧是同一段音乐的不同变速版本 -> 相关性介于两者之间且逐样本漂移。
# 对策: 按实测相关系数 r 做"相关性补偿"归一:
#     g_a = (1-w)/sqrt(norm), g_b = w/sqrt(norm),
#     norm = (1-w)^2 + w^2 + 2 r (1-w) w
# r=0 时等价等功率(无掉坑), r=1 时退化为线性(无鼓包) -> 任意相关性下功率恒定。
# ============================================================
def crossfade_pair(tail, head, mode="auto"):
    """把上一段的尾巴与下一段的头(等长)交叉淡化成一段。mode: auto|equal|linear。"""
    fn = len(tail)
    if fn == 0 or len(head) != fn:
        return np.concatenate([tail, head]).astype(np.float32)
    w = np.linspace(0.0, 1.0, fn, dtype=np.float32)
    if mode == "linear":
        ga, gb = 1.0 - w, w
    elif mode == "equal":
        ga, gb = np.cos(w * np.pi / 2), np.sin(w * np.pi / 2)
    else:  # auto: 相关性补偿等功率
        ea = float(np.sum(tail ** 2)); eb = float(np.sum(head ** 2))
        r = float(np.sum(tail * head) / (np.sqrt(ea * eb) + 1e-12))
        # 7/29: 原来把负相关按 0 处理("保守"), 但那会在真的负相关时补偿不足 -> 交叉点掉电平。
        # 相位声码器(librosa)每段的相位是独立重建的, 段与段之间经常就是负相关,
        # 于是每个拼接点都掉一块 —— 这正是 librosa 那几版"第二次循环突然掉下去"的来源。
        # 实测逐秒电平: librosa n_fft=2048 有 -4/-3/-2 dB 的坑, WSOLA 只有 ±1 dB。
        # 现在允许 r 取负并照常补偿; 下限 -0.8 是防止归一分母塌陷把增益顶上天。
        r = min(max(r, -0.8), 1.0)
        ga0, gb0 = 1.0 - w, w
        norm = np.sqrt(ga0 ** 2 + gb0 ** 2 + 2.0 * r * ga0 * gb0) + 1e-12
        ga, gb = ga0 / norm, gb0 / norm
    return (tail * ga + head * gb).astype(np.float32)


if __name__ == "__main__":
    import numpy as _np
    sr = 22050
    t = _np.linspace(0, 1.0, sr, endpoint=False)
    x = _np.sin(2 * _np.pi * 220 * t).astype(_np.float32)
    print("可用后端:", available_backends(), "| 默认解析为:", resolve_backend())
    for r in (0.7, 1.0, 1.3):
        y = time_stretch(x, sr, r)
        print(f"rate={r}: in={len(x)} -> out={len(y)} (期望≈{int(len(x)/r)})")
