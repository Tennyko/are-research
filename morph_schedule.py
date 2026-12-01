"""
ARE - 心率驱动的变形调度器 (HR-driven Morph Scheduler)
================================================================
把一串会抖动、可能不降甚至回升的心率, 变成平滑、单调偏向平静的变形进度 alpha(0..1)。
alpha 再喂给 morph_trajectory.render_morph 决定音乐/音垫/心跳的混合。

【核心理念: 引导, 不是镜子(guide, not mirror)】
系统不是把 alpha 直接等于"心率走到哪", 而是在其基础上留一个小的"领先量(lead)":
音乐比身体略微超前一点点, 用节奏/音色轻轻"邀请"心率跟下来(entrainment, 本项目的前提)。
但领先量有上限 -> 绝不会出现"心率还在100, 音乐却已经全是心跳"的脱节(用户最担心的失败)。

【双时钟】
  1. 进度时钟 = 心率: alpha_hr = (HR_start - HR_ema) / (HR_start - HR_rest), 夹[0,1]
  2. 自然度地板 = 墙上时间: alpha 每秒最多变 SLEW_UP(升)/ SLEW_DOWN(降),
     哪怕心率骤降, 音频也慢到听不出接缝。

【"心率不降怎么办"—— 三种情形都被覆盖】
  A. 一直高(不放松): alpha_hr≈0 -> alpha 停在 ~LEAD(≈0.15), 保持"游戏音乐+一丝柔化",
     绝不硬推成心跳; 到安全上限(SAFETY_CAP_SEC)优雅收尾, 不假装成功。
  B. 抖动/回升: 棘轮(ratchet) —— 升得快、降得极慢, alpha 不镜像心跳的反弹, 不把人重新唤醒。
  C. 持续明显上升(真的更焦虑了): 允许极小的 SLEW_DOWN 让引导缓缓松开, 而不是继续装平静。

【结束条件】alpha≈1 且心率在静息带内稳定持续 HOLD_SEC -> done。用户静息值由 resting_hr 模块给。

用法:
  from morph_schedule import MorphScheduler, build_alpha_from_hr, synth_hr
  python morph_schedule.py --demo     # 画三种心率情形下的 alpha 曲线(进论文/海报)
依赖: numpy (matplotlib 可选)
"""

import argparse
import numpy as np

# ---- 调度旋钮(都可调) ----
LEAD          = 0.15   # 领先量: 音乐最多比心率进度超前这么多(引导强度; 0=纯跟随镜像)
EMA_ALPHA     = 0.20   # 心率EMA平滑: 越小越平滑越迟钝
DEADBAND      = 0.02   # alpha 目标死区: 变化小于此值不动(滤噪)
SLEW_UP_PER_S = 1.0 / 40   # alpha 上行速率上限: 1/40 = 过渡至少~40秒(更从容自然)
SLEW_DOWN_PER_S = 1.0 / 120 # alpha 下行速率上限: 极慢(棘轮), 仅在持续焦虑时松开引导
HOLD_SEC      = 45.0   # 到静息带并稳定持续这么久 -> 判定完成
REST_BAND_BPM = 3.0    # "进入静息带"的容差: HR <= HR_rest + 此值
SAFETY_CAP_SEC = 12 * 60  # 安全上限: 心率始终不降时, 到点优雅收尾, alpha 不硬推


class MorphScheduler:
    """在线调度器: 每来一个心率样本调 step(dt, hr), 返回当前 alpha。
    也用于离线: 对记录逐样本喂进来即可复现同样的 alpha 轨迹。"""
    def __init__(self, hr_start, hr_rest,
                 lead=LEAD, ema_alpha=EMA_ALPHA, deadband=DEADBAND,
                 slew_up=SLEW_UP_PER_S, slew_down=SLEW_DOWN_PER_S,
                 hold_sec=HOLD_SEC, rest_band=REST_BAND_BPM, cap_sec=SAFETY_CAP_SEC):
        assert hr_start > hr_rest, "HR_start 必须高于 HR_rest"
        self.hr_start, self.hr_rest = float(hr_start), float(hr_rest)
        self.lead, self.ema_alpha, self.deadband = lead, ema_alpha, deadband
        self.slew_up, self.slew_down = slew_up, slew_down
        self.hold_sec, self.rest_band, self.cap_sec = hold_sec, rest_band, cap_sec
        self.hr_ema = None
        self.alpha = 0.0
        self.t = 0.0
        self._in_band_since = None
        self.done = False
        self.stop_reason = None

    def step(self, dt, hr_bpm):
        self.t += dt
        if hr_bpm is not None and hr_bpm > 0:
            self.hr_ema = (hr_bpm if self.hr_ema is None
                           else self.ema_alpha * hr_bpm + (1 - self.ema_alpha) * self.hr_ema)
        hr = self.hr_ema if self.hr_ema is not None else self.hr_start

        # ① 进度时钟: 心率在旅程上走到哪
        span = max(self.hr_start - self.hr_rest, 1e-6)
        alpha_hr = np.clip((self.hr_start - hr) / span, 0.0, 1.0)
        # ② 引导: 目标 = 心率进度 + 领先量(但不超过1); 领先量让音乐略微带路
        alpha_target = min(alpha_hr + self.lead, 1.0)

        # ③ 死区 + ④ 棘轮/自然度地板(升快降慢, 且都有每秒速率上限)
        if abs(alpha_target - self.alpha) >= self.deadband:
            if alpha_target > self.alpha:
                self.alpha = min(self.alpha + self.slew_up * dt, alpha_target)
            else:
                self.alpha = max(self.alpha - self.slew_down * dt, alpha_target)
        self.alpha = float(np.clip(self.alpha, 0.0, 1.0))

        # ⑤ 结束条件: 进入静息带并稳定持续 HOLD_SEC, 且 alpha 基本到顶
        in_band = hr <= self.hr_rest + self.rest_band
        if in_band and self.alpha >= 0.97:
            if self._in_band_since is None:
                self._in_band_since = self.t
            elif self.t - self._in_band_since >= self.hold_sec:
                self.done, self.stop_reason = True, "reached_rest"
        else:
            self._in_band_since = None

        # ⑥ 安全上限: 心率始终不降, 到点优雅收尾(不硬推)
        if not self.done and self.t >= self.cap_sec:
            self.done, self.stop_reason = True, "safety_cap"
        return self.alpha


def build_alpha_from_hr(t_arr, hr_arr, hr_start, hr_rest, dt_render=0.5, **kw):
    """离线: 用一段心率记录跑出 alpha 轨迹, 返回:
      alpha_fn(t) : 供 render_morph 用的"时间->alpha"可调用对象
      info        : dict(alpha数组, 时间数组, 结束时间, 结束原因)
    以 dt_render 为步长重采样心率并推进调度器(与在线一致)。"""
    t_arr = np.asarray(t_arr, float); hr_arr = np.asarray(hr_arr, float)
    t_end = float(t_arr[-1])
    grid = np.arange(0.0, t_end + dt_render, dt_render)
    hr_grid = np.interp(grid, t_arr, hr_arr)
    sch = MorphScheduler(hr_start, hr_rest, **kw)
    alphas, done_t = [], None
    for k, tt in enumerate(grid):
        dt = dt_render if k > 0 else 0.0
        a = sch.step(dt, hr_grid[k])
        alphas.append(a)
        if sch.done and done_t is None:
            done_t = tt
    alphas = np.array(alphas)
    tgrid = grid.copy()

    def alpha_fn(t):
        return float(np.interp(t, tgrid, alphas))

    return alpha_fn, {"t": tgrid, "alpha": alphas, "hr": hr_grid,
                      "done_t": done_t, "stop_reason": sch.stop_reason}


# ---------------- 合成心率曲线(demo / 论文配图 / 无被试评估用) ----------------
def synth_hr(kind="responder", hr_start=110, hr_rest=58, dur=420, dt=1.0, seed=0, noise=1.5):
    """造几种典型心率曲线:
      responder    : 指数衰减回落到静息(正常大趋势, 会降)
      non_responder: 高位徘徊几乎不降(用户担心的情形A)
      rebound      : 先降, 中途被打断回升, 再缓降(情形B)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, dt)
    if kind == "responder":
        tau = dur / 3.5
        hr = (hr_rest - 1) + (hr_start - hr_rest + 1) * np.exp(-t / tau)
    elif kind == "non_responder":
        hr = hr_start - 4 * (t / dur) + 2 * np.sin(t / 40)   # 只掉几拍, 基本不降
    elif kind == "rebound":
        tau = dur / 3.5
        hr = hr_rest + (hr_start - hr_rest) * np.exp(-t / tau)
        bump = (t > dur * 0.35) & (t < dur * 0.55)
        hr = hr + np.where(bump, 18 * np.exp(-((t - dur * 0.45) ** 2) / (2 * 25 ** 2)), 0)
    else:
        raise ValueError(kind)
    return t, (hr + rng.normal(0, noise, len(t))).astype(float)


def _demo():
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    kinds = ["responder", "non_responder", "rebound"]
    fig = None
    if plt: fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for i, kind in enumerate(kinds):
        t, hr = synth_hr(kind, dur=720)
        _fn, info = build_alpha_from_hr(t, hr, hr_start=110, hr_rest=58)
        print(f"[{kind:13s}] 结束原因={info['stop_reason']} "
              f"结束时刻={info['done_t']} alpha末值={info['alpha'][-1]:.2f} "
              f"alpha峰值={info['alpha'].max():.2f}")
        if plt:
            ax = axes[i]; ax2 = ax.twinx()
            ax.plot(info["t"] / 60, info["hr"], color="tab:red", lw=1, label="HR (bpm)")
            ax.axhline(58 + 3, color="tab:red", ls=":", lw=.8)
            ax2.plot(info["t"] / 60, info["alpha"], color="tab:blue", lw=2, label="morph α")
            ax2.axhline(0.40, color="gray", ls="--", lw=.6); ax2.axhline(0.60, color="gray", ls="--", lw=.6)
            ax2.set_ylim(-.02, 1.02)
            ax.set_ylabel("HR", color="tab:red"); ax2.set_ylabel("α", color="tab:blue")
            ax.set_title(f"{kind}  (stop: {info['stop_reason']})")
            if info["done_t"] is not None:
                ax.axvline(info["done_t"] / 60, color="green", ls="-", lw=1)
    if plt:
        axes[-1].set_xlabel("time (min)")
        fig.tight_layout(); fig.savefig("morph_alpha_schedule.png", dpi=150)
        print("[done] morph_alpha_schedule.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.parse_args()
    _demo()


if __name__ == "__main__":
    main()
