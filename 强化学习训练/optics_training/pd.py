"""只用当前示波器读数提取观测和保持诊断。峰检测结果不进入训练奖励。"""

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import median_abs_deviation, norm


def pd_statistics(signal):
    """用当前记录估计背景和稳健尺度，量化使 MAD 为零时回退到标准差。"""
    wave = np.asarray(signal, dtype=np.float64).reshape(-1)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("PD 波形为空或包含非有限数值")
    background = float(np.median(wave))
    scale = float(median_abs_deviation(wave, scale="normal")) or float(wave.std())
    return wave, background, scale


def pulse_diagnostics(signal, frame_alpha, min_width_samples):
    """只用于日志、UI 和独立保持验证。按整帧检验水平计算单点的单侧门限。"""
    wave, background, scale = pd_statistics(signal)
    centered = wave - background
    snr = centered / scale if scale else np.zeros_like(centered)
    # Bonferroni 校正给出高斯背景下的名义门限。周期扩展后只统计中间一帧的峰。
    threshold = norm.isf(frame_alpha / wave.size)
    peaks, prop = find_peaks(np.tile(snr, 3), height=threshold, width=min_width_samples)
    selected = np.flatnonzero((peaks >= wave.size) & (peaks < 2 * wave.size))
    foreground = np.zeros(wave.size, dtype=bool)
    for i in selected:
        left = int(np.ceil(prop["left_ips"][i]))
        right = int(np.floor(prop["right_ips"][i]))
        foreground[np.arange(left, right + 1) % wave.size] = True
    return {
        "peak_snr": float(snr.max()),
        "pulse_count": int(selected.size),
        "pulse_candidate": bool(selected.size),
        "mean_width_samples": float(prop["widths"][selected].mean()) if selected.size else 0.0,
        "foreground_area": float(np.maximum(centered[foreground], 0).sum()),
        "foreground_fraction": float(foreground.mean()),
    }
