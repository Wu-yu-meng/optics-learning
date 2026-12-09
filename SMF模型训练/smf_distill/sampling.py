import numpy as np


def log_uniform(rng, interval):
    return np.exp(rng.uniform(*np.log(interval)))


def random_field(rng, sample_size, sample_stride_fs, settings, kind):
    #所有样本都保留双偏振的复振幅及相对相位，输出单位sqrt(W)。
    time_fs = np.arange(sample_size) * sample_stride_fs
    window_fs = sample_size * sample_stride_fs
    frequencies = np.fft.fftfreq(sample_size, sample_stride_fs)
    bandwidth = log_uniform(rng, settings["bandwidth_thz"]) / 1000.0
    if bandwidth >= 0.4 / sample_stride_fs:
        raise ValueError("随机场带宽过大，需要缩小bandwidth_thz或采样间隔")

    def noise():
        spectrum = rng.normal(size=(2, sample_size)) + 1j * rng.normal(size=(2, sample_size))
        spectrum *= np.exp(-0.5 * (frequencies / bandwidth)**2)[None]
        return np.fft.ifft(spectrum, axis=-1)

    if kind == "noise":
        field = noise()
    elif kind == "cw":
        frequency = rng.integers(-3, 4) / window_fs
        polarization = rng.normal(size=2) + 1j * rng.normal(size=2)
        field = polarization[:, None] * np.exp(2j * np.pi * frequency * time_fs)[None]
        field += noise() * rng.uniform(0.0, 0.2)
    else:
        field = np.zeros((2, sample_size), dtype=np.complex128)
        count = rng.integers(2, 5) if kind == "multipulse" else 1
        for _ in range(count):
            width = log_uniform(rng, settings["pulse_fwhm_fs"])
            if width < 8 * sample_stride_fs or width > window_fs / 4:
                raise ValueError("pulse_fwhm_fs需要至少8个采样点且小于窗口的1/4")
            #使用周期距离，允许脉冲跨边界；不对输入加截断窗。
            relative_time = (time_fs - rng.uniform(0, window_fs) + window_fs / 2) % window_fs - window_fs / 2
            if kind == "sech":
                envelope = 1.0 / np.cosh(np.minimum(1.763 * np.abs(relative_time) / width, 80))
            else:
                envelope = np.exp(-2 * np.log(2) * (relative_time / width)**2)
            chirp = rng.uniform(*settings["chirp"])
            envelope = envelope.astype(np.complex128) * np.exp(1j * chirp * (relative_time / width)**2)
            angle, phase = rng.uniform(0, np.pi / 2), rng.uniform(-np.pi, np.pi)
            polarization = np.array([np.cos(angle), np.sin(angle) * np.exp(1j * phase)])
            field += rng.uniform(0.5, 1.0) * polarization[:, None] * envelope[None]
        #加入弱背景，避免只学习理想孤立高斯脉冲。
        background = noise()
        background /= np.sqrt(np.max(np.sum(abs(background)**2, axis=0)))
        field += rng.uniform(0.0, 0.02) * background
    power = np.sum(abs(field)**2, axis=0)
    field *= np.sqrt(log_uniform(rng, settings["peak_power_w"]) / power.max())
    return np.stack((field[0].real, field[0].imag, field[1].real, field[1].imag)).astype(np.float32)
