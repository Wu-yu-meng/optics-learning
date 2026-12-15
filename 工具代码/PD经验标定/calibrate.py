#!/usr/bin/env python3
"""从本地CSV标定无量纲脉冲模板和连续噪声库，不连接实验设备。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks, welch
from scipy.stats import ks_2samp, wasserstein_distance


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_group(directory, name, fraction, rng):
    paths = sorted((directory / name).glob("waveform_*.csv"))
    validation_indices = set(rng.permutation(len(paths))[:int(np.ceil(len(paths) * fraction))].tolist())
    records = []
    for index, path in enumerate(paths):
        values = np.genfromtxt(path, delimiter=",", names=True)["voltage_v"]
        records.append({"name": path.name, "path": path, "values": values,
                        "split": "validation" if index in validation_indices else "calibration",
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    print(f"[Data] {name}: calibration={len(paths) - len(validation_indices)}, validation={len(validation_indices)}", flush=True)
    return records


def half_height_width(values, peak, baseline):
    level = baseline + (values[peak] - baseline) * 0.5
    left, right = int(peak), int(peak)
    while left > 0 and values[left] > level:
        left -= 1
    while right < len(values) - 1 and values[right] > level:
        right += 1
    first = left + (level - values[left]) / (values[left + 1] - values[left])
    last = right - 1 + (level - values[right - 1]) / (values[right] - values[right - 1])
    return last - first


def pulse_features(record, threshold):
    values = record["values"]
    baseline = float(np.median(values))
    height = float(np.quantile(values, 0.999) - baseline)
    peaks, _ = find_peaks(values, height=baseline + threshold * height, prominence=threshold * height)
    widths = np.array([half_height_width(values, peak, baseline) for peak in peaks])
    #基线区域只排除脉冲附近，保留连续背景，不按电压高低筛选噪声。
    indices = np.arange(len(values))
    insertion = np.searchsorted(peaks, indices)
    distance = np.minimum(np.abs(indices - peaks[np.minimum(insertion, len(peaks) - 1)]),
                          np.abs(indices - peaks[np.maximum(insertion - 1, 0)]))
    mask = distance > 10.0 * np.median(widths)
    baseline = float(np.median(values[mask]))
    centers, heights = [], []
    for peak in peaks:
        curvature = values[peak - 1] - 2.0 * values[peak] + values[peak + 1]
        shift = np.clip(0.5 * (values[peak - 1] - values[peak + 1]) / curvature, -0.5, 0.5) if curvature else 0.0
        centers.append(peak + shift)
        heights.append(values[peak] - baseline - 0.25 * (values[peak - 1] - values[peak + 1]) * shift)
    record.update(peaks=peaks, centers=np.array(centers), heights=np.array(heights), widths=widths,
                  baseline=baseline, baseline_mask=mask)


def extract_profiles(record, offsets, reference_amplitude):
    values = record["values"]
    profiles, heights, centers = [], [], []
    for center, height in zip(record["centers"], record["heights"]):
        first = int(np.floor(center + offsets[0])) - 3
        last = int(np.ceil(center + offsets[-1])) + 4
        if first < 0 or last > len(values):
            continue
        interpolator = CubicSpline(np.arange(first, last), values[first:last] - record["baseline"])
        profiles.append(interpolator(center + offsets) / height)
        heights.append(height / reference_amplitude)
        centers.append(center)
    return np.asarray(profiles), np.asarray(heights), np.asarray(centers)


def autocorrelation(values, lags):
    centered = np.asarray(values) - np.mean(values)
    size = len(centered)
    fft_size = 1 << (2 * size - 1).bit_length()
    spectrum = np.fft.rfft(centered, fft_size)
    correlation = np.fft.irfft(spectrum * spectrum.conj(), fft_size)[:lags + 1]
    correlation /= np.arange(size, size - lags - 1, -1)
    return correlation / correlation[0]


def noise_statistics(records, amplitude_reference, sample_step, config):
    arrays = [(record["values"] - record["values"].mean()) / amplitude_reference for record in records]
    values = np.concatenate(arrays)
    acf = np.mean([autocorrelation(array, config["autocorrelation_lags"]) for array in arrays], axis=0)
    spectra = [welch(array, fs=1.0 / sample_step, nperseg=config["psd_segment_samples"]) for array in arrays]
    return {"values": values, "acf": acf, "frequency": spectra[0][0],
            "psd": np.mean([item[1] for item in spectra], axis=0),
            "rms": float(np.std(values)),
            "skewness": float(np.mean((values / np.std(values)) ** 3)),
            "excess_kurtosis": float(np.mean((values / np.std(values)) ** 4) - 3.0)}


def sample_noise(bank, count, block_size, rng):
    output = np.empty(count)
    for first in range(0, count, block_size):
        source = bank[int(rng.integers(len(bank)))]
        length = min(block_size, count - first)
        begin = int(rng.integers(len(source) - length + 1))
        output[first:first + length] = source[begin:begin + length]
    return output


def sample_sequence(sequences, count, rng):
    #幅度序列整段使用，保留实际观察到的慢变化，不把每个脉冲独立打乱。
    source = sequences[int(rng.integers(len(sequences)))]
    begin = int(rng.integers(len(source)))
    return source[(begin + np.arange(count)) % len(source)]


def calibrate_noise_gain(values, target_rms, quantum, quantize):
    if not quantize:
        return target_rms / np.sqrt(np.mean(values ** 2))
    #量化后的RMS是阶梯函数，取最接近标定目标的一侧，不假定连续倍率仍然成立。
    low, high = 0.0, 4.0 * target_rms / np.sqrt(np.mean(values ** 2))
    for _ in range(35):
        gain = 0.5 * (low + high)
        rms = np.sqrt(np.mean((np.round(values * gain / quantum) * quantum) ** 2))
        if rms < target_rms:
            low = gain
        else:
            high = gain
    return min([low, high], key=lambda gain: abs(np.sqrt(np.mean((np.round(values * gain / quantum) * quantum) ** 2)) - target_rms))


def synthesize(count, template, offsets, period, amplitudes, timing_residuals, bank, noise_gain, quantum, config, rng):
    event_count = int(count / period) + 2
    heights = sample_sequence(amplitudes, event_count, rng)
    positions = sample_sequence(timing_residuals, event_count, rng)
    centers = 0.25 * period + np.arange(event_count) * period + positions
    interpolator = CubicSpline(offsets, template)
    signal = np.zeros(count)
    for center, height in zip(centers, heights):
        first = max(0, int(np.ceil(center + offsets[0])))
        last = min(count, int(np.floor(center + offsets[-1])) + 1)
        samples = np.arange(first, last)
        signal[first:last] += height * interpolator(samples - center)
    background = noise_gain * sample_noise(bank, count, config["noise_block_samples"], rng)
    output = signal + background
    if config["quantize_generated_voltage"]:
        output = np.round(output / quantum) * quantum
    return output, signal, background, centers


def summarize_pulses(records, amplitude_reference):
    heights = np.concatenate([(record["values"][record["peaks"]] - record["baseline"]) / amplitude_reference for record in records])
    baseline = np.concatenate([(record["values"][record["baseline_mask"]] - record["baseline"]) / amplitude_reference for record in records])
    return {"record_count": len(records), "pulse_count": int(len(heights)), "mean_peak_height": float(heights.mean()),
            "peak_height_cv": float(heights.std() / heights.mean()), "baseline_rms": float(np.sqrt(np.mean(baseline ** 2)))}


def save_plots(output, pulse_records, validation_profiles, template, coordinate, noise_groups, examples,
               reference_amplitude, width_reference, config):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    low, high = np.quantile(validation_profiles, [0.1, 0.9], axis=0)
    axes[0].fill_between(coordinate, low, high, color="#2676ac", alpha=0.18, label="Held-out pulses: 10-90%")
    axes[0].plot(coordinate, validation_profiles.mean(axis=0), label="Held-out mean", color="#2676ac")
    axes[0].plot(coordinate, template, "--", label="Calibrated template", color="#dd7626")
    axes[0].set(xlim=(-2, 6), xlabel="Offset / reference FWHM", ylabel="Normalized pulse shape", title="Pulse shape: record-level holdout")
    axes[0].legend(fontsize=7)
    for name, item in noise_groups.items():
        axes[1].plot(np.arange(len(item["validation_stats"]["acf"])), item["validation_stats"]["acf"], label=f'{item["label"]}: held-out')
        axes[1].plot(np.arange(len(item["generated_stats"]["acf"])), item["generated_stats"]["acf"], "--", label=f'{item["label"]}: bootstrap')
    axes[1].set(xlabel="Lag in samples", ylabel="Autocorrelation", title="Noise temporal correlation")
    axes[1].legend(fontsize=7)
    for name, item in noise_groups.items():
        stats = item["validation_stats"]
        axes[2].semilogy(stats["frequency"][1:], stats["psd"][1:], label=f'{item["label"]}: held-out')
        stats = item["generated_stats"]
        axes[2].semilogy(stats["frequency"][1:], stats["psd"][1:], "--", label=f'{item["label"]}: bootstrap')
    axes[2].set(xlabel="Cycles / reference FWHM", ylabel="Dimensionless PSD", title="Noise spectra")
    axes[2].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.savefig(output / "标定验证.png", dpi=180)
    figure.savefig(output / "标定验证.svg")
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(12, 6.3), constrained_layout=True)
    real = next(record for record in pulse_records if record["split"] == "validation")
    center = real["centers"][1]
    period = float(np.median(np.diff(real["centers"])))
    begin = int(center - period * 0.25)
    count = int(period * 3.0)
    values = (real["values"][begin:begin + count] - real["baseline"]) / reference_amplitude
    axes[0, 0].plot(np.arange(len(values)) / period, values, color="#2676ac", lw=0.8)
    axes[0, 0].set(title="Held-out measured trace", xlabel="Position / reference period", ylabel="Normalized voltage")
    for row, (name, item) in enumerate(noise_groups.items()):
        generated, signal, background, centers = examples[name]
        axes[1, row].plot(np.arange(count) / period, generated[:count], color="#dd7626", lw=0.8)
        axes[1, row].set(title=f'Generated trace: {item["label"]}', xlabel="Position / reference period", ylabel="Normalized voltage")
    record = next(record for record in pulse_records if record["split"] == "validation")
    heights = (record["values"][record["peaks"]] - record["baseline"]) / reference_amplitude
    axes[0, 1].plot(heights, color="#2676ac", lw=0.8, label="Held-out measured")
    for name, item in noise_groups.items():
        generated = examples[name][0]
        features = {"values": generated}
        pulse_features(features, config["peak_threshold_fraction"])
        generated_heights = generated[features["peaks"]] - features["baseline"]
        axes[0, 1].plot(generated_heights, lw=0.7, alpha=0.7, label=f'{item["label"]}: generated')
    axes[0, 1].set(title="Peak sequences (unpaired realizations)", xlabel="Pulse index", ylabel="Normalized peak height")
    axes[0, 1].legend(fontsize=7)
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.savefig(output / "波形生成对比.png", dpi=180)
    figure.savefig(output / "波形生成对比.svg")
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(11, 6.0), constrained_layout=True)
    for row, (name, item) in enumerate(noise_groups.items()):
        bins = item["distribution_edges"]
        centers = 0.5 * (bins[:-1] + bins[1:])
        real = item["validation_mass"]
        generated = item["bootstrap_mass"]
        axes[row, 0].step(centers, real, where="mid", label="Held-out", color="#2676ac")
        axes[row, 0].step(centers, generated, where="mid", label="Bootstrap", color="#dd7626", linestyle="--")
        axes[row, 0].set(title=f'{item["label"]}: amplitude distribution', xlabel="Normalized fluctuation", ylabel="Probability per bin")
        axes[row, 1].step(bins[1:], np.cumsum(real), where="post", label="Held-out", color="#2676ac")
        axes[row, 1].step(bins[1:], np.cumsum(generated), where="post", label="Bootstrap", color="#dd7626", linestyle="--")
        axes[row, 1].set(title="CDF on shared quantization-width bins", xlabel="Normalized fluctuation", ylabel="Cumulative probability")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.savefig(output / "噪声分布验证.png", dpi=180)
    figure.savefig(output / "噪声分布验证.svg")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    arguments = parser.parse_args()
    config_path = arguments.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    directory = (config_path.parent / config["data_directory"]).resolve()
    output = (config_path.parent / config["output_directory"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["random_seed"])
    pulse_records = load_group(directory, config["pulse_group"], config["validation_fraction"], rng)
    noise_records = {name: load_group(directory, name, config["validation_fraction"], rng) for name in config["noise_groups"]}
    for record in pulse_records:
        pulse_features(record, config["peak_threshold_fraction"])
    calibration = [record for record in pulse_records if record["split"] == "calibration"]
    validation = [record for record in pulse_records if record["split"] == "validation"]
    amplitude_reference = float(np.median(np.concatenate([record["heights"] for record in calibration])))
    width_reference = float(np.median(np.concatenate([record["widths"] for record in calibration])))
    before = int(np.ceil(config["template_before_fwhm"] * width_reference))
    after = int(np.ceil(config["template_after_fwhm"] * width_reference))
    offsets = np.arange(-before, after + 1, dtype=float)
    coordinate = offsets / width_reference
    profiles = []
    for record in pulse_records:
        record["profiles"], record["profile_heights"], record["profile_centers"] = extract_profiles(record, offsets, amplitude_reference)
        if record["split"] == "calibration":
            profiles.extend(record["profiles"])
    template = np.mean(profiles, axis=0)
    #模板边缘收回基线，保留内部的负向下冲及回弹。
    edge_count = max(2, int(len(template) * config["edge_taper_fraction"]))
    template -= np.mean(np.r_[template[:edge_count], template[-edge_count:]])
    taper = np.ones(len(template))
    taper[:edge_count] = np.sin(np.linspace(0.0, np.pi / 2, edge_count)) ** 2
    taper[-edge_count:] = taper[:edge_count][::-1]
    template *= taper
    template /= template.max()
    shape_interpolator = CubicSpline(offsets, template)

    #在原始采样点上拟合幅度；均值模板和标准化基准只使用标定记录。
    amplitude_sequences, residual_sequences, periods, pulse_rows = [], [], [], []
    for record in pulse_records:
        fitted = []
        centers = record["profile_centers"]
        trend = np.polyfit(np.arange(len(centers)), centers, 1)
        residuals = centers - np.polyval(trend, np.arange(len(centers)))
        for index, center in enumerate(centers):
            native = np.arange(int(np.ceil(center + offsets[0])), int(np.floor(center + offsets[-1])) + 1)
            response = shape_interpolator(native - center)
            measured = (record["values"][native] - record["baseline"]) / amplitude_reference
            amplitude = float(np.dot(response, measured) / np.dot(response, response))
            fitted.append(amplitude)
            pulse_rows.append([record["name"], record["split"], index, center / width_reference,
                               record["profile_heights"][index], amplitude, residuals[index] / width_reference])
        if record["split"] == "calibration":
            amplitude_sequences.append(np.asarray(fitted))
            residual_sequences.append(residuals)
            periods.append(float(trend[0]))
    period = float(np.median(periods))
    calibration_summary = summarize_pulses(calibration, amplitude_reference)
    validation_summary = summarize_pulses(validation, amplitude_reference)
    #记录实际可见电压级差，而不是把传输字长当作有效ADC分辨率。
    quanta = [np.median(np.diff(np.unique(np.round(record["values"], 12)))) for record in calibration]
    quantum = float(np.median(quanta) / amplitude_reference)
    validation_profiles = np.concatenate([record["profiles"] for record in validation])
    heldout_mean = validation_profiles.mean(axis=0)
    heldout_mean /= heldout_mean.max()
    shape_error = float(np.linalg.norm(template - heldout_mean) / np.linalg.norm(heldout_mean))
    noise_groups, examples, metrics = {}, {}, {}
    for group_index, (name, records) in enumerate(noise_records.items(), 1):
        train = [record for record in records if record["split"] == "calibration"]
        test = [record for record in records if record["split"] == "validation"]
        bank = [(record["values"] - record["values"].mean()) / amplitude_reference for record in train]
        label = f"Noise {group_index}"
        archive = {f"record_{index:03d}": values.astype(np.float32) for index, values in enumerate(bank)}
        np.savez_compressed(output / f"noise_bank_{group_index}.npz", **archive)
        #运行时读取同一批无量纲数据，使用带元信息的小端float32文件，无需C++解析NPZ。
        np.concatenate(bank).astype("<f4").tofile(output / f"noise_bank_{group_index}.f32")
        train_stats = noise_statistics(train, amplitude_reference, 1.0 / width_reference, config)
        test_stats = noise_statistics(test, amplitude_reference, 1.0 / width_reference, config)
        bootstrap_records = [{"values": sample_noise(bank, len(record["values"]), config["noise_block_samples"], rng)} for record in test]
        generated_stats = noise_statistics(bootstrap_records, 1.0, 1.0 / width_reference, config)
        gain = calibrate_noise_gain(np.concatenate(bank), calibration_summary["baseline_rms"], quantum,
                                    config["quantize_generated_voltage"])
        maximum = float(max(np.max(np.abs(test_stats["values"])), np.max(np.abs(generated_stats["values"]))))
        bins = (np.arange(-int(np.ceil(maximum / quantum)) - 1, int(np.ceil(maximum / quantum)) + 2) + 0.5) * quantum
        real_mass = np.histogram(test_stats["values"], bins=bins)[0] / len(test_stats["values"])
        bootstrap_mass = np.histogram(generated_stats["values"], bins=bins)[0] / len(generated_stats["values"])
        item = {"label": label, "calibration_stats": train_stats, "validation_stats": test_stats,
                "generated_stats": generated_stats, "noise_gain": gain, "distribution_edges": bins,
                "validation_mass": real_mass, "bootstrap_mass": bootstrap_mass}
        noise_groups[name] = item
        example = synthesize(len(validation[0]["values"]), template, offsets, period, amplitude_sequences,
                             residual_sequences, bank, gain, quantum, config, rng)
        examples[name] = example
        synthesized = []
        for record in validation:
            values = synthesize(len(record["values"]), template, offsets, period, amplitude_sequences,
                                residual_sequences, bank, gain, quantum, config, rng)[0]
            generated_record = {"values": values}
            pulse_features(generated_record, config["peak_threshold_fraction"])
            synthesized.append(generated_record)
        noise_metric = {"calibration_records": len(train), "validation_records": len(test),
                        "calibration_rms": train_stats["rms"], "validation_rms": test_stats["rms"],
                        "bootstrap_rms": generated_stats["rms"], "noise_gain_for_pulse_generation": gain,
                        "validation_lag1": float(test_stats["acf"][1]), "bootstrap_lag1": float(generated_stats["acf"][1]),
                        "acf_rmse": float(np.sqrt(np.mean((test_stats["acf"][1:] - generated_stats["acf"][1:]) ** 2))),
                        "wasserstein_over_validation_std": float(wasserstein_distance(test_stats["values"], generated_stats["values"]) / test_stats["rms"]),
                        "ks_distance": float(ks_2samp(test_stats["values"][::10], generated_stats["values"][::10], mode="asymp").statistic),
                        "shared_bin_cdf_distance": float(np.max(np.abs(np.cumsum(real_mass) - np.cumsum(bootstrap_mass)))),
                        "shared_bin_total_variation": float(0.5 * np.abs(real_mass - bootstrap_mass).sum()),
                        "psd_log_rmse_db": float(np.sqrt(np.mean((10 * np.log10(test_stats["psd"][1:] / generated_stats["psd"][1:])) ** 2))),
                        "generated_pulses": summarize_pulses(synthesized, 1.0)}
        metrics[name] = noise_metric
        np.savetxt(output / f"noise_validation_{group_index}.csv",
                   np.column_stack([np.arange(config["autocorrelation_lags"] + 1), test_stats["acf"], generated_stats["acf"]]),
                   delimiter=",", header="lag_samples,heldout_acf,bootstrap_acf", comments="")
        print(f"[Validate] {name}: RMS ratio={generated_stats['rms'] / test_stats['rms']:.4f}, ACF RMSE={noise_metric['acf_rmse']:.4g}", flush=True)

    np.savetxt(output / "pulse_template.csv", np.column_stack([coordinate, template, template / template.sum(), heldout_mean]),
               delimiter=",", header="coordinate,unit_peak_template,unit_sum_fir,heldout_mean_shape", comments="")
    with (output / "pulse_parameters.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record", "split", "pulse_index", "center_coordinate", "measured_height", "fitted_height", "position_residual"])
        writer.writerows(pulse_rows)
    sequences = {f"amplitude_{index:03d}": values for index, values in enumerate(amplitude_sequences)}
    sequences.update({f"position_{index:03d}": values / width_reference for index, values in enumerate(residual_sequences)})
    np.savez_compressed(output / "pulse_sequences.npz", **sequences)
    model = {"schema_version": 1, "model_type": "dimensionless_empirical_observation",
             "coordinate_origin": "observed_voltage_peak", "coordinate_step": 1.0 / width_reference,
             "reference_period": period / width_reference, "template_peak_index": before,
             "template_unit_peak": template.tolist(), "fir_unit_dc": (template / template.sum()).tolist(),
             "quantization_step": quantum, "absolute_optical_gain_calibrated": False,
             "noise_banks": [{"group": name, "file": f"noise_bank_{index}.npz",
                              "runtime_file": f"noise_bank_{index}.f32", "runtime_dtype": "float32_le",
                              "record_lengths": [len(record["values"]) for record in noise_records[name] if record["split"] == "calibration"],
                              "records": [record["name"] for record in noise_records[name] if record["split"] == "calibration"],
                              "gain_for_pulse_generation": noise_groups[name]["noise_gain"]}
                             for index, name in enumerate(noise_records, 1)],
             "pulse_sequences": "pulse_sequences.npz", "sample_model": "unit-height pulse events + continuous block noise + optional quantization",
             "notes": ["经验响应包含光源、PD、电缆和示波器；未分离本征PD响应。", "负坐标表示电压峰前的模板部分，不是已标定的绝对传播延迟。",
                       "fir_unit_dc需在相同观测网格上使用；不能直接当作5fs光场网格的卷积核。", "幅度与位置序列含测量误差，不能直接解释为纯激光RIN或时序抖动。"]}
    save_json(output / "model.json", model)
    save_json(output / "metrics.json", {"mean_shape_relative_l2": shape_error, "calibration_pulses": calibration_summary,
                                       "heldout_pulses": validation_summary, "noise_validation": metrics})
    manifest = {"config": config, "normalization_reference": {"amplitude_reference_v": amplitude_reference,
                "width_reference_samples": width_reference, "meaning": "仅此处保留还原单位所需的参考量；所有模型数组和生成数据均为无量纲。"},
                "groups": {config["pulse_group"]: pulse_records, **noise_records}}
    manifest["groups"] = {name: [{"file": str(record["path"].relative_to(directory)), "split": record["split"],
                                "sha256": record["sha256"], "samples": len(record["values"])} for record in records]
                          for name, records in manifest["groups"].items()}
    save_json(output / "manifest.json", manifest)
    count = int(period * 3)
    real = validation[0]
    begin = int(real["centers"][1] - period * 0.25)
    measured = (real["values"][begin:begin + count] - real["baseline"]) / amplitude_reference
    arrays = [np.arange(count) / width_reference, measured]
    arrays.extend(examples[name][0][:count] for name in noise_records)
    np.savetxt(output / "waveform_examples.csv", np.column_stack(arrays), delimiter=",",
               header="coordinate,heldout_measured,generated_noise_1,generated_noise_2", comments="")
    save_plots(output, pulse_records, validation_profiles, template, coordinate, noise_groups, examples,
               amplitude_reference, width_reference, config)
    write_report(output, model, shape_error, calibration_summary, validation_summary, metrics)
    print(f"[Template] coefficients={len(template)}, held-out mean shape relative L2={shape_error:.5f}", flush=True)
    print(f"[Saved] {output}", flush=True)


def write_report(output, model, shape_error, calibration_summary, validation_summary, metrics):
    lines = ["# 无量纲经验测量模型标定报告", "", "## 数据与划分", "",
             "输入：200mw/锁模3、噪声、噪声2。整条CSV记录划分标定/验证集，验证记录不进入模板、噪声库、幅度序列或归一化参数估计。具体文件和SHA-256见manifest.json。", "",
             f"锁模3：{calibration_summary['record_count']}条标定记录、{validation_summary['record_count']}条留出记录。各噪声库的划分见metrics.json。主模型、噪声库、脉冲序列、示例CSV和统计均使用无量纲数据。manifest.json单独保留幅度参考值及宽度的采样点数用于复现。", "",
             "## 标定结果", "", f"- 模板系数：{len(model['template_unit_peak'])}个；包含峰前波形和峰后下冲/回弹，内部负值保留。",
             f"- 留出记录的平均形状相对L2误差：{shape_error:.6f}。这里先独立对齐、归一化留出脉冲，仅评估平均形状，不是完整波形的预测误差。",
             f"- 留出脉冲数量：{validation_summary['pulse_count']}；标定脉冲数量：{calibration_summary['pulse_count']}。",
             f"- 留出记录基线RMS：{validation_summary['baseline_rms']:.6f}；原始采样峰高变异系数：{validation_summary['peak_height_cv']:.6f}。", "",
             "| 噪声库 | 留出RMS | 生成RMS | 留出/生成lag-1相关系数 | ACF RMSE | PSD差异RMS(dB) |", "| --- | ---: | ---: | --- | ---: | ---: |"]
    for name, item in metrics.items():
        lines.append(f"| {name} | {item['validation_rms']:.6f} | {item['bootstrap_rms']:.6f} | {item['validation_lag1']:.4f} / {item['bootstrap_lag1']:.4f} | {item['acf_rmse']:.5f} | {item['psd_log_rmse_db']:.3f} |")
    lines.extend(["", "以上噪声指标比较原始噪声库的连续片段抽样与留出噪声记录，未乘锁模背景的强度倍率。两类背景不保证具有相同统计，生成锁模示例时会分别匹配目标强度。", "",
                  "| 生成模式 | 目标基线RMS（仅标定集） | 留出锁模基线RMS | 最终生成基线RMS | 留出/生成峰高CV |",
                  "| --- | ---: | ---: | ---: | --- |"])
    for name, item in metrics.items():
        generated = item["generated_pulses"]
        lines.append(f"| {name} | {calibration_summary['baseline_rms']:.6f} | {validation_summary['baseline_rms']:.6f} | {generated['baseline_rms']:.6f} | {validation_summary['peak_height_cv']:.4f} / {generated['peak_height_cv']:.4f} |")
    lines.extend(["", "两类噪声分别验证，未把背景状态认定为纯PD电子噪声。生成噪声来自标定记录的连续片段，默认4096点为一块；块连接会影响超过块长度的相关性。RMS匹配增益仅根据锁模标定记录的基线估计。噪声直方图距离和生成脉冲统计见metrics.json。", "",
                  "原始KS距离也予以保留。噪声均值扣除后，离散电压级会发生微小平移，原始KS对这种平移很敏感；另提供共同量化宽度分箱下的CDF距离与总变差，不能把两种指标混用。分箱宽度由标定集推断；支持范围覆盖两组待比较数据，仅用于评估。", "",
                  "## 图像", "", "![模板和噪声验证](标定验证.png)", "", "![噪声分布验证](噪声分布验证.png)", "", "![独立生成波形](波形生成对比.png)", "",
                  "## 解释与限制", "", "- 此结果是经验脉冲观测模型，不是DET01CFC/M本征冲激响应，也不是阶跃响应。当前没有已知输入光脉冲或独立示波器校准。",
                  "- 模板使用三次插值对齐，保留原生采样点的间距；插值不代表新增测量分辨率。模板边缘做平滑归零，不裁掉内部负向结构。",
                  "- 模板峰值归一化用于脉冲事件生成；同时导出单位系数和FIR供后续观测网格卷积使用。绝对光功率到电压增益尚未标定。",
                  "- 生成波形的幅度序列、位置残差和噪声全部来自标定集，与留出记录不逐点配对。位置残差包含采样、拟合和触发误差，不等同于真实激光时序抖动。",
                  "- 只按标定集推断的周期生成脉冲列；这不验证激光器动力学、调Q产生或EPC动作的效果。",
                  "- 主图的波形对比用于检查统计和形状；不要求独立随机噪声的每个采样点都与实测一致。",
                  "- 现有腔仿真代码、PD运行配置及原始CSV均未被本工具修改。"])
    (output / "标定报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
