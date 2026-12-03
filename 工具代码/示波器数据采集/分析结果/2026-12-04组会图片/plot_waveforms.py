"""从已保存的 CSV 离线生成组会图片，不连接或启动采集设备。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
from PIL import Image
from scipy.signal import find_peaks


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUT = Path(__file__).resolve().parent
PREVIEW = Path("/home/ray/learning/optics/tmp/组会波形图片检查")
COLOR = "#1768AC"


def setup_style() -> None:
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({
        "font.family": family,
        "font.size": 17,
        "axes.labelsize": 20,
        "axes.titlesize": 21,
        "axes.unicode_minus": False,
        "axes.linewidth": 0.9,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "svg.fonttype": "path",
        "path.simplify": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def representative_center(voltage: np.ndarray, dt: float, label: str) -> tuple[int, str]:
    middle = len(voltage) // 2
    if "噪声" in label:
        return middle, "记录中点"
    scale = float(np.quantile(voltage, 0.999) - np.quantile(voltage, 0.05))
    peaks, _ = find_peaks(voltage, prominence=max(scale * 0.2, 1e-12),
                          distance=max(1, int(round(25e-9 / dt))))
    if len(peaks):
        nearest = int(peaks[np.argmin(np.abs(peaks - middle))])
        if abs(nearest - middle) <= int(round(2e-6 / dt)):
            return nearest, "距记录中点最近的显著正峰"
    return middle, "记录中点"


def estimate_period(time: np.ndarray, voltage: np.ndarray) -> tuple[float, int]:
    dt = float(np.median(np.diff(time)))
    scale = float(np.quantile(voltage, 0.999) - np.quantile(voltage, 0.05))
    peaks, _ = find_peaks(voltage, prominence=max(scale * 0.25, 1e-12),
                          distance=max(1, int(round(30e-9 / dt))))
    spacings = np.diff(time[peaks])
    return (float(np.median(spacings) * 1e9), len(peaks)) if len(spacings) else (float("nan"), len(peaks))


def draw_waveform(time_ns: np.ndarray, voltage_mv: np.ndarray, title: str,
                  window_ns: int, destination: Path) -> tuple[float, float]:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    fig.subplots_adjust(left=0.145, right=0.975, bottom=0.205, top=0.865)
    ax.plot(time_ns, voltage_mv, color=COLOR, linewidth=1.35, solid_capstyle="round")
    ax.set_title(title, pad=14)
    ax.set_xlabel("时间 (ns)", labelpad=10)
    ax.set_ylabel("电压 (mV)", labelpad=10)
    ax.set_xlim(0, window_ns)
    ax.set_xticks(np.linspace(0, window_ns, 7))
    low, high = float(voltage_mv.min()), float(voltage_mv.max())
    padding = max((high - low) * 0.10, 0.04)
    ax.set_ylim(low - padding, high + padding)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, min_n_ticks=4))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(True, color="#D9DFE5", linewidth=0.65, alpha=0.85)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#7A8793")
    ax.tick_params(direction="out", length=4, color="#7A8793", pad=6)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination.with_suffix(".png"), dpi=300)
    fig.savefig(destination.with_suffix(".svg"))
    plt.close(fig)
    return low, high


def contact_sheet(window_ns: int, files: list[Path]) -> None:
    thumb_width, thumb_height = 640, 360
    columns = 3
    rows = (len(files) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_width, rows * thumb_height), "#E8ECF0")
    for index, path in enumerate(files):
        with Image.open(path) as source:
            thumb = source.convert("RGB").resize((thumb_width, thumb_height), Image.LANCZOS)
        sheet.paste(thumb, ((index % columns) * thumb_width, (index // columns) * thumb_height))
    PREVIEW.mkdir(parents=True, exist_ok=True)
    sheet.save(PREVIEW / f"总览_{window_ns}ns.jpg", quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", nargs="+", type=int, default=[330])
    parser.add_argument("--redraw-labels", nargs="+")
    args = parser.parse_args()
    setup_style()
    rows: list[dict] = []
    periods: list[dict] = []
    exported: dict[int, list[Path]] = {}
    groups = sorted(path for path in DATA.glob("*/*") if path.is_dir())
    for group in groups:
        records = sorted(group.glob("waveform_*.csv"))
        if not records:
            continue
        source = records[0]
        metadata = json.loads(source.with_suffix(".json").read_text())
        time, voltage = np.loadtxt(source, delimiter=",", skiprows=1, usecols=(0, 1), unpack=True)
        assert np.isfinite(time).all() and np.isfinite(voltage).all()
        assert len(time) == metadata["sample_count"]
        dt = float(metadata["sample_stride_s"])
        assert np.allclose(np.diff(time), dt, rtol=1e-7, atol=1e-18)
        assert np.isclose(voltage.min(), metadata["voltage_min_v"])
        assert np.isclose(voltage.max(), metadata["voltage_max_v"])
        pump, label = group.parent.name.replace("mw", "mW"), group.name
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        center, selection = representative_center(voltage, dt, label)
        if label in {"锁模", "锁模2", "锁模3"}:
            period, peak_count = estimate_period(time, voltage)
            periods.append({"group": str(group.relative_to(DATA)), "median_peak_spacing_ns": period,
                            "peak_count": peak_count, "record": source.name})
        for window_ns in ([30] if label in {"类正弦", "类正弦波"} else args.windows):
            intervals = int(round(window_ns * 1e-9 / dt))
            start = int(np.clip(center - intervals // 2, 0, len(time) - intervals - 1))
            stop = start + intervals + 1
            x_ns = (time[start:stop] - time[start]) * 1e9
            y_mv = voltage[start:stop] * 1000.0
            destination = OUTPUT / f"{window_ns}ns" / pump / f"{pump}_{label}"
            if args.redraw_labels is None or label in args.redraw_labels:
                low, high = draw_waveform(x_ns, y_mv, f"{pump.replace('mW', ' mW')}  {label}",
                                          window_ns, destination)
            else:
                low, high = float(y_mv.min()), float(y_mv.max())
                assert destination.with_suffix(".png").is_file()
                assert destination.with_suffix(".svg").is_file()
            exported.setdefault(window_ns, []).append(destination.with_suffix(".png"))
            rows.append({
                "pump_mw": int(pump.removesuffix("mW")), "label": label,
                "source_csv": str(source.relative_to(ROOT)), "source_sha256": source_hash,
                "record_selection": "文件名排序后的第一条记录", "crop_center_selection": selection,
                "window_ns": window_ns, "sample_stride_ns": dt * 1e9,
                "start_sample_index_0_based": start, "end_sample_index_inclusive_0_based": stop - 1,
                "sample_count": stop - start, "source_start_time_s": float(time[start]),
                "source_end_time_s": float(time[stop - 1]), "display_start_time_ns": 0,
                "display_end_time_ns": float(x_ns[-1]), "voltage_min_mv": low, "voltage_max_mv": high,
                "png": str(destination.with_suffix(".png").relative_to(OUTPUT)),
                "svg": str(destination.with_suffix(".svg").relative_to(OUTPUT)),
            })
        assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
        print(f"已处理 {pump}/{label}：{source.name}", flush=True)
    with (OUTPUT / "图片来源与截取区间.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "周期核对.json").write_text(json.dumps(periods, ensure_ascii=False, indent=2), encoding="utf-8")
    note = """# 波形图片

每组使用文件名排序后的第一条 CSV，共 19 组。PNG 为 2400×1350 像素，SVG 为矢量版本。

- `330ns/`：除两组类正弦数据外，其余 17 组显示 330 ns，约 1651 个原始采样点；标记为锁模的记录约覆盖三个 108.7 ns 周期。
- `30ns/`：150 mW 的“类正弦”和 200 mW 的“类正弦波”缩短至 30 ns，约 151 个原始采样点，便于观察振荡细节。
- 噪声组以记录中点为截取中心，其他组优先以距记录中点最近的显著正峰为中心。
- 横轴仅平移为截取起点 0 ns；纵轴从 V 换算为 mV。保留原始采样点，不平滑、不插值、不降采样、不去基线、不做幅度归一化。
- 标签沿用数据目录的人工名称，不新增物理状态判定。短窗口不展示微秒尺度的包络和长时间状态切换。
- 每张图只有分组名称、时间/电压坐标、单位与淡网格；单条曲线不加重复图例。
- `图片来源与截取区间.csv` 记录原始文件、哈希值和准确截取区间，可追溯和复现。

原始 CSV、采集程序和仿真程序未修改。本次仅离线读取已保存的数据。
"""
    (OUTPUT / "图片说明.md").write_text(note, encoding="utf-8")
    for window, files in exported.items():
        contact_sheet(window, files)
        for file in files:
            with Image.open(file) as image:
                assert image.size == (2400, 1350)
    archive = OUTPUT / "组会波形图片.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for row in rows:
            for extension in ("png", "svg"):
                file = OUTPUT / row[extension]
                bundle.write(file, file.relative_to(OUTPUT))
        for name in ("图片说明.md", "图片来源与截取区间.csv", "周期核对.json"):
            bundle.write(OUTPUT / name, name)
    print(json.dumps({"groups": len(groups), "windows_ns": sorted(exported),
                      "png_count": len(rows), "svg_count": len(rows), "period_checks": periods,
                      "archive": str(archive)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
