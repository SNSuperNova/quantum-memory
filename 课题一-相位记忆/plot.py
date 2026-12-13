"""Plot the measured time series. Uses Microsoft YaHei on Windows."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
with (ROOT / "data" / "accuracy.csv").open(encoding="utf-8") as stream:
    points = {
        (float(r["frequency_sd_fraction"]), float(r["phase_sd_deg_sqrt_cycle"]),
         r["group"], float(r["cycles"])): 100 * float(r["accuracy"])
        for r in csv.DictReader(stream) if r["stage"] == "sweep"
    }
times = sorted({key[-1] for key in points})
colors = {"B": "#006C64", "C": "#C65313", "A": "#4253AF", "D": "#A54482"}
ink, muted, grid = "#152F3D", "#50616D", "#DCE5E8"
scale = 2
canvas = Image.new("RGB", (1560 * scale, 1040 * scale), "white")
draw = ImageDraw.Draw(canvas)


def pos(x, y):
    return round(x * scale), round(y * scale)


def label(x, y, text, size=19, color=ink, bold=False, anchor="lm"):
    font = ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size * scale)
    draw.text(pos(x, y), text, font=font, fill=color, anchor=anchor)


def line(x1, y1, x2, y2, color=grid, width=1):
    draw.line([pos(x1, y1), pos(x2, y2)], fill=color, width=round(width * scale))


def dot(x, y, color):
    draw.ellipse([pos(x - 5, y - 5), pos(x + 5, y + 5)], fill=color, outline="white", width=scale)


def panel(left, top, height, ticks, groups, condition):
    width = 616

    def y(value):
        return top + height * (ticks[-1] - value) / (ticks[-1] - ticks[0])

    for tick in ticks:
        line(left, y(tick), left + width, y(tick))
        label(left - 14, y(tick), f"{tick:g}%", 17, muted, anchor="rm")
    if len(groups) == 2:
        baseline = y(100 / 56)
        for offset in range(0, width, 12):
            line(left + offset, baseline, left + offset + 6, baseline, muted, 1.5)
    for group in groups:
        xy = []
        for index, t in enumerate(times):
            value = points[(*condition, group, t)]
            assert ticks[0] <= value <= ticks[-1]
            x = left + width * index / (len(times) - 1)
            xy.append((x, y(value)))
        draw.line([pos(*p) for p in xy], fill=colors[group], width=3 * scale, joint="curve")
        for x, cy in xy:
            dot(x, cy, colors[group])
    for index, t in enumerate(times):
        x = left + width * index / (len(times) - 1)
        label(x, top + height + 24, f"{t:g}", 17, muted, anchor="mm")


label(56, 56, "暂停后的相位记忆能保持多久？", 39, bold=True)
label(58, 111, "从 8 个单元中认出全部 3 个目标才算命中。每个采样点 20,000 次试验，横轴按采样点等距排列。", 22, muted)
for start, group, text in [
    (58, "B", "B  共同起点暂停  /  A+  有前读数"),
    (526, "C", "C  同步重置"),
    (862, "A", "A  随机起点暂停"),
    (1240, "D", "D  无刺激"),
]:
    line(start, 171, start + 36, 171, colors[group], 4)
    dot(start + 18, 171, colors[group])
    label(start + 49, 171, text, 21, colors[group], True)
line(56, 214, 1504, 214)
for left, title, condition in [
    (124, "固定频率偏差  ·  相对标准差 0.5%", (0.005, 0)),
    (868, "随机相位噪声  ·  每周期增量标准差 6°", (0, 6)),
]:
    label(left, 254, title, 26, bold=True)
    panel(left, 313, 302, [0, 25, 50, 75, 100], "CBAD", condition)
    label(left, 693, "放大 A、D 两组    /    虚线为随机命中率 1.786%", 19, muted)
    panel(left, 737, 150, [1.4, 1.6, 1.8, 2, 2.2], "AD", condition)
    label(left + 308, 951, "写入后的等待周期", 20, anchor="mm")
line(56, 985, 1504, 985)
label(56, 1011, "无偏差、无噪声时，B、C、A+ 在全部采样点均为 100%。B 和 A+ 使用同一批扰动，两条曲线重合。", 19, muted)
canvas.resize((1560, 1040), Image.Resampling.LANCZOS).save(ROOT / "记忆曲线.png")
