"""Draw the study figure from the saved CSVs using Microsoft YaHei on Windows."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "data" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


precision = read("precision.csv")
drift = read("drift.csv")
times = read("drift_by_time.csv")
scale = 2
im = Image.new("RGB", (1540 * scale, 1010 * scale), "white")
draw = ImageDraw.Draw(im)
ink, muted, grid = "#132E41", "#496477", "#D9E4E8"
teal, orange, blue = "#00756D", "#B44717", "#3B51AE"
models = [("constant", "固定频偏", orange), ("linear", "线性漂移", blue)]


def xy(x, y):
    return round(scale * x), round(scale * y)


def label(x, y, value, size=20, color=ink, bold=False, anchor="lm"):
    font = ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", scale * size)
    draw.text(xy(x, y), str(value), font=font, fill=color, anchor=anchor)


def line(x, y, u, v, color=grid, width=1):
    draw.line([xy(x, y), xy(u, v)], fill=color, width=round(width * scale))


def box(x, y, u, v, color):
    draw.rectangle([xy(x, y), xy(u, v)], fill=color)


label(55, 56, "三个振荡器能区分多少个时刻？", 39, bold=True)
label(57, 114, "周期分别为 3、5、7 秒，每秒读取一次。以第 0 至 104 秒为候选范围，第 105 秒回到起点。", 22, muted)
line(55, 162, 1485, 162)
label(55, 212, "读取精度与可区分地址数", 27, bold=True)
label(55, 259, "三个通道采用相同刻度，频率准确", 20, muted)
label(804, 212, "频率误差与逐秒正确率", 27, bold=True)
label(804, 259, "误差上限 1%   /   每种条件模拟 50,000 条轨迹", 20, muted)

for value in (0, 35, 70, 105):
    y = 585 - value * 2.4
    line(116, y, 712, y)
    label(102, y, value, 18, muted, anchor="rm")
for row in precision:
    q = int(row["levels"])
    if 2 <= q <= 8:
        n = int(row["distinct"])
        x = 160 + (q - 2) * 84
        y = 585 - n * 2.4
        color = teal if n == 105 else "#99B9C4"
        box(x - 26, y, x + 26, 585, color)
        label(x, y - 21, n, 20, ink, True, "mm")
        label(x, 611, q, 19, muted, anchor="mm")
label(412, 654, "每圈刻度数", 20, anchor="mm")

for value in (0, 25, 50, 75, 100):
    y = 585 - value * 2.7
    line(882, y, 1464, y)
    label(866, y, f"{value}%", 18, muted, anchor="rm")
for t in (0, 20, 40, 60, 80, 104):
    label(882 + t * 582 / 104, 611, t, 18, muted, anchor="mm")
for x in range(882, 1464, 12):
    line(x, 328.5, x + 6, 328.5, muted, 1.5)
label(898, 352, "95% 可靠线", 17, muted)
for model, title, color in reversed(models):
    path = [xy(882 + int(row["t"]) * 582 / 104, 585 - float(row["accuracy"]) * 270)
            for row in times if row["model"] == model and float(row["bound"]) == .01]
    assert len(path) == 105
    draw.line(path, fill=color, width=scale * 4, joint="curve")
label(920, 442, "固定频偏", 21, orange, True)
label(1288, 384, "线性漂移", 21, blue, True)
label(1173, 654, "距共同起点的时间（秒）", 20, anchor="mm")

line(55, 700, 1485, 700)
label(55, 746, "从第 0 秒开始，哪些整秒仍达到 95%？", 26, bold=True)
for i, (model, title, color) in enumerate(models):
    row = next(r for r in drift if r["model"] == model and float(r["bound"]) == .01)
    n = int(row["observed_prefix95_n"])
    y = 811 + i * 60
    label(58, y, title, 21, color, True)
    for t in range(105):
        x = 195 + 10 * t
        box(x, y - 12, x + 8, y + 12, color if t < n else "#DEE6EC")
    label(1271, y, f"0 至 {n-1} 秒", 22, color, True)
line(55, 919, 1485, 919)
label(56, 962, "固定频偏从起点就存在。线性漂移从零开始，到第 104 秒才达到各自抽取的终值。下方每格代表一个整秒读数。", 20, muted)
im.resize((1540, 1010), Image.Resampling.LANCZOS).save(ROOT / "时间寻址.png")
