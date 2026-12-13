"""Render two scientific figures from the archived counts and candidate fits."""
from functools import lru_cache
import math

from PIL import Image, ImageDraw, ImageFont

from common import DATA, ROOT, read

INK, GRID, DIM = "#132E40", "#D5E2E6", "#465F6D"
TEAL, ORANGE, BLUE, RED = "#006F68", "#B45111", "#3459B4", "#AA3669"
COLORS = TEAL, ORANGE, BLUE, RED


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", 2*size)


class Chart:
    def __init__(self, title, subtitle):
        self.image = Image.new("RGB", (3120, 1660), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.text(58, 63, title, 39, bold=True)
        self.text(59, 124, subtitle, 22, DIM)
        self.line(58, 167, 1500, 167)

    def text(self, x, y, value, size=19, color=INK, anchor="lm", bold=False):
        self.draw.text((2*x, 2*y), str(value), font=font(size, bold), fill=color, anchor=anchor)

    def line(self, x, y, u, v, color=GRID, width=1):
        self.draw.line((2*x, 2*y, 2*u, 2*v), fill=color, width=2*width)

    def path(self, pts, color, width=3):
        self.draw.line([(2*x, 2*y) for x,y in pts], fill=color, width=2*width, joint="curve")

    def dot(self, x, y, color, r=7):
        self.draw.ellipse((2*(x-r), 2*(y-r), 2*(x+r), 2*(y+r)), color, "white", 3)

    def export(self, filename, note):
        self.line(58, 736, 1500, 736)
        self.text(59, 779, note, 21, DIM)
        self.image.resize((1560, 830), Image.Resampling.LANCZOS).save(ROOT / filename)


def phase_plot():
    data = read(DATA / "phase_summary.csv")
    xy = [r for r in data if r["basis"] == "XY"]
    zz = [r for r in data if r["basis"] == "ZZ"]
    fig = Chart("相位固定，还是每次都变？",
                "每种测量预算各测试 200 轮固定相位和 200 轮随机相位。每次都重新制备，单个样本只测一次。")
    for left, title, high, ticks in [
        (122, "区分两组的正确率", 100, (0,25,50,75,100)),
        (901, "固定组的相位误差", 30, (0,5,10,15,20,25,30)),
    ]:
        accuracy = high == 100
        fig.text(left-60, 219, title, 27, bold=True)
        for tick in ticks:
            y = 628 - 307 * tick/high
            fig.line(left, y, left+565, y)
            fig.text(left-15, y, f"{tick}%" if accuracy else f"{tick}°", 18, DIM, "rm")
        for i, row in enumerate(xy):
            fig.text(left+i*185, 665, row["budget"], 19, DIM, "mm")
        fig.text(left+278, 706, "每轮总测量次数", 19, INK, "mm")
        series = ([("X、Y 各半", xy, "accuracy", TEAL), ("只测 Z", zz, "accuracy", BLUE)]
                  if accuracy else [("第 90 百分位", xy, "p90_deg", ORANGE),
                                    ("中位数", xy, "median_deg", TEAL)])
        for j, (legend, rows, field, color) in enumerate(series):
            x = left-5+230*j
            fig.line(x, 268, x+33, 268, color, 4)
            fig.text(x+46, 268, legend, 19, color, bold=True)
            points = []
            for i, row in enumerate(rows):
                num = float(row[field])
                y = 628 - 307*num/(1 if accuracy else high)
                points.append((left+i*185, y))
            fig.path(points, color)
            for (x,y), row in zip(points, rows):
                value = float(row[field])
                label = f"{value:.2%}".replace(".00%", "%") if accuracy else f"{value:.2f}°"
                fig.dot(x, y, color)
                dx = 18 if x == left and not accuracy else 0
                fig.text(x+dx, y + (23 if j else -21), label, 18, color, "mm", True)
    fig.export("测量与相位误差.png",
               "64 次测量时，X、Y 组本次样本无误报。按照同一判定阈值计算，随机相位被误判为固定的概率仍为 1.88%。")


def probe_plot():
    selected = [r for r in read(DATA / "probes.csv") if int(r["chosen"])]
    when = float(selected[0]["t"])
    fig = Chart("同一串读数，四种可能的频率",
                "原来每 0.25 秒读一次，四条曲线在所有采样点重合。在两个采样点之间补测一次，预测就分开了。")
    fig.text(59, 219, "前两个采样间隔", 26, bold=True)
    x = lambda t: 121 + 1580*t
    y = lambda v: 465 - 172*v
    for v in (1,.5,0,-.5,-1):
        fig.line(x(0), y(v), x(.5), y(v))
        fig.text(x(0)-18, y(v), f"{v:g}", 18, DIM, "rm")
    for i in range(3):
        at = i/4
        fig.line(x(at), y(1), x(at), y(-1))
        fig.text(x(at), 673, f"{at:g} s", 19, DIM, "mm")
    for top in range(276, 646, 12):
        fig.line(x(when), top, x(when), top+6, DIM, 2)
    fig.text(x(when), 257, f"补测 {when:g} s", 20, INK, "mm", True)
    fig.text(1008, 219, "补测时刻的预测值", 26, bold=True)
    for i, (row, color) in enumerate(zip(selected, COLORS, strict=True)):
        freq, phi = float(row["f"]), float(row["phi"])
        def value(t):
            return math.cos(2*math.pi*freq*t+phi)
        fig.path([(x(j/2000),y(value(j/2000))) for j in range(1001)], color)
        fig.dot(x(when), y(value(when)), color, 8)
        height = 322 + i*76
        fig.line(1010, height, 1050, height, color, 4)
        fig.text(1070, height, f"{freq:g} Hz", 23, color, bold=True)
        fig.text(1490, height, f"{float(row['prediction']):+.5f}", 24, color, "rm", True)
    for i in range(3):
        fig.dot(x(i/4),y(value(i/4)), INK, 9)
    fig.text(1010, 656, f"模拟补测值    {float(selected[0]['observed']):+.5f}", 23, bold=True)
    fig.export("候选频率与补测.png",
               "黑点为原有读数。补测位置从 31 个时刻中选出，使最接近的两项预测也相差约 0.498。")


if __name__ == "__main__":
    phase_plot()
    probe_plot()
