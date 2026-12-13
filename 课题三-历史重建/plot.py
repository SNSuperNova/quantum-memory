"""Scientific figures for the history reconstruction experiments."""
import csv
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from retrieval import OFFSETS, RADII

ROOT = Path(__file__).resolve().parent
INK, DIM, RULE = "#162E3C", "#465F6D", "#D9E3E6"
TEAL, RUST = "#006F66", "#B54818"
WIDTH = 1600


def table(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8") as source:
        return [r for r in csv.DictReader(source) if r.get("bank", "rounds") == "rounds"]


@lru_cache(None)
def font(size, strong):
    return ImageFont.truetype("msyhbd.ttc" if strong else "msyh.ttc", size * 2)


class Figure:
    def __init__(self, height, title, description):
        self.height = height
        self.image = Image.new("RGB", (2 * WIDTH, 2 * height), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.text(52, 61, title, 38, strong=True)
        self.text(54, 122, description, 22, DIM)
        self.line(52, 166, 1548, 166)

    def text(self, x, y, message, size=19, color=INK, anchor="lm", strong=False):
        self.draw.text((2*x, 2*y), str(message), font=font(size, strong), fill=color, anchor=anchor)

    def line(self, x, y, u, v, color=RULE, width=1):
        self.draw.line((2*x, 2*y, 2*u, 2*v), fill=color, width=2*width)

    def rect(self, x, y, u, v, color):
        self.draw.rectangle((2*x, 2*y, 2*u, 2*v), fill=color)

    def save(self, filename):
        self.image.resize((WIDTH, self.height), Image.Resampling.LANCZOS).save(ROOT / filename)


def heatmap():
    fig = Figure(920, "时间记偏了，向前后查多远才有用？",
                 "单元格为准确找回目标事件的百分比。每格 8,000 条独立序列，每轮单独存储，提示包含目标类别。")
    score = {(r["mode"], int(r["error"]), int(r["radius"])): float(r["exact"])
             for r in table("search")}
    for left, mode, title in [(124, "none", "只给粗略时间与类别"),
                              (904, "ordered", "再给前后各一个有序片段")]:
        fig.text(left-68, 215, title, 27, strong=True)
        fig.text(left-68, 266, "左列为时间偏差（秒）     横轴为搜索半径（秒）", 19, DIM)
        for i, error in enumerate(OFFSETS):
            y = 355 + 46*i
            fig.text(left-18, y, error, 19, DIM, "rm")
            for j, radius in enumerate(RADII):
                x = left + j*71 + 34
                if i == 0:
                    fig.text(x, y-48, radius, 19, DIM, "mm")
                rate = score[mode, error, radius]
                color = tuple(round(a*(1-rate)+b*rate)
                              for a, b in zip((239,244,246), (0,104,96)))
                fig.rect(x-34, y-21, x+33, y+20, color)
                pct = f"{rate*100:.1f}" if 0 < rate < 1 else f"{rate*100:.0f}"
                if pct == "100.0":
                    pct = ">99.9"
                fig.text(x, y, pct, 17, "white" if rate > .63 else INK, "mm", rate >= .95)
    fig.line(52, 819, 1548, 819)
    fig.text(54, 864, "半径小于偏差时，目标一定在窗口外。进入窗口后，类别相同的其他事件仍可能排在它前面。", 22)
    fig.save("时间偏差与搜索半径.png")


def cues():
    fig = Figure(892, "线索缺失和记错，对回忆的影响有多大？",
                 "时间偏差 8 秒，搜索半径 16 秒。每条序列独立测试一次，保留三轮内容。只改变前后片段，目标类别始终正确。")
    damage = table("damage")
    for x, c, name in [(54, TEAL, "随机遮掉提示"), (411, RUST, "随机换成错误类别"),
                       (907, DIM, "虚线为完全不提供前后提示时的成绩")]:
        fig.line(x, 213, x+46, 213, c, 3)
        fig.text(x+60, 213, name, 20, c)
    for left, field, title in [(124, "exact", "找对事件的比例"), (905, "detail", "隐藏比特恢复率")]:
        fig.text(left-68, 288, title, 26, strong=True)
        for y in (20,40,60,80,100):
            h = 730 - (y-20)*4.8
            fig.text(left-14, h, f"{y}%", 18, DIM, "rm")
            fig.line(left, h, left+610, h)
        for x in range(0, 101, 20):
            fig.text(left+x*6.1, 762, f"{x}%", 18, DIM, "mm")
        baseline = next(float(r[field]) for r in damage if r["kind"]=="mask" and float(r["level"])==1)
        y = 730 - (100*baseline-20)*4.8
        for x in range(left, left+610, 14):
            fig.line(x, y, x+7, y, DIM, 2)
        fig.text(left+4, y+21, f"无线索 {baseline:.2%}", 17, DIM)
        for kind, color in [("mask", TEAL), ("replace", RUST)]:
            points = []
            for r in damage:
                if r["kind"] != kind:
                    continue
                x = left + float(r["level"])*610
                y = 730 - (float(r[field])*100-20)*4.8
                points.append((2*x, 2*y))
            fig.draw.line(points, fill=color, width=7, joint="curve")
        fig.text(left+305, 809, "每条邻居提示被遮掉或替换的概率", 20, INK, "mm")
    fig.text(54, 861, "隐藏细节为独立随机的 0 或 1。即使找错事件，仍有约一半机会碰巧猜对该比特。", 19, DIM)
    fig.save("提示损坏与内容恢复.png")


if __name__ == "__main__":
    heatmap()
    cues()
