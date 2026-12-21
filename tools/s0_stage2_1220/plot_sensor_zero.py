"""Plot the six nominal D435 closed loops from their saved JSON records.

python3 -B plot_sensor_zero.py --base evals/zero_sensor
Requires only Pillow and the Noto Sans CJK fonts used by plot_zero.py.
"""
from argparse import ArgumentParser
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


N = 944
LEVELS = (
    ("L1b", "单视角遮挡", "理想颜色"),
    ("L2", "模拟彩色成像", "材质、光照与 RGB 噪声"),
    ("L3", "模拟深度误差", "深度抖动、量化与空洞"),
    ("L4_normal", "normal", ""),
    ("L4_busy", "busy", ""),
    ("L4_load", "load", ""),
)
AGE_KEYS = ("age_depth_ms", "age_rgb_ms")
W, H, S = 1640, 1280, 2
INK, MUTED, GUIDE = "#192c45", "#526881", "#dce4ed"
BLUE, TEAL, LIMIT = "#285eaf", "#00796e", "#b53e5d"
PAGE, PAPER, STOPPED = "#f3f6fa", "#ffffff", "#e9eef4"


@lru_cache(None)
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size * S, index=2)


def read(base, level):
    path = base / level / "nominal_0.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    steps = row["steps"]
    if not 0 <= row["ok"] <= steps <= N:
        raise ValueError(f"{path}: inconsistent ok/steps values")
    keys = ("pos", "rot") + (AGE_KEYS if level.startswith("L4_") else ())
    for key in keys:
        values = row["trace"].get(key, row.get(key))
        if not isinstance(values, list) or len(values) != steps:
            raise ValueError(f"{path}: expected {steps} samples for {key}")
        if key in AGE_KEYS:
            values = [v for v in values if v is not None]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError(f"{path}: invalid {key} sample")
        row[key] = values
    return row


def ages(values):
    """Linear sample percentiles for valid control steps, including frame reuse."""
    if not values:
        return "—"
    ordered = sorted(values)

    def percentile(p):
        index = p * (len(ordered) - 1)
        lo = math.floor(index)
        return ordered[lo] + (index - lo) * (ordered[math.ceil(index)] - ordered[lo])

    return f"{percentile(.50):.1f}  /  {percentile(.95):.1f}"


def plot(base):
    rows = [read(base, level) for level, _, _ in LEVELS]
    if not any(rows):
        raise SystemExit(f"No nominal_0.json results found under {base}")
    image = Image.new("RGB", (W * S, H * S), PAGE)
    draw = ImageDraw.Draw(image)

    def xy(x, y):
        return round(x * S), round(y * S)

    def label(x, y, text, size=17, color=INK, bold=False, anchor="lm"):
        draw.text(xy(x, y), str(text), fill=color, font=font(size, bold), anchor=anchor)

    def box(x0, y0, x1, y1, color, radius=0):
        draw.rounded_rectangle((*xy(x0, y0), *xy(x1, y1)), radius * S, fill=color)

    def line(x0, y0, x1, y1, color, width=1):
        draw.line([xy(x0, y0), xy(x1, y1)], fill=color, width=round(width * S))

    def dash(x0, y, x1):
        for x in range(x0, x1, 12):
            line(x, y, min(x + 7, x1), y, LIMIT, 1.5)

    def bound(metric, limit):
        peak = max(max(row[metric], default=0) for row in rows if row)
        unit = 5 if peak <= 40 else 10
        return max(2 * limit, unit * math.ceil(1.04 * peak / unit))

    panels = (
        ("pos", 648, 1066, BLUE, "位置误差  /  mm", 10, bound("pos", 10)),
        ("rot", 1166, 1584, TEAL, "旋转误差  /  °", 15, bound("rot", 15)),
    )

    def chart(series, x0, x1, top, color, limit, upper, ticks):
        bottom = top + 104

        def tx(i):
            return x0 + (x1 - x0) * i / (N - 1)

        def ty(value):
            return bottom - (bottom - top) * value / upper

        if len(series) < N:
            box(tx(max(0, len(series) - 1)), top, x1, bottom, STOPPED)
        for step in (1, 250, 500, 750, N):
            x = tx(step - 1)
            line(x, top, x, bottom, GUIDE, .5)
            if ticks:
                label(x, bottom + 20, step, 15, MUTED, anchor="mm")
        for v in (upper, upper / 2, 0):
            y = ty(v)
            if abs(y - ty(limit)) >= 17:
                label(x0 - 10, y, f"{v:g}", 15, MUTED, anchor="rm")
                line(x0, y, x1, y, GUIDE)
        line(x0, bottom, x1, bottom, GUIDE)
        label(x0 - 10, ty(limit), limit, 15, LIMIT, True, "rm")
        dash(x0, ty(limit), x1)
        if series:
            points = [xy(tx(i), ty(v)) for i, v in enumerate(series)]
            if len(points) > 1:
                draw.line(points, fill=color, width=3, joint="curve")
            x, y = points[-1]
            r = 4 * S
            draw.ellipse((x-r, y-r, x+r, y+r), fill=color)

    label(40, 33, "S0    /    STAGE 2     •     D435  观测仿真", 17, TEAL, True)
    label(40, 80, "颜色、深度噪声与帧龄下的零样本闭环", 35, INK, True)
    label(1600, 41, "冻结 S1-D@R8    ·    手物摩擦系数 0.22    ·    50 Hz", 20, INK, True, "rm")
    label(1600, 81, "主对照种子 1000    /    共 944 拍，含初始保持 10 拍", 18, MUTED, anchor="rm")

    for group, start in enumerate((140, 674)):
        heading = "逐级加入观测因素" if group == 0 else "L4  在 L3 上回放相机时序"
        label(52, start, heading, 19, INK, True)
        label(310, start, "执行拍数", 18, INK, True)
        label(475, start, "达标拍数", 18, INK, True)
        for _, x0, x1, color, title, limit, _ in panels:
            label(x0, start, title, 20, color, True)
            dash(x1 - 117, start, x1 - 80)
            label(x1 - 70, start, f"阈值 {limit}", 16, LIMIT, True)

        for j in range(3):
            index = group * 3 + j
            level, name, desc = LEVELS[index]
            row = rows[index]
            y = start + 25 + 144 * j
            box(32, y, 1608, y + (164 if j == 2 else 136), PAPER, 12)
            label(54, y + 37, level.split("_")[0], 22, BLUE if not group else TEAL, True)
            label(115, y + 37, name, 21, INK, True)
            if desc:
                label(54, y + 85, desc, 17, MUTED)
            elif row:
                for k, (key, source) in enumerate(zip(AGE_KEYS, ("深度", "RGB"))):
                    label(54, y + 74 + k * 28, source, 16, MUTED)
                    label(115, y + 74 + k * 28, ages(row[key]), 17, INK)
            if row is None:
                label(310, y + 67, "待测", 19, MUTED)
                continue

            steps = row["steps"]
            finished = row["complete"] and steps == N
            passed = finished and row["final_ok"]
            status = "末拍达标" if passed else "末拍超差" if finished else "提前终止"
            label(310, y + 42, f"{steps} / {N}", 23, INK, True)
            box(310, y + 66, 440, y + 73, STOPPED, 3)
            if steps:
                box(310, y + 66, 310 + 130 * steps / N, y + 73, BLUE, 3)
            label(310, y + 98, status, 17, TEAL if passed else LIMIT, True)
            label(475, y + 42, row["ok"], 26, INK, True)
            label(475, y + 90, f"{row['ok'] / N:.1%}", 19, MUTED)
            for key, x0, x1, color, _, limit, upper in panels:
                chart(row[key], x0, x1, y + 16, color, limit, upper, j == 2)

    label(40, 1185, "横轴为控制拍，圆点标出最后一拍，灰区为未执行部分。位置 ≤ 10 mm 且旋转 ≤ 15° 计为达标，百分比按完整轨迹 944 拍计算。", 18, INK)
    label(40, 1228, "L4 各档列出模拟帧龄的中位数 / P95（ms），仅统计已执行拍中的有效值。颜色与深度噪声均为模拟，闭环结果不代表实机表现。", 18, MUTED)
    image.resize((W, H), Image.Resampling.LANCZOS).save(base / "sensor_overview.png")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("evals/zero_sensor"))
    plot(parser.parse_args().base)
