"""Recreate the report figures from the included records with Pillow."""
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import demo

OUT = Path(__file__).resolve().parent
S = 2
INK, GREY, LINE = "#142E43", "#455F74", "#CBD8E1"
TEAL, PALE, AMBER = "#006F69", "#CFEBE6", "#AF490D"
PING = next(Path("/System/Library/AssetsV2").glob(
    "com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc"), None)


@lru_cache(None)
def font(size, bold):
    custom = os.getenv("ROBOSCHED_CJK")
    if custom:
        return ImageFont.truetype(custom, size * S)
    if PING:
        return ImageFont.truetype(str(PING), size * S, index=11 if bold else 3)
    for candidate in ("/System/Library/Fonts/STHeiti Medium.ttc",
                      "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                      "C:/Windows/Fonts/msyh.ttc"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size * S)
    raise FileNotFoundError("Set ROBOSCHED_CJK to a font file with Chinese glyphs.")


class Chart:
    def __init__(self, title, subtitle):
        self.img = Image.new("RGB", (1280 * S, 720 * S), "white")
        self.draw = ImageDraw.Draw(self.img)
        self.label(46, 47, title, 36, bold=True)
        self.label(47, 99, subtitle, 21, GREY)

    def label(self, x, y, value, size=20, color=INK, anchor="lm", bold=False):
        self.draw.text((x * S, y * S), str(value), font=font(size, bold),
                       fill=color, anchor=anchor)

    def box(self, x, y, w, h, color):
        self.draw.rectangle((round(x * S), round(y * S), round((x + w) * S) - 1,
                             round((y + h) * S) - 1), fill=color)

    def finish(self, filename, note, source):
        self.box(46, 631, 1188, 1, LINE)
        self.label(46, 660, note, 19, INK, bold=True)
        self.label(46, 694, source, 16, GREY)
        self.img.save(OUT / filename, optimize=True)


def paired_outcomes():
    pairs = demo.legacy()
    counts = Counter(pairs.values())
    lost, gained = counts[True, False], counts[False, True]
    c = Chart(f"两次都成功 187 局，却有 {lost + gained} 局的成败相反",
              "早期八卡实验   /   LIBERO-Goal 的 10 个任务，每个任务 20 个初态。每格代表同一任务、同一初态的两次结果。")
    specs = {
        (True, False): (AMBER, "−", "成功变为失败"),
        (False, True): (TEAL, "+", "失败变为成功"),
        (True, True): ("#DEE7EE", "", "两次都成功"),
        (False, False): ("#667D91", "", "两次都失败"),
    }
    c.label(46, 154, "任务", 17, GREY)
    c.label(103, 154, "初态编号", 17, GREY)
    for j in range(20):
        c.label(121 + 40*j, 188, j, 16, GREY, "mm")
    for i in range(10):
        c.label(64, 226 + 40*i, i, 18, GREY, "mm")
        for j in range(20):
            color, sign, _ = specs[pairs[i, j]]
            x, y = 103 + 40*j, 208 + 40*i
            c.box(x, y, 36, 36, color)
            if sign:
                c.label(x+18, y+17, sign, 26, "white", "mm", True)
    c.label(957, 188, "从 FIFO 到早期 RoboSched", 19, GREY, bold=True)
    for i, (key, (color, sign, name)) in enumerate(specs.items()):
        y = 254 + 77 * i
        c.box(957, y-14, 28, 28, color)
        c.label(971, y-1, sign, 21, "white", "mm", True)
        c.label(1001, y, name, 20)
        c.label(1228, y, f"{counts[key]} 局", 22, INK, "rm", True)
    c.finish("01-pairs.png", "两个方向的变化恰好抵消。评测加速后，还需要逐局核对模型输入、动作和仿真状态。",
             "历史记录只支持比较成败和步数，无法确定差异的成因。数据来自两份八卡运行日志，逐局结果见 legacy_episodes.csv。")


def schedule(info, runs):
    c = Chart("复用已加载的场景，环境构建从 40 次降到 12 次",
              "每格代表一局，数字是任务编号。各行按进程实际执行顺序排列，格宽不表示耗时。")
    for i, (run, title) in enumerate((("f5", "先来先服务（FIFO）"), ("a5", "优先复用，允许分担"))):
        y = 154 + i * 244
        c.label(46, y, title, 24, bold=True)
        c.label(1225, y, f"构建 {info[run]['builds']} 次       整体耗时 {info[run]['process']} 秒",
                20, INK, "rm", True)
        for w in range(4):
            mid = y + 49 + w * 44
            c.label(46, mid, f"进程 {w}", 18, GREY)
            episodes = sorted((r for r in runs[run].values() if int(r["worker"]) == w),
                              key=lambda r: float(r["start_s"]))
            for j, row in enumerate(episodes):
                x = 139 + j * 84
                cold = int(row["built"])
                c.box(x, mid-19, 79, 38, AMBER if cold else PALE)
                c.label(x+39.5, mid, row["task"], 20, "white" if cold else TEAL, "mm", True)
    c.finish("schedule.png", "橙色表示新建环境，浅绿色表示复用环境并执行硬重置。每组都成功 39 局，执行 4,678 步。",
             "v7  ·  RTX 4090  ·  LIBERO-Goal  ·  40 局，四个仿真进程。两组的输入、动作和状态摘要逐局一致。")


def dispatch(info, runs):
    saved = float(info["h5"]["process"]) - float(info["a5"]["process"])
    c = Chart(f"多建两次环境，反而提前 {saved:.2f} 秒跑完",
              "同一份 40 局清单，四个仿真进程。每格从派发画到该局完成，数字是任务编号。深绿色标出任务 9。")
    left, unit = 138, 7.22
    for i, (run, desc) in enumerate([("h5", "等原进程空闲"), ("a5", "空闲进程分担剩余回合")]):
        y = 158 + 249*i
        meta = info[run]
        c.label(46, y, desc, 24, TEAL if i else INK, bold=True)
        c.label(1225, y, f"构建 {meta['builds']} 次      进程完工时间差 {float(meta['finish_gap_s']):.2f} 秒"
                f"      整体耗时 {float(meta['process']):.2f} 秒", 20, INK, "rm", True)
        for t in range(0, 151, 30):
            x = left + unit*t
            c.box(x, y+29, 1, 145, LINE)
            c.label(x, y+192, f"{t} 秒", 16, GREY, "mm")
        for w in range(4):
            c.label(46, y + 47 + 36*w, f"进程 {w}", 17, GREY)
        for e in runs[run].values():
            task = int(e["task"])
            a = left + unit * float(e["start_s"])
            b = left + unit * float(e["end_s"])
            mid = y + 47 + 36 * int(e["worker"])
            c.box(a+1, mid-15, b-a-2, 30, TEAL if task == 9 else "#DEE7EE")
            c.label((a+b)/2, mid, task, 16, "white" if task == 9 else INK, "mm", task == 9)
    c.finish("02-dispatch.png", "任务 9 要把酒瓶放上架子。允许分担后三个进程一起完成这四局，两组逐局结果一致。作为参照，FIFO 用时 154.54 秒。",
             "v7  ·  RTX 4090  ·  LIBERO-Goal  ·  各测一次。横轴为协调器计时，整体耗时还包括启动和退出。")


def wall_time():
    jobs = {(site, arm): row for site, gpu in (("a", "A100"), ("g", "RTX 4090"))
            for arm, row in demo.field(site, gpu).items()}
    delta = [100 * (1 - float(jobs[s, "choice"]["seconds"]) / float(jobs[s, "fifo"]["seconds"]))
             for s in ("a", "g")]
    c = Chart(f"相同执行器下，动态调度再节省 {delta[0]:.1f}% 和 {delta[1]:.1f}% 的时间",
              "GR00T N1.7   /   LIBERO 四套件共 40 个任务，每个任务 50 个初态。各配置单卡、24 个仿真进程，完整执行 2,000 局。")
    styles = [("fresh", "逐局重建", "#CBD8E1"), ("cached", "基础环境复用", "#A3B7C5"),
              ("fifo", "优化执行器 + FIFO", "#526D83"), ("choice", "优化执行器 + 动态调度", TEAL)]
    for i, (site, title) in enumerate([("a", "A100"), ("g", "RTX 4090")]):
        y = 159 + 247*i
        secs = {k: float(jobs[site, k]["seconds"]) for k, _, _ in styles}
        winner = secs["choice"]
        ratio = secs["fresh"] / winner
        saved = 100 * (1 - winner / secs["fifo"])
        c.label(46, y, title, 25, bold=True)
        c.label(210, y, f"{jobs[site, 'choice']['cores']} 个逻辑 CPU", 19, GREY)
        c.label(798, y, f"相对逐局重建   {ratio:.2f}×", 21, INK, "rm", True)
        c.label(1230, y, f"相对优化 FIFO   省时 {saved:.1f}%", 21, TEAL, "rm", True)
        for j, (k, label, col) in enumerate(styles):
            mid = y + 48 + 44*j
            w = secs[k] / 60 * 11.3
            c.label(46, mid, label, 19, TEAL if j == 3 else INK, bold=j == 3)
            c.box(283, mid-13, w, 26, col)
            c.label(298 + w, mid, f"{secs[k] / 60:.2f} 分钟", 19,
                    TEAL if j == 3 else INK, bold=j == 3)
    c.finish("03-time.png", "各机最后两行只改变任务派发规则。每台机器四组的全部 2,000 局均通过输入、动作、状态和成败核对。",
             "v12  ·  每种配置各运行一次，计入程序启动、推理、仿真、审计和退出。校准另计。两台主机配置不同，只做机内比较。")


if __name__ == "__main__":
    paired_outcomes()
    info, runs = demo.dispatch()
    schedule(info, runs)
    dispatch(info, runs)
    wall_time()
