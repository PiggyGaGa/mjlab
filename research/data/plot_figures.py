"""Rebuild the paper figures from the archived source files only."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
from fontTools.ttLib import TTFont
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

plt.switch_backend("Agg")
root = Path(__file__).resolve().parent
v = root / "requirements/validation"
p = v / "safe-velocity-depth-contact-2026-11-17"
a, b = [
  json.loads((p / f"{name}-continuous-hold-matrix.json").read_text())["reports"]
  for name in ("apartment", "studio")
]

out = root.parent / "image"
out.mkdir(exist_ok=True)
raw = root / "issue-1934"
font_info = subprocess.check_output(
  ["fc-match", "-f", "%{file}:%{index}", "Noto Sans CJK SC"], text=True
)
font_path, font_index = font_info.rsplit(":", 1)
temp_fonts = tempfile.TemporaryDirectory()
font = Path(temp_fonts.name) / "noto-sc.otf"
TTFont(font_path, fontNumber=int(font_index)).save(font)
fm.fontManager.addfont(str(font))
ink, blue, green, orange, gray = "#182c42", "#1466a5", "#008478", "#c25a24", "#61758a"
colors = [blue, green, orange]
plt.rcParams.update(
  {
    "font.family": fm.FontProperties(fname=font).get_name(),
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.bottom": False,
    "axes.spines.left": False,
    "axes.titlesize": 13,
    "axes.titlepad": 13,
    "axes.titlelocation": "left",
    "axes.labelcolor": ink,
    "axes.axisbelow": True,
    "text.color": ink,
    "xtick.color": ink,
    "ytick.color": ink,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 10.5,
    "axes.unicode_minus": False,
    "savefig.facecolor": "white",
    "figure.dpi": 110,
    "savefig.dpi": 220,
    "axes.grid": False,
  }
)


def save(fig, name):
  fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.12)
  plt.close(fig)


def panels(n=2, w=10.6, h=3.8):
  fig, axes = plt.subplots(1, n, figsize=(w, h), layout="constrained")
  return fig, np.atleast_1d(axes)


def style(ax, title, top, lower=0):
  ax.set_title(title)
  ax.set_ylim(lower, top)
  ax.grid(axis="y", color="#dce4e9", lw=0.7)
  ax.tick_params(axis="both", pad=6)


def bars(ax, x, y, c, fmt, width=0.63):
  b = ax.bar(x, y, width, color=c, zorder=3)
  ax.bar_label(b, labels=[fmt.format(t) for t in y], padding=4, fontsize=10, color=ink)


def rows(path, first):
  lines = path.read_text().splitlines()
  start = next(
    i for i, line in enumerate(lines) if line.startswith("| " + first + " |")
  )
  end = next(
    (i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines)
  )
  return [[t.strip() for t in line.strip("|").split("|")] for line in lines[start:end]]


def report(first):
  return next(v.glob(first + "-20*.md"))


def read(first, header):
  return rows(report(first), header)


def series(ax, x, y, i, label):
  ax.plot(x, y, marker=["o", "s", "^"][i], ms=6, lw=2.1, color=colors[i], label=label)


def legend(fig, axes, cols):
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(handles, labels, loc="outside lower center", ncol=cols)


def image_panel(ax, path, title):
  im = Image.open(path)
  ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
  ax.set_title(title, loc="center", pad=6)
  ax.axis("off")


stats = np.array(
  [
    [float(x.strip(" %")) for x in line.split("|")]
    for line in (raw / "issue.md").read_text().splitlines()
    if line.startswith("0.") and "|" in line
  ]
)
assert stats.shape == (5, 5)
thresholds = [str(x) for x in stats[:, 0]]
fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.2), layout="constrained")
for i, ax in enumerate(axes.flat):
  image_panel(
    ax,
    raw / f"{i}.png",
    "(a) RGB" if i == 0 else f"({chr(97 + i)})  深度阈值 {thresholds[i - 1]}",
  )
save(fig, "depth-threshold-views")
fig, axes = panels(1, 8.5, 4.2)
ax = axes[0]
style(ax, "缺失深度像素占比（%）", 23)
x = np.arange(5)
for i, label in enumerate(["初始帧", "采样期间均值", "采样期间最大值"]):
  series(ax, x, stats[:, i + 2], i, label)
ax.set_xticks(x, thresholds)
ax.set_xlabel("深度透射率阈值")
ax.set_xlim(-0.2, 4.25)
ax.set_yticks(np.arange(0, 23, 5))
for i, y in enumerate(stats[:, 3]):
  ax.annotate(
    f"{y:.2f}%",
    (i, y),
    xytext=(0, -18),
    textcoords="offset points",
    ha="center",
    color=green,
    fontsize=10,
  )
ax.axvline(2, color="#b1c1cd", lw=1, ls="--", zorder=0)
ax.legend(ncol=3, loc="upper right")
save(fig, "depth-threshold-missing")

fig, axes = panels(2, 8, 3.25)
for ax, n, label in zip(
  axes, ["depth", "validity"], ["(a)  归一化深度", "(b)  有效性掩码"], strict=False
):
  image_panel(ax, v / "p6-validity" / f"reset-{n}.png", label)
save(fig, "depth-validity")
frames = json.loads((v / "p6-rollout/frames.json").read_text())
keys = ["missing_fraction", "beyond_cutoff_fraction", "in_range_fraction"]
fractions = np.array([[f[key] for key in keys] for f in frames])
assert fractions.shape == (120, 3, 4) and np.allclose(fractions.sum(axis=1), 1)
avg = 100 * fractions.mean(axis=0)
print("coverage", avg, avg.mean(axis=1))
fig, axes = panels(1, 8.5, 4)
ax = axes[0]
style(ax, "像素占比（%）", 100)
x = np.arange(4)
bottom = np.zeros(4)
for y, label, c in zip(
  avg, ["缺失", "有效远端（≥ 5 m）", "量程内"], [orange, gray, blue], strict=False
):
  ax.bar(x, y, 0.62, bottom=bottom, color=c, label=label)
  for i, (n, t) in enumerate(zip(y, bottom, strict=False)):
    ax.text(i, t + n / 2, f"{n:.2f}%", ha="center", va="center", color="white")
  bottom += y
ax.set_xticks(x, [f"环境 {i}" for i in x])
legend(fig, axes, 3)
save(fig, "rollout-depth-coverage")

d = read("p10-splat-budgets", "1")
fig, axes = panels()
for ax, index, title, top in zip(
  axes,
  [4, 3],
  ["(a)  有效深度像素占比（%）", "(b)  采样吞吐（环境步/s）"],
  [105, 420],
  strict=False,
):
  style(ax, title, top)
  for i in range(2):
    data = d[i * 4 : i * 4 + 4]
    series(
      ax,
      [int(r[1].replace(",", "")) / 10000 for r in data],
      [float(r[index].strip("%")) for r in data],
      i,
      ["单环境", "四环境"][i],
    )
  ax.set_xticks([5, 10, 20, 37.441], ["5", "10", "20", "37.441"])
  ax.set_xlabel("高斯数量（万）")
legend(fig, axes, 2)
save(fig, "splat-budget")

floor = read("p8-horizontal-surfaces", "p95 adjacent height difference")[0]
floor_text = report("p8-horizontal-surfaces").read_text()
whole = re.search(
  r"p95 neighboring differences increased\s+from ([\d.]+) to ([\d.]+) mm", floor_text
)
assert whole is not None
before, after = [float(t.split()[0]) for t in floor[1:]]
fig, axes = panels(2, 9.6, 3.6)
for ax, vals, title, top in zip(
  axes,
  [[before, after], list(map(float, whole.groups()))],
  ["(a)  中心区域", "(b)  全场景范围"],
  [0.5, 4.2],
  strict=False,
):
  style(ax, title + "  ·  相邻高度差 P95（mm）", top)
  bars(ax, ["调整前", "调整后"], vals, [gray, green], "{:.3f}", 0.52)
save(fig, "support-surfaces")

source = root / "requirements/mjlab-3dgs-p10-benchmarks.md"
proxy = rows(source, "Variant | CUDA 500-step completion")[2:]
counts = [r[1] for r in rows(source, "Variant | Scene geoms (excluding probes)")[2:]]
fig, axes = panels(2, 10, 3.8)
for ax, col, title, top, fmt in zip(
  axes,
  [3, 2],
  ["(a)  平均关键点位置误差（m）", "(b)  控制吞吐（步/s）"],
  [0.29, 102],
  ["{:.3f}", "{:.2f}"],
  strict=False,
):
  style(ax, title, top)
  y, sd = np.array([r[col].split(" +/- ") for r in proxy], float).T
  ax.bar([0, 1], y, color=[blue, green], width=0.54)
  ax.errorbar([0, 1], y, yerr=sd, fmt="none", ecolor=ink, capsize=5, lw=1.4)
  for i, t in enumerate(y):
    ax.text(i, t + sd[i] + 0.035 * top, fmt.format(t), ha="center")
  ax.set_xticks(
    [0, 1],
    [
      f"原场景代理\n{counts[0]} 个几何体",
      f"通用自动代理与相同柱体\n{counts[1]} 个几何体",
    ],
  )
save(fig, "collision-comparison")

assert len(a) == len(b) == 18 and sum(len(r["trace"]) for r in a + b) == 12075
assert sum(r["summary"]["accepted"] for r in a + b) == 33
assert not any(
  t["collision"] or t["fell_over"] or t["done"] for r in a + b for t in r["trace"]
)
fig, axes = panels(2, 11.5, 4.3)
for ax, reports, names, title in zip(
  axes,
  [a, b],
  [["畅通", "左开", "右开", "双开", "封闭", "误报"], [f"柱 {i:02d}" for i in range(6)]],
  ["(a)  Apartment", "(b)  Studio"],
  strict=False,
):
  style(ax, title + "  ·  最小前向传感净空（m）", 1.75)
  for i, r in enumerate(reports):
    t = r["trace"]
    y = min(q["front_clearance_m"] for q in t)
    assert np.isclose(y, r["summary"]["trajectory"]["min_sensor_clearance_m"])
    marker = ["o", "s", "^"][r["seed"]]
    ax.scatter(
      i // 3 + (r["seed"] - 1) * 0.22,
      y,
      marker=marker,
      s=50,
      color=green if r["summary"]["accepted"] else orange,
      zorder=4,
    )
  ax.set_xticks(range(6), names)
  ax.set_xlim(-0.55, 5.55)
  ax.set_yticks(np.arange(0, 1.76, 0.25))
  ax.set_xlabel("起始条件" if reports is a else "对应的测试柱体")
legend_items = [
  Line2D([], [], marker=m, color=ink, ls="none", label=f"种子 {i}")
  for i, m in enumerate(["o", "s", "^"])
]
legend_items.extend(
  [
    Line2D([], [], marker="o", color=c, ls="none", label=label)
    for c, label in [(green, "通过"), (orange, "未通过")]
  ]
)
fig.legend(handles=legend_items, ncol=5, loc="outside lower center")
save(fig, "rule-clearance")

fig, axes = plt.subplots(2, 1, figsize=(9.8, 5.8), sharex=True, layout="constrained")
r = next(r for r in a if r["scenario"]["id"] == "left_open" and r["seed"] == 1)
t = r["trace"]
times = np.array([q["sim_time_s"] for q in t])
end = times[-1]
start = end - r["summary"]["final_stationary_hold_s"]
for ax in axes:
  ax.axvspan(start, end, color="#e0f2ed", zorder=0)
  ax.set_xlim(0, end)
style(axes[0], "(a)  前向速度（m/s）", 0.62, -0.13)
for field, label, c, ls in [
  ("nominal_command", "期望指令", gray, "--"),
  ("adapted_command", "下发指令", blue, "-"),
  ("base_linear_velocity_b", "实测速度", orange, "-"),
]:
  axes[0].plot(times, [q[field][0] for q in t], label=label, color=c, ls=ls, lw=1.8)
axes[0].legend(loc="upper right", ncol=3)
style(axes[1], "(b)  前向传感净空（m）", 1.35, 0.6)
axes[1].plot(times, [q["front_clearance_m"] for q in t], color=green, lw=2)
axes[1].set_xlabel("仿真时间（s）")
axes[1].text((start + end) / 2, 1.19, "末尾连续静止 1 s", ha="center", color=green)
save(fig, "rule-stop-trace")

data = read("locomotion-support-comparison", "vx +0.20")
vx = [r for r in data if r[0].startswith("vx")]
x = np.array([float(r[0].split()[1]) for r in vx])
fig, axes = panels(1, 8.5, 4.5)
ax = axes[0]
style(ax, "末尾 1 s 平均实测前向速度（m/s）", 0.56, -0.27)
ax.plot([-0.2, 0.5], [-0.2, 0.5], color=gray, ls="--", lw=1.6, label="理想跟踪")
for i, name in enumerate(["盒体地面", "平面地面"]):
  ax.scatter(
    x,
    [float(r[i + 1]) for r in vx],
    s=[85, 35][i],
    marker=["o", "s"][i],
    facecolor=["none", green][i],
    edgecolors=colors[i],
    lw=1.6,
    label=name,
    zorder=4,
  )
ax.set_xticks(sorted(x))
ax.set_xlim(-0.25, 0.55)
ax.set_xlabel("下发前向速度（m/s）")
ax.legend(loc="upper left")
save(fig, "executor-response")

risk = read("execution-risk-input-ablations-result", "full")
pred = read(
  "execution-risk-input-ablations-result", "Candidate-command future tracking MAE"
)[0]
names = ["完整输入", "去除深度", "去除候选指令"]
fig, axes = panels(2, 10.6, 3.55)
for ax, y, title, top in zip(
  axes,
  [[float(r[2]) for r in risk], list(map(float, pred[1:]))],
  ["(a)  风险负对数似然", "(b)  前向跟踪 MAE 的预测误差（m/s）"],
  [0.75, 0.095],
  strict=False,
):
  style(ax, title, top)
  bars(ax, names, y, colors, "{:.5f}", 0.58)
save(fig, "risk-ablation")

last = read("depth-vision-joint-stage1", "Scene | Last1s issued vx")[2:]
fig, axes = panels(1, 8.5, 4.1)
ax = axes[0]
style(ax, "最后 1 s 的平均前向速度（m/s）", 0.28, -0.055)
x = np.arange(3)
for i in range(2):
  y = [float(r[i + 1]) for r in last]
  bars(ax, x + (i - 0.5) * 0.32, y, colors[i], "{:.5f}", 0.3)
ax.axhline(0, color=gray, lw=0.8)
ax.set_xticks(x, ["左侧开放", "双侧开放", "右侧开放"])
fig.legend(
  handles=[
    matplotlib.patches.Patch(fc=c, label=label)
    for c, label in zip(colors[:2], ["下发速度", "实测速度"], strict=True)
  ],
  loc="outside lower center",
  ncol=2,
)
save(fig, "student-final-second")

student = read("depth-vision-joint-stage1", "Student scene")[2:]
pilot = read("depth-vision-command-pilot", "Upper-policy scene")[2:]
scaled = read("depth-vision-command-diagnostic", "Scene | Complete / healthy")[2:]
groups = [student, pilot, scaled]
assert all(
  [r[0] for r in g] == ["free", "left_open", "both_open", "right_open"] for g in groups
)
joint_text = report("depth-vision-joint-stage1").read_text()
displacements = re.search(
  r"Free Student displacement([\d.]+)m versus nominal([\d.]+)m", joint_text
)
assert displacements is not None
student_m, reference_m = map(float, displacements.groups())
progress = (
  100 * np.array([student_m, float(pilot[0][5]), float(scaled[0][4])]) / reference_m
)
assert np.allclose(progress.round(2), [92.71, 26.09, 0.83])
fig, axes = panels(2, 11.8, 4.2)
labels = ["Student-v2", "PPO 100 次更新", "PPO 300 次更新"]
style(axes[0], "(a)  前向下发指令跟踪 MAE（m/s）", 0.28)
x = np.arange(4)
for i, (g, k) in enumerate(zip(groups, [1, 3, 2], strict=False)):
  axes[0].bar(
    x + (i - 1) * 0.24, [float(r[k]) for r in g], 0.22, color=colors[i], label=labels[i]
  )
axes[0].set_xticks(x, ["畅通", "左侧开放", "双侧开放", "右侧开放"])
axes[0].axhline(0.1, color=ink, lw=1.2, ls="--")
axes[0].text(3.47, 0.106, "0.10", ha="right", fontsize=10)
style(axes[1], "(b)  空旷场景位移保留率（%）", 112)
bars(axes[1], range(3), progress, colors, "{:.2f}%", 0.56)
axes[1].set_xticks(range(3), ["Student-v2", "PPO 100", "PPO 300"])
axes[1].axhline(90, color=ink, lw=1.2, ls="--")
axes[1].text(2.45, 92, "90%", ha="right", fontsize=10)
legend(fig, axes, 3)
save(fig, "tracking-progress")
temp_fonts.cleanup()
