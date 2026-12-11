"""Построение рисунков по таблицам solve_bakery.py."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

BLUE, GREEN, RUST, GRAY = "#244b65", "#397967", "#984b34", "#66717b"
PERIODS = ["1–10 декабря", "11–20 декабря", "21–31 декабря"]
ITEMS = ["Человечки, 6 шт. без глазури", "Ёлки, 6 шт. без глазури",
         "Человечки, 6 шт. с глазурью", "Ёлки, 6 шт. с глазурью",
         "Ассорти, 12 шт.", "Ассорти, 18 шт."]


def read_rows(directory, name):
    with (directory / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=";"))


def number(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def annotate_bars(ax, bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(number(height), (bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", fontsize=9, color="#171717")


def chart_plan(rows):
    matrix = np.zeros((len(ITEMS), len(PERIODS)))
    for row in rows:
        if row["Вариант"] == "Брикеты и циклы, учёт остатков":
            matrix[:, int(row["Декада"]) - 1] += [float(row[f"Набор {i}"]) for i in range(1, 7)]
    return plot_matrix(matrix)


def plot_matrix(matrix):
    if not matrix.any() or not np.allclose(matrix, np.rint(matrix)):
        raise ValueError("Для рисунка выпуска необходим целочисленный план.")
    fig, ax = plt.subplots(figsize=(7.1, 3.42))
    fig.subplots_adjust(left=.35, right=.985, top=.86, bottom=.14)
    colors = LinearSegmentedColormap.from_list("выпуск", ["#f1f5f5", "#9ebdc5", BLUE])
    ax.imshow(matrix, cmap=colors, aspect="auto", vmin=0)
    ax.set_xticks(range(3), PERIODS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(6), ITEMS, fontsize=11)
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(c, r, str(round(value)), ha="center", va="center", fontsize=12,
                color="white" if value >= .68 * matrix.max() else "#152b36",
                fontweight="bold")
    for x in [.5, 1.5]:
        ax.axvline(x, color="white", lw=1.2)
    for y in np.arange(.5, 5, 1):
        ax.axhline(y, color="white", lw=1.2)
    for c, total in enumerate(matrix.sum(axis=0)):
        ax.text(c, 5.94, f"{total:.0f}", ha="center", fontsize=11, clip_on=False, fontweight="bold")
    ax.text(-.56, 5.94, "Всего наборов", ha="right", fontsize=11, clip_on=False)
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    return fig


def chart_mix(rows):
    fig, ax = plt.subplots(figsize=(7.1, 3.35))
    fig.subplots_adjust(left=.35, right=.985, bottom=.17, top=.87)
    y = np.arange(len(ITEMS))
    for j, (label, color, hatch) in enumerate([("Приоритет по марже на минуту печи", "#b3c4cf", "//"),
                                              ("Целые наборы", BLUE, "")]):
        subset = [r for r in rows if r["Вариант"] == label]
        if len(subset) != 6:
            raise ValueError(f"Для варианта «{label}» нужны обе точки и три декады.")
        values = [sum(float(r[f"Набор {i}"]) for r in subset) for i in range(1, len(ITEMS)+1)]
        bars = ax.barh(y + (j-.5)*.37, values, height=.33, color=color, hatch=hatch,
                       linewidth=.45, edgecolor="#324d57", label=("Приоритет по марже" if j == 0 else "Целый оптимум"))
        ax.bar_label(bars, labels=[str(round(v)) for v in values], padding=3, fontsize=9.6)
    ax.set_yticks(y, ITEMS, fontsize=10.6)
    ax.invert_yaxis()
    ax.margins(x=.12)
    ax.set_xlabel("Наборов за декабрь, шт.")
    ax.grid(axis="x", color="#e1e4e6", lw=.65)
    ax.legend(loc="lower center", bbox_to_anchor=(.43, 1.01), ncol=2, frameon=False, fontsize=10)
    return fig


def chart_resources(rows):
    lookup = {row["Ресурс"]: row for row in rows}
    fig, ax = plt.subplots(figsize=(7.1, 3.6))
    fig.subplots_adjust(top=.86, bottom=.19, left=.10, right=.985)
    x = np.arange(3)
    for i, (resource, color, hatch) in enumerate([("Печь", BLUE, ""),
                                                  ("Труд", "#b3c4cf", "//"),
                                                  ("Роспись", GREEN, "..")]):
        values = []
        for t in range(1, 4):
            row = lookup[f"{t}. {resource}, мин"]
            values.append(100 * float(row["Расход"]) / float(row["Лимит"]))
        bars = ax.bar(x + (i-1)*.27, values, width=.24, color=color,
                      hatch=hatch, edgecolor="#324d57", linewidth=.45, label=resource)
        annotate_bars(ax, bars)
    ax.set_xticks(x, PERIODS)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Использовано, % лимита")
    ax.axhline(100, color=GRAY, lw=.8, linestyle="--", zorder=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=3, frameon=False)
    return fig


def chart_sensitivity(rows):
    amount = "Маржинальный доход, руб."
    base = next(float(r[amount]) for r in rows if r["Вариант"] == "Базовый")
    ignore = {"Базовый", "Целый оптимум", "Правило кругового приёма"}
    short_labels = {
        "Худшая точка заданных интервалов": "Границы заданных интервалов",
        "Поставка во второй декаде позже": "Поставка во II декаде позже",
        "Пессимистичный": "Пессимистичный сценарий",
        "Оптимистичный": "Оптимистичный сценарий",
    }
    scenarios = sorted(((r["Вариант"], (float(r[amount]) - base) / 1000)
                        for r in rows if r["Вариант"] not in ignore), key=lambda x: -x[1])
    fig, ax = plt.subplots(figsize=(7.1, 5.15))
    fig.subplots_adjust(left=.355, right=.985, top=.98, bottom=.15)
    for i, (label, delta) in enumerate(scenarios):
        ax.barh(i, delta, height=.60, color=GREEN if delta >= 0 else RUST)
        ax.annotate(("+" if delta >= 0 else "") + number(delta), (delta, i),
                    xytext=(3 if delta >= 0 else -3, 0), textcoords="offset points",
                    va="center", ha="left" if delta >= 0 else "right", fontsize=9.6)
    ax.axvline(0, color="#243b48", lw=1)
    ax.set_yticks(range(len(scenarios)), [short_labels.get(label, label) for label, _ in scenarios], fontsize=10)
    limits = [delta for _, delta in scenarios]
    ax.set_xlim(min(0, min(limits))*1.28, max(0, max(limits))*1.57)
    ax.invert_yaxis()
    ax.set_xlabel("Изменение маржинального дохода, тыс. руб.")
    ax.grid(axis="x", color="#dce1e4", lw=.65)
    ax.set_axisbelow(True)
    return fig


def chart_butter(rows):
    groups = {label: sorted((r for r in rows if r["Вариант"] == label),
                             key=lambda r: int(r["Декада"]))
              for label in ["Базовый", "Поставка во второй декаде позже"]}
    fig, ax = plt.subplots(figsize=(7.1, 3.5))
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.17)
    x = np.arange(3)
    for i, (label, values) in enumerate(groups.items()):
        bars = ax.bar(x + (i - .5) * .28, [float(r["Закупка, кг"]) for r in values],
                      width=.26, color=[BLUE, GREEN][i], edgecolor="#344a55", linewidth=.5,
                      hatch=["", "//"][i], label=["Закупка в базовом плане", "Закупка при задержке"][i])
        annotate_bars(ax, bars)
    delayed = groups["Поставка во второй декаде позже"]
    stocks = [float(r["Остаток, кг"]) for r in delayed]
    ax.plot(x, stocks, color=RUST, lw=1.4, marker="D", markersize=5,
            label="Остаток при задержке")
    for pos,value in enumerate(stocks):
        ax.annotate(number(value), (pos, value), xytext=(4, 5), textcoords="offset points",
                    ha="left", fontsize=10, color=RUST)
    ax.set_xticks(x, PERIODS)
    highest = max(stocks + [float(row["Закупка, кг"]) for series in groups.values() for row in series])
    upper = 5 * np.ceil(max(5.0, highest*1.12)/5)
    ax.set_ylim(-upper*.015, upper)
    ax.set_yticks(np.arange(0, upper+1, 5))
    ax.set_ylabel("Масло, кг")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(k) for k in ("Закупка в базовом плане", "Закупка при задержке", "Остаток при задержке")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
              bbox_to_anchor=(.50, 1.01), ncol=2, frameon=False, fontsize=10)
    return fig


def chart_practical_sensitivity(rows):
    fig, ax = plt.subplots(figsize=(7.1, 3.25))
    fig.subplots_adjust(left=.35, right=.985, top=.97, bottom=.22)
    labels = {"Один дополнительный брикет во II декаде": "Ещё 5 кг масла во II декаде",
              "Без внутренних квот масла": "Без внутренних квот масла",
              "Ручная формовка 0,9 мин/шт.": "Ручная формовка, 0,9 мин"}
    values = [float(row["Результат по расходу, руб."]) / 1000 for row in rows]
    for i, (row, value) in enumerate(zip(rows, values)):
        delta = float(row["Изменение к базе, руб."])
        color = BLUE if abs(delta) < .01 else GREEN if delta > 0 else RUST
        ax.barh(i, value, height=.54, color=color)
        ax.annotate(number(value), (value, i), xytext=(4, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=10)
    ax.set_yticks(range(len(rows)), [labels.get(r["Сценарий"], r["Сценарий"]) for r in rows], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values)*1.14)
    ax.set_xlabel("Вклад по расходу сырья, тыс. руб.")
    ax.grid(axis="x", color="#dce1e4", lw=.65)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    family = next((name for name in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
                   if any(font.name == name for font in font_manager.fontManager.ttflist)), "serif")
    plt.rcParams.update({"font.family": family, "font.size": 11.5, "axes.labelsize": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.labelcolor": "#171717", "xtick.major.size": 0, "ytick.major.size": 0,
                         "axes.axisbelow": True, "savefig.facecolor": "white"})
    charts = [("plan", "methods-plan.csv", chart_plan), ("mix", "methods-plan.csv", chart_mix),
              ("capacity", "resources.csv", chart_resources),
              ("sensitivity", "scenarios.csv", chart_sensitivity), ("butter", "butter.csv", chart_butter),
              ("practical-sensitivity", "practical-sensitivity.csv", chart_practical_sensitivity)]
    for name, file_name, draw in charts:
        fig = draw(read_rows(args.results, file_name))
        fig.savefig(args.out / f"{name}.png", dpi=300, metadata={"Software": "matplotlib"})
        plt.close(fig)
    named = args.results / "named-scenarios.json"
    if named.exists():
        manual = json.loads(named.read_text())["manual"]
        fig = plot_matrix(np.array(manual["by_period"]).T)
        fig.savefig(args.out / "manual-plan.png", dpi=300, metadata={"Software": "matplotlib"})
        plt.close(fig)
    print(f"Графики сохранены в {args.out}. Шрифт: {family}.")


if __name__ == "__main__":
    main()
