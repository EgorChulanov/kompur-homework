"""Построить двумерное сечение полной непрерывной задачи и лист для Excel Solver."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from solve_bakery import load_inputs, build_model, solve


def section(model, optimum):
    indices = [34, 35]  # III декада, вторая точка, наборы 5 и 6
    pair = optimum[indices]
    oil = model.butter_per_set[-2:]
    limits = [
        ("Минимум средних", -1, 0, -model.low[34]),
        ("Спрос на средние", 1, 0, model.high[34]),
        ("Минимум больших", 0, -1, -model.low[35]),
        ("Спрос на большие", 0, 1, model.high[35]),
        ("Масло, кг", *oil, oil @ pair + optimum[-1]),
    ]
    for name, row, cap in zip(model.names, model.limits, model.capacity):
        coeff = row[indices]
        if np.any(coeff):
            limits.append((name, *coeff, cap - row @ optimum + coeff @ pair))
    slopes = -model.costs[indices] + model.costs[-1] * oil
    constant = -model.costs @ optimum - slopes @ pair
    return limits, slopes, constant


def vertices(limits):
    rows = np.array([r[1:] for r in limits])
    points = []
    for i, j in combinations(range(len(rows)), 2):
        pair = rows[[i, j]]
        if abs(np.linalg.det(pair[:, :2])) < 1e-10:
            continue
        p = np.linalg.solve(pair[:, :2], pair[:, 2])
        if np.all(rows[:, :2] @ p <= rows[:, 2] + 1e-7):
            points.append(p)
    points = np.unique(np.round(points, 10), axis=0)
    angles = np.arctan2(*(points - points.mean(axis=0)).T[::-1])
    return points[np.argsort(angles)]


def plot_region(points, limits, slopes, best, filename):
    fig, ax = plt.subplots(figsize=(7.4, 4.25), layout="constrained")
    a,b,cap=limits[4][1:]
    xx = np.linspace(0, 44)
    ax.fill(*points.T, color="#dce9ec", label="Допустимые сочетания")
    ax.plot(xx, (cap-a*xx)/b, color="#286c73", lw=2, label="Остаток масла")
    ax.axvline(-limits[0][3], color="#68747f", lw=1)
    ax.axvline(limits[1][3], color="#68747f", lw=1)
    ax.axhline(-limits[2][3], color="#68747f", lw=1)
    ax.axhline(limits[3][3], color="#68747f", lw=1)
    at = slopes @ best
    ax.plot(xx, (at - 2400 - slopes[0]*xx)/slopes[1], ls="--", lw=1.2, color="#80562d", label="Линия равного дохода ниже оптимума")
    ax.scatter(*points.T, s=19, color="#2c4c5c", zorder=4)
    ax.scatter(*best, s=54,color="#a14232", zorder=5)
    ax.annotate(f"Оптимум ({best[0]:.3f}; {best[1]:g})".replace(".", ","), xy=best, xytext=(11,21),arrowprops={"arrowstyle":"->","color":"#a14232"},color="#7c3125",fontsize=10)
    ax.set(xlim=(0,44), ylim=(0,25), xlabel="Средние наборы по 12 штук, x",ylabel="Большие наборы по 18 штук, y")
    ax.grid(alpha=.15)
    ax.legend(loc="upper right", fontsize=7.8,frameon=False)
    fig.savefig(filename,dpi=210)
    plt.close(fig)


def excel_sheet(limits, slopes, constant, filename):
    book=Workbook()
    ws=book.active
    ws.title="Сечение"
    ws.append(["Районная точка, III декада. Непрерывная модель"])
    ws.append(["Набор","Средний, x","Большой, y"])
    ws.append(["Выпуск, наборов",5,2])
    ws.append(["Прирост дохода, руб.",*slopes])
    ws.append(["Постоянная часть, руб.",constant])
    ws.append(["Доход за месяц, руб.","=B5+SUMPRODUCT(B3:C3,B4:C4)"])
    ws.append(["Ограничение","При x","При y","Расход","Предел","Резерв"])
    for i,r in enumerate(limits,8):
        ws.append([*r[:3],f"=SUMPRODUCT($B$3:$C$3,B{i}:C{i})",r[3],f"=E{i}-D{i}"])
    last=7+len(limits)
    ws.append([])
    ws.append(["В Excel выберите вкладку «Данные», затем «Поиск решения»."])
    ws.append(["Максимум B6. Изменяемые ячейки B3:C3. Метод «Симплекс LP»."])
    ws.append([f"Одно групповое ограничение: D8:D{last} ≤ E8:E{last}."])
    ws.append(["Начальный план (5, 2) допустим. В окне результата выберите «Результаты» и «Устойчивость»."])
    ws.append(["Контроль: x = 27,09375, y = 17. Доход за весь месяц 449 736,71 руб."])
    ws.append(["Остальные отгрузки и закупки фиксированы. Конечный остаток пересчитывается."])
    for c,width in zip("ABCDEF",(39,16,16,18,18,18)):
        ws.column_dimensions[c].width=width
    for c in ['B3','C3']:ws[c].fill=PatternFill('solid',fgColor='FFE48A')
    for c in ['B6']+[f'D{i}' for i in range(8,last+1)]:ws[c].fill=PatternFill('solid',fgColor='C9E9C9')
    for row in (1,2,7):
        for c in ws[row]:
            c.font=Font(name="Calibri", size=11, bold=True,color="233C50")
    for row in ws.iter_rows(min_row=3,max_row=last,min_col=2,max_col=6):
        for c in row:c.number_format='#,##0.0000'
    ws.freeze_panes="B8"
    book.save(filename)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook',type=Path)
    parser.add_argument('--figure',type=Path,default=Path('figures/feasible-region.png'))
    parser.add_argument('--excel',type=Path,default=Path('bakery-graph.xlsx'))
    args=parser.parse_args()
    model=build_model(load_inputs(args.workbook),{})
    result=solve(model)
    limits,slopes,constant=section(model,result.x)
    points=vertices(limits)
    best=points[np.argmax(points @ slopes)]
    assert np.allclose(best,result.x[[34,35]]) and np.isclose(constant+slopes@best,-result.fun)
    args.figure.parent.mkdir(parents=True,exist_ok=True)
    plot_region(points,limits,slopes,best,args.figure)
    excel_sheet(limits,slopes,constant,args.excel)
    for p in points: print(*p,round(constant+slopes@p,2))
    print('Коэффициенты:',slopes,'постоянная:',constant,'масло:',limits[4])
if __name__=='__main__':main()
