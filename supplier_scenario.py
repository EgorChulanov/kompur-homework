"""Сценарий цен поставщиков и ведомость расхода сырья целого базового плана."""
import argparse
import csv
from math import ceil
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from openpyxl import load_workbook

from solve_bakery import X, J, T, I, STORE, build_model, load_inputs, solve, verify, write_csv


# Строки 5–14 книги. Первое название используют открытые данные и выходные CSV,
# второе, если есть, взято из расчётной книги с полной номенклатурой.
RECIPE_LABELS = [
    ("Мука", "Мука пшеничная в/с"),
    ("Сливочное масло", "Масло сливочное 82,5%"),
    ("Тростниковый сахар", "Сахар тростниковый"),
    ("Мёд",), ("Желток", "Желток яичный"), ("Имбирь молотый",),
    ("Корица", "Корица молотая"), ("Мускатный орех", "Мускатный орех молотый"),
    ("Сода",), ("Соль",),
]


def read_recipe_labels(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        labels = book["Данные"].iter_rows(min_row=5, max_row=14, max_col=1, values_only=True)
        for index, (row, aliases) in enumerate(zip(labels, RECIPE_LABELS, strict=True), start=5):
            if row[0] not in aliases:
                raise ValueError(f"В ячейке A{index} ожидалось «{aliases[0]}», получено «{row[0]}».")
    finally:
        book.close()
    return [aliases[0] for aliases in RECIPE_LABELS]


def supplies(data, whole_solution):
    sets = whole_solution.x[:X].reshape(T, J, I).sum(axis=(0, 1))
    items = data["items"]
    pieces = items[:, :2].sum(axis=1)
    dough_kg = sets @ (items[:, :2] @ data["unit"]) / 1000
    recipe = data["recipe"][:, 0]
    ingredients = dough_kg * recipe / recipe.sum()
    glazed = sets @ (pieces * items[:, 2])
    return ingredients, glazed


def solve_with_butter_packs(model, pack_kg):
    # В этих трёх координатах решатель выбирает целое число брикетов.
    # Возвращаем ответ в исходных единицах, где q измеряется в килограммах.
    scale = np.ones_like(model.costs)
    scale[X:STORE] = pack_kg
    integrality = np.r_[np.ones(STORE), np.zeros(T)]
    result = milp(model.costs * scale, integrality=integrality,
                  bounds=Bounds(model.low / scale, model.high / scale),
                  constraints=[LinearConstraint(model.limits * scale, -np.inf, model.capacity),
                               LinearConstraint(model.balances * scale, 0, 0)],
                  options={"mip_rel_gap": 0.0})
    if not result.success:
        raise RuntimeError(result.message)
    if np.max(np.abs(result.x[:STORE] - np.rint(result.x[:STORE]))) > 1e-6:
        raise ArithmeticError("Выпуск или число брикетов оказалось дробным.")
    result.x *= scale
    verify(model, result.x, result.fun)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--quotes", type=Path, default=Path("data/supplier-quotes.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = load_inputs(args.workbook)
    names = read_recipe_labels(args.workbook)
    with args.quotes.open(encoding="utf-8-sig", newline="") as src:
        quotes = list(csv.DictReader(src, delimiter=";"))
    quote_by_name = {}
    base = build_model(data, {})
    base_lp, base_whole = solve(base), solve(base, whole=True)
    used, glazed = supplies(data, base_whole)
    materials = []
    for row in quotes:
        name = row["Ингредиент"]
        if name in quote_by_name or name not in names:
            raise ValueError(f"Неизвестный или повторяющийся ингредиент: {name}")
        idx = names.index(name)
        if row["Ячейка"] != f"C{5+idx}":
            raise ValueError(f"Не совпало название сырья и адрес в Excel: {name}")
        lot = float(row["Размер партии, кг"])
        price = float(row["Цена партии, руб."])
        if lot <= 0 or price <= 0:
            raise ValueError(f"Цена и масса партии должны быть положительными: {name}")
        quote_by_name[name] = (lot, price)
        data["recipe"][idx, 1] = price / lot
        if idx == 1:  # Масло в целевой функции оплачивается в момент закупки.
            data["resources"][3, :] = price / lot
    for name, usage in zip(names, used):
        if name in quote_by_name:
            lot, price = quote_by_name[name]
            lots = ceil(usage / lot - 1e-10)
            materials.append([name, usage, lot, lots, lot*lots-usage, price*lots, (price/lot)*usage])
        else:
            materials.append([name, usage, "", "", "", "", ""])
    powder_g, sprinkle_g = data["process"][7], data["process"][10]
    materials += [["Сахарная пудра", glazed*powder_g/1000, "", "", "", "", ""],
                  ["Кондитерская посыпка", glazed*sprinkle_g/1000, "", "", "", "", ""]]
    model = build_model(data, {})
    market_lp, market_whole = solve(model), solve(model, whole=True)
    butter_pack = quote_by_name[names[1]][0]
    market_packs = solve_with_butter_packs(model, butter_pack)
    rows, purchasing, item_plan = [], [], []
    for label, solution, orig in [
            ("Непрерывный", market_lp, base_lp),
            ("Целые наборы", market_whole, base_whole),
            ("Целые наборы и брикеты масла", market_packs, base_whole)]:
        amounts = solution.x[:X].reshape(T, J, I)
        for t, by_point in enumerate(amounts):
            buying, stock = solution.x[X+t], solution.x[STORE+t]
            consumed = by_point.sum(axis=0) @ model.butter_per_set
            purchasing.append([label, t+1, buying, consumed, stock])
            for j, items in enumerate(by_point):
                item_plan.append([label, t+1, j+1, *items])
        delta = orig.fun - solution.fun
        rows.append([label, "Базовый ЛП" if label == "Непрерывный" else "Базовые целые наборы, масло на вес",
                     -orig.fun, -solution.fun, delta, 100*delta/(-orig.fun),
                     amounts.sum(), amounts.sum(axis=(0,1)) @ model.cookies])
        print(f"{label}: маржинальный доход {-solution.fun:.2f} руб., изменение {delta:+.2f} руб.")
    write_csv(args.out/"supplier-scenario.csv",
              ["Модель", "База сравнения", "Доход на базовых ценах, руб.", "Доход по предложениям, руб.",
               "Изменение, руб.", "Изменение, %", "Наборы", "Пряники, шт."], rows)
    write_csv(args.out/"supplier-purchases.csv",
              ["Модель", "Декада", "Закупка масла, кг", "Расход масла, кг", "Остаток масла, кг"],
              purchasing)
    write_csv(args.out/"supplier-plan.csv",
              ["Модель", "Декада", "Точка", *[f"Набор {i}" for i in range(1, I+1)]], item_plan)
    write_csv(args.out/"ingredient-needs.csv",
              ["Материал", "Расход целого базового плана, кг", "Номинальная фасовка, кг",
               "Полных партий на месяц", "Переходящий остаток при заказе, кг",
               "Платёж за полные партии, руб.", "Стоимость расхода по предложениям, руб."], materials)


if __name__ == "__main__":
    main()
