"""Проверка модели по исходным данным из Excel. Запуск описан в README.md."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


T, J, I = 3, 2, 6
X = T * J * I
VARIABLES = X + 2 * T  # 36 наборов, 3 закупки, 3 вычисляемых остатка
STORE = X + T
SCENARIOS = [
    ("Базовый", {}),
    ("Поставка во второй декаде позже", {"delay": 0.5}),
    ("Цены −10%, спрос +8%", {"price": 0.9, "demand": 1.08}),
    ("Цены +10%, спрос −8%", {"price": 1.1, "demand": 0.92}),
    ("Время декораторов +20%", {"decoration": 1.2}),
    ("Масло +30%", {"butter": 1.3}),
    ("Мёд +30%", {"honey": 1.3}),
    ("Спрос −30%", {"demand": 0.7}),
    ("Спрос +30%", {"demand": 1.3}),
    ("Минуты печи −20%", {"oven": 0.8}),
    ("Коробки M и L −70%", {"large_boxes": 0.3}),
    ("Пессимистичный", {"butter": 1.3, "price": 0.9, "demand": 0.8,
                        "oven": 0.8, "decoration": 0.8, "delay": 0.5}),
    ("Оптимистичный", {"demand": 1.2, "oven": 1.2, "decoration": 1.2}),
    ("Худшая точка заданных интервалов", {"price": 0.9, "butter": 1.3, "honey": 1.3,
                                         "work_norm": 1.1, "capacity": 0.9, "demand": 0.8}),
]


def load_inputs(workbook):
    wb = load_workbook(workbook, data_only=True, read_only=False)
    ws = wb["Данные"]

    def block(row, column, rows, columns):
        values = [[ws.cell(r, c).value for c in range(column, column + columns)]
                  for r in range(row, row + rows)]
        array = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"В листе «Данные» отсутствует число в блоке {ws.cell(row,column).coordinate}.")
        return array

    # Ранние книги без столбца кодов использовали фиксированное соответствие наборам.
    pack_groups = (np.array([1, 1, 2, 2, 3, 4])
                   if all(ws.cell(r, 8).value is None for r in range(41, 47))
                   else block(41, 8, I, 1).ravel())
    inputs = {
        "recipe": block(5, 2, 10, 2),
        "unit": block(22, 2, 2, 1).ravel(),
        "process": block(24, 2, 12, 1).ravel(),
        "holding": block(37, 2, 1, 1).item(),
        "items": block(41, 2, I, 6),
        "pack_groups": pack_groups,
        "resources": block(50, 2, 11, T),
        "delivery": block(62, 2, J, 1).ravel(),
        "demand": np.stack([block(r,2,I,J).T for r in (68,77,86)]),
        "orders": np.stack([block(r,5,I,J).T for r in (68,77,86)]),
    }
    # В полной книге эти параметры можно редактировать. Ранние версии
    # содержат только расчётную ставку сока в рублях на фигурку.
    for row,key in [(94,"lemon_ml"),(95,"yolk_kg"),(96,"manual_forming"),
                    (97,"electricity_tariff"),(98,"cycle_kwh"),(99,"manual_cycle")]:
        if ws.cell(row, 2).value is not None:
            inputs[key] = block(row, 2, 1, 1).item()
    if "Поставщики" in wb.sheetnames:
        supplier = wb["Поставщики"]
        if supplier["H3"].data_type == "n" and supplier["H3"].value is not None:
            inputs["supplier_lots"] = np.array([supplier.cell(r, 8).value for r in range(3,16)], dtype=float)
            inputs["supplier_prices"] = np.array([supplier.cell(r, 4).value for r in range(3,16)], dtype=float)
    wb.close()
    if not np.all(np.isin(inputs["pack_groups"], [1, 2, 3, 4])):
        raise ValueError("Коды упаковки в Данные!H41:H46 должны быть целыми числами от 1 до 4.")
    return inputs


@dataclass
class Model:
    costs: np.ndarray
    limits: np.ndarray
    capacity: np.ndarray
    balances: np.ndarray
    low: np.ndarray
    high: np.ndarray
    names: list
    cookies: np.ndarray
    butter_per_set: np.ndarray
    oven_minutes: np.ndarray
    cycle_minutes: float
    cycle_capacity: float
    cycle_energy: float


def build_model(data, changes):
    factor = lambda name: changes.get(name, 1.0)
    masses, prices = data["recipe"].T.copy()
    prices[3] *= factor("honey")
    numerator = np.delete(masses * prices, 1).sum()  # масло оплачивается при закупке
    kg_batch = masses.sum()
    cookies = data["items"][:, :2].sum(axis=1)
    dough_g = data["items"][:, :2] @ data["unit"]
    glazed, selling, box_cost, pack_minutes = data["items"][:, 2:].T
    (per_tray, trays, duration, energy, mixing, forming, painting,
     sugar_g, sugar_price, lemon, sprinkle_g, sprinkle_price) = data["process"]
    cycle_capacity = per_tray * trays
    per_cookie = sugar_g / 1000 * sugar_price + lemon + sprinkle_g / 1000 * sprinkle_price
    unit_cost = dough_g / (1000 * kg_batch) * numerator + glazed * cookies * per_cookie
    unit_cost += box_cost + cookies * energy / cycle_capacity
    oil = dough_g / (1000 * kg_batch) * masses[1]
    oven_norm = cookies * duration / cycle_capacity
    paint_norm = glazed * cookies * painting
    labour_norm = dough_g / (1000 * kg_batch) * mixing + cookies * forming + paint_norm + pack_minutes
    norms = np.array([oven_norm, labour_norm, paint_norm]) * factor("work_norm")
    resource = data["resources"].copy()
    purchase_price = resource[3].copy() * factor("butter")
    resource *= factor("capacity")
    resource[0] *= factor("oven")
    resource[2] *= factor("decoration")
    resource[9:11] *= factor("large_boxes")
    delayed = resource[4, 1] * changes.get("delay", 0.0)
    resource[4, 1] -= delayed
    resource[4, 2] += delayed
    gross = selling * factor("price") - unit_cost - data["delivery"][:, None]
    costs = np.r_[-np.tile(gross.ravel(), T), purchase_price, np.full(T, data["holding"])]

    rows, capacities, names = [], [], []
    def add_limit(t, name, factors, capacity, point=None):
        row = np.zeros(VARIABLES)
        by_point = row[:X].reshape(T, J, I)
        if point is None:
            by_point[t] = factors
        else:
            by_point[t, point] = factors
        rows.append(row)
        capacities.append(capacity)
        names.append(f"{t+1}. {name}")

    balances = np.zeros((T, VARIABLES))
    for t in range(T):
        for k, label in enumerate(["Печь, мин", "Труд, мин", "Роспись, мин"]):
            add_limit(t, label, norms[k], resource[k,t])
        for k, label in enumerate(["пакет", "S", "M", "L"]):
            add_limit(t, "Упаковка "+label, (data["pack_groups"] == k + 1).astype(float), resource[7+k,t])
        for j in range(J):
            add_limit(t, f"Выдача точки {j+1}, наборов", np.ones(I), resource[5+j,t], point=j)
        # Расход + остаток текущий - закупка - остаток предыдущий = 0.
        balances[t, :X].reshape(T,J,I)[t] = oil
        balances[t, X+t] = -1
        balances[t, STORE+t] = 1
        if t:
            balances[t, STORE+t-1] = -1

    demand = np.round(data["demand"] * factor("demand"))
    orders = data["orders"]  # минимальные обязательства одинаковы во всех сравнениях
    if np.any(orders > demand):
        raise ValueError("Сценарный спрос ниже зарезервированного минимума. Уточните совместимость исходных данных.")
    lower = np.r_[orders.ravel(), np.zeros(2*T)]
    upper = np.r_[demand.ravel(), resource[4], np.full(T, np.inf)]
    return Model(costs, np.array(rows), np.array(capacities), balances, lower, upper,
                 names, cookies, oil, resource[0], duration*factor("work_norm"), cycle_capacity, energy)


def solve(m, whole=False):
    if whole:
        r = milp(m.costs, integrality=np.r_[np.ones(X), np.zeros(2*T)],
                 bounds=Bounds(m.low, m.high), options={"mip_rel_gap": 0.0},
                 constraints=[LinearConstraint(m.limits, -np.inf, m.capacity),
                              LinearConstraint(m.balances, 0, 0)])
    else:
        r = linprog(m.costs, A_ub=m.limits, b_ub=m.capacity, A_eq=m.balances,
                    b_eq=np.zeros(T), bounds=list(zip(m.low, m.high)), method="highs-ds")
    if not r.success:
        raise RuntimeError(r.message)
    verify(m, r.x, r.fun)
    return r


def verify(m, x, cost):
    tol = 1e-6
    if (np.max(np.abs(m.balances @ x)) > tol or np.max(m.limits @ x-m.capacity) > tol or
        np.any(x < m.low-tol) or np.any(x > m.high+tol) or abs(m.costs @ x-cost) > tol):
        raise ArithmeticError("Нарушена допустимость плана или не сходится целевая функция.")


def packaged(m, pack_kg, closing_price, *, diagnostics=None):
    """Целые наборы, брикеты и циклы. Результат начисления включает оценку конечного запаса."""
    n=len(m.costs)
    scale=np.ones(n)
    scale[X:STORE]=pack_kg
    costs=m.costs.copy()
    costs[STORE+T-1]-=closing_price
    # Для каждого набора отменяем пропорциональную оценку цикла и начисляем фактические загрузки.
    costs[:X] -= np.tile(m.cookies/m.cycle_capacity*m.cycle_energy,T*J)
    objective=np.r_[costs*scale,np.full(T,m.cycle_energy)]
    oven=np.zeros((T,n+T))
    for t in range(T):
        oven[t,:X].reshape(T,J,I)[t]=m.cookies
        oven[t,n+t]=-m.cycle_capacity
    limits=np.pad(m.limits*scale,((0,0),(0,T)))
    balances=np.pad(m.balances*scale,((0,0),(0,T)))
    r=milp(objective, integrality=np.r_[np.ones(STORE),np.zeros(T),np.ones(T)],
           bounds=Bounds(np.r_[m.low/scale,np.zeros(T)],np.r_[m.high/scale,np.floor(m.oven_minutes/m.cycle_minutes)]),
           constraints=[LinearConstraint(limits,-np.inf,m.capacity),LinearConstraint(balances,0,0),
                        LinearConstraint(oven,-np.inf,0)],options={"mip_rel_gap":0.0})
    if not r.success:
        raise RuntimeError(r.message)
    if diagnostics is not None:
        diagnostics.update(success=bool(r.success), status=int(r.status), message=r.message,
                           mip_gap=float(r.mip_gap), upper_bound=float(-r.mip_dual_bound),
                           nodes=int(r.mip_node_count))
    x=r.x[:n]*scale
    verify(m,x,m.costs @ x)
    if np.max(abs(r.x[:STORE]-np.rint(r.x[:STORE])))>1e-6 or np.max(abs(r.x[n:]-np.rint(r.x[n:])))>1e-6:
        raise ArithmeticError("Нарушена целочисленность практического плана.")
    output=summary(m,x)
    if abs(output["economic"]+r.fun) > 1e-5 and closing_price:
        raise ArithmeticError("Конечный запас учтён неверно.")
    if abs(output["cash"]+r.fun) > 1e-5 and not closing_price:
        raise ArithmeticError("Не сходится кассовая цель.")
    return x


def summary(m,x):
    boxes=x[:X].reshape(T,J,I)
    pieces=boxes.sum(axis=1) @ m.cookies
    q=x[X:STORE]
    s=x[STORE:]
    cycle=np.ceil(pieces/m.cycle_capacity-1e-9)
    correction=(cycle-pieces/m.cycle_capacity).sum()*m.cycle_energy
    model_z=float(-m.costs @ x)
    cash=model_z-correction
    return dict(z=model_z,cash=cash,economic=cash+s[-1]*m.costs[STORE-1],
                equity=s[-1]*m.costs[STORE-1],cycle_extra=float(correction),
                boxes=float(boxes.sum()),pieces=float(pieces.sum()),mix=boxes.sum(axis=(0,1)).tolist(),
                by_period=boxes.sum(axis=1).tolist(),by_branch=boxes.tolist(),q=q.tolist(),stock=s.tolist(),
                butter_use=(boxes.sum(axis=1)@m.butter_per_set).tolist(),cycles=np.rint(cycle).astype(int).tolist(),
                oven_minutes=(cycle*m.cycle_minutes).tolist(),holding=float(m.costs[STORE:] @ s),
                procurement=float(m.costs[X:STORE] @ q))


def round_robin(m):
    # Внутри декады перебираем точки и виды по порядку, добавляя один набор.
    # Для этого правила покупка масла покрывает расход своей декады, без переноса.
    x = m.low.copy()
    groups = x[:X].reshape(T, J, I)
    x[X:STORE] = groups.sum(axis=1) @ m.butter_per_set
    verify(m, x, m.costs @ x)
    for t in range(T):
        while True:
            added = False
            for j in range(J):
                for i in range(I):
                    candidate = x.copy()
                    candidate[:X].reshape(T,J,I)[t,j,i] += 1
                    candidate[X+t] += m.butter_per_set[i]
                    if np.all(candidate <= m.high+1e-8) and np.all(m.limits @ candidate <= m.capacity+1e-8):
                        x[:] = candidate
                        added = True
            if not added:
                break
    verify(m, x, m.costs @ x)
    return x


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";", lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([f"{(0 if abs(v) < 0.000000005 else v):.8f}".rstrip("0").rstrip(".") or "0"
                             if isinstance(v,(float,np.floating)) else v for v in row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Путь к файлу Excel с листом Данные")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Папка результатов")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_inputs(args.workbook)
    scenarios, plans, budgets, resources = [], [], [], []
    def record(label, x, model):
        boxes = x[:X].reshape(T,J,I)
        income = -(model.costs @ x)
        pieces = boxes.sum((0,1)) @ model.cookies
        margin = -model.costs[:X] @ x[:X]
        purchasing = model.costs[X:STORE] @ x[X:STORE]
        storage = model.costs[STORE:] @ x[STORE:]
        scenarios.append([label, income, boxes.sum(), pieces, x[X:STORE].sum(), margin, purchasing, storage])
        for t in range(T):
            for j in range(J):
                plans.append([label, t+1, j+1, *boxes[t,j]])
            budgets.append([label, t+1, x[X+t], boxes[t].sum(0) @ model.butter_per_set, x[STORE+t]])
    for label, changes in SCENARIOS:
        model = build_model(data, changes)
        solution = solve(model)
        record(label, solution.x, model)
    model = build_model(data, {})
    lp = solve(model)
    integer = solve(model, whole=True)
    record("Целый оптимум", integer.x, model)
    record("Правило кругового приёма", round_robin(model), model)
    for k, (name, cap) in enumerate(zip(model.names,model.capacity)):
        used = model.limits[k] @ lp.x
        delta = 0.001
        model.capacity[k] += delta
        changed = solve(model)
        model.capacity[k] -= delta
        resources.append([name,cap,used,cap-used,-lp.ineqlin.marginals[k],(lp.fun-changed.fun)/delta])
    # Если даже выпуск по потолку спроса не исчерпывает ресурс, он избыточен при данном спросе.
    structural=[]
    for k,name in enumerate(model.names):
        cap=model.capacity[k]
        maximum=model.limits[k,:X] @ model.high[:X]
        used=model.limits[k] @ lp.x
        structural.append([name,cap,maximum,used,"Да" if maximum<=cap+1e-8 else "Нет"])
    write_csv(args.out/"resource-check.csv",["Ресурс","Лимит","Максимум по спросу","Расход в ЛП","Спрос сам гарантирует лимит"],structural)
    supply_sensitivity=[]
    for t in range(T):
        marginal=-lp.upper.marginals[X+t]
        delta=.001
        model.high[X+t]+=delta
        changed=solve(model)
        model.high[X+t]-=delta
        supply_sensitivity.append([t+1,model.high[X+t],lp.x[X+t],marginal,(lp.fun-changed.fun)/delta])
    write_csv(args.out/"butter-shadow.csv",["Декада","Лимит масла, кг","Закупка по ЛП, кг","Теневая цена, руб./кг","Проверка +0,001 кг"],supply_sensitivity)
    upper_mask = np.isfinite(model.high)
    dual = (model.capacity @ lp.ineqlin.marginals + model.low @ lp.lower.marginals
            + model.high[upper_mask] @ lp.upper.marginals[upper_mask])
    if not np.isclose(dual, lp.fun, atol=1e-5, rtol=0):
        raise ArithmeticError("Двойственная оценка отличается от прямого оптимума.")
    write_csv(args.out/"scenarios.csv", ["Вариант","Маржинальный доход, руб.","Наборы","Печенье, шт.",
                     "Закупка масла, кг","Вклад до масла и хранения, руб.","Закупки, руб.","Хранение, руб."], scenarios)
    write_csv(args.out/"plan.csv", ["Вариант","Декада","Точка",*[f"Набор {i}" for i in range(1,I+1)]], plans)
    write_csv(args.out/"butter.csv", ["Вариант","Декада","Закупка, кг","Расход, кг","Остаток, кг"], budgets)
    write_csv(args.out/"resources.csv", ["Ресурс","Лимит","Расход","Свободно","Теневая цена","Изменение цели / 0.001"],resources)
    batches = integer.x[:X].reshape(T,J,I).sum(axis=1) @ model.cookies / model.cycle_capacity
    cycles = np.ceil(batches-1e-9)
    print(f"ЛП: {-lp.fun:.2f} руб. Двойственная задача: {-dual:.2f} руб.")
    print(f"Целые наборы: {-integer.fun:.2f} руб. Разрыв оценки решателя: {integer.mip_gap:.2g}.")
    for t, n in enumerate(cycles):
        print(f"Декада {t+1}: {int(n)} циклов, {n*model.cycle_minutes:.0f} из {model.oven_minutes[t]:.0f} минут печи.")
    print(f"Поправка затрат для выполнения этого целого плана целыми циклами: {(cycles-batches).sum()*model.cycle_energy:.2f} руб.")
    print("Таблицы:", args.out.resolve())


if __name__ == "__main__":
    main()
