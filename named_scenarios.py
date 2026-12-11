"""Именованные практические планы отчёта и сопоставимые проверки чувствительности."""
import json
from copy import deepcopy

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from procurement import calendar, lot_size, RAW_IDS, ORDER_COLUMNS, DELIVERY_COLUMNS, INGREDIENT_COLUMNS
from solve_bakery import packaged, summary, X, STORE, T, build_model, write_csv


def october_cycle(data, quotes):
    paper = next(r["unit_price"] for r in quotes["packaging"] if r["id"] == "parchment")
    energy = quotes["energy_reference"]
    return data["process"][1]*paper + energy["kwh_per_cycle"]*energy["price_per_kwh_rub_ex_vat"]


def source_scenario(data, forming, cycle_price, *, quota=None, labour_factor=1, large_box=None):
    inputs = deepcopy(data)
    inputs["process"][3] = cycle_price
    inputs["process"][5] = forming
    if quota is not None:
        inputs["resources"][4,1] = quota
    inputs["resources"][1] *= labour_factor
    if large_box is not None:
        inputs["items"][inputs["pack_groups"]==4,4] = large_box
    return inputs


def solve_plan(inputs, pack):
    m = build_model(inputs, {})
    diagnostics = {}
    x = packaged(m, pack, m.costs[STORE-1], diagnostics=diagnostics)
    plan = summary(m,x)
    plan["solver"] = diagnostics
    plan["forming"] = float(inputs["process"][5])
    plan["cycle_price"] = float(m.cycle_energy)
    plan["resources"] = [dict(name=name, capacity=cap, used=used, slack=cap-used)
                         for name,cap,used in zip(m.names,m.capacity,m.limits@x)]
    margin = plan["economic"]
    if abs(margin-diagnostics["upper_bound"]) > 1e-5:
        raise ArithmeticError("Результат не совпадает с верхней оценкой MIP.")
    return plan


def financials(inputs, plan, raw):
    points = np.array(plan["by_branch"])
    sales = float(points.sum(axis=(0,1)) @ inputs["items"][:,3])
    packaging = float(points.sum(axis=(0,1)) @ inputs["items"][:,4])
    pickup = float(points.sum(axis=(0,2)) @ inputs["delivery"])
    baking = sum(plan["cycles"]) * plan["cycle_price"]
    economic = sales-packaging-pickup-baking-plan["holding"]-raw["ingredient_consumed"]
    if abs(economic - plan["economic"]) > 1e-5:
        raise ArithmeticError("Пересчёт по выручке и статьям затрат расходится с моделью.")
    return dict(revenue=sales, packaging=packaging, pickup=pickup, baking=baking,
                ingredients_bought=raw["ingredient_cash"], ingredients_used=raw["ingredient_consumed"],
                closing_ingredients=raw["ingredient_end"], cash_all_ingredients=raw["cash_all_ingredients"])


def integrality_steps(model, pack):
    # Во всех вариантах последний остаток масла оценивается по цене закупки.
    c = model.costs.copy()
    c[-1] -= model.costs[STORE-1]
    steps = []
    for name,boxes,bricks in [("Все величины делимы",False,False),
                               ("Целые наборы",True,False),("Целые наборы и брикеты",True,True)]:
        scale = np.ones(len(c))
        if bricks:
            scale[X:STORE] = pack
        r = milp(c*scale, integrality=np.r_[np.full(X,int(boxes)),np.full(T,int(bricks)),np.zeros(T)],
                 bounds=Bounds(model.low/scale,model.high/scale),
                 constraints=[LinearConstraint(model.limits*scale,-np.inf,model.capacity),
                              LinearConstraint(model.balances*scale,0,0)],options={"mip_rel_gap":0})
        if not r.success:
            raise RuntimeError(r.message)
        steps.append([name,float(-r.fun)])
    final = summary(model, packaged(model,pack,model.costs[STORE-1]))
    steps.append(["Целые наборы, брикеты и циклы",final["economic"]])
    return [[name, value, steps[i-1][1]-value if i else 0] for i,(name,value) in enumerate(steps)]


def export(data, quotes, out):
    pack = lot_size(quotes["rows"][RAW_IDS.index("butter")])
    cycle = october_cycle(data,quotes)
    original = data["process"][3]
    fast = data["process"][5]
    normal = data.get("manual_forming",0.9)
    cases = [
        ("manual","Основной ручной план",normal,cycle,1),
        ("stress","Ручная формовка за 1 минуту",1,cycle,1),
        ("accelerated","Ускоренная вырубка при исходной цене загрузки",fast,original,1),
        ("labour90","Ручной план при уменьшении фонда труда на 10%",normal,cycle,.9)]
    result = {}
    for key,label,forming,price,labour_factor in cases:
        inputs = source_scenario(data,forming,price,labour_factor=labour_factor)
        plan = solve_plan(inputs,pack)
        raw = calendar(inputs,quotes,plan)
        plan.update(label=label,deliveries=[r[1] for r in raw["delivery"]],
                    delivery_ok=raw["feasible"],delivery_status="самостоятельная доставка" if raw["feasible"] else "требуется согласовать сборный заказ",
                    **financials(inputs,plan,raw))
        result[key] = plan
        for name,header,value in [("orders",ORDER_COLUMNS,raw["orders"]),("ingredients",INGREDIENT_COLUMNS,raw["ingredients"]),
                                  ("delivery",DELIVERY_COLUMNS,raw["delivery"])]:
            write_csv(out/f"{key}-{name}.csv",header,value)
    (out/"named-scenarios.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    headers = ["Сценарий","Наборы","Фигурки","Выручка","Сырьё по расходу","Сырьё к оплате","Стоимость конечного запаса",
               "Вклад по расходу","Денежный вклад","Статус доставки","Статус HiGHS","Разрыв MIP","Верхняя оценка"]
    rows = [[p[k] for k in ("label","boxes","pieces","revenue","ingredients_used","ingredients_bought","closing_ingredients","economic","cash_all_ingredients","delivery_status")] +
            [p["solver"][k] for k in ("status","mip_gap","upper_bound")] for p in result.values()]
    write_csv(out/"named-finance.csv",headers,rows)
    rows = []
    cap = data["resources"][4,1]
    for forming in (fast,.75,normal,1):
        new_cap = (np.floor(cap/pack)+1)*pack
        a = solve_plan(source_scenario(data,forming,cycle,quota=cap),pack)
        b = solve_plan(source_scenario(data,forming,cycle,quota=new_cap),pack)
        rows.append([forming,cap,new_cap,a["boxes"],b["boxes"],a["economic"],b["economic"],b["economic"]-a["economic"]])
    write_csv(out/"speed-quota.csv",["Мин/шт.","Квота до, кг","Квота после, кг","Наборы до","Наборы после","Вклад до, руб.","Вклад после, руб.","Изменение, руб."],rows)
    write_csv(out/"integrality-steps.csv",["Условия ускоренного сценария","Вклад, руб.","Потеря на шаге, руб."],
              integrality_steps(build_model(data,{}),pack))
    rows = []
    for form,price in [(fast,original),(normal,cycle)]:
        for box_price in [80,83]:
            p = solve_plan(source_scenario(data,form,price,large_box=box_price),pack)
            rows.append([form,price,box_price,p["boxes"],p["mix"][4],p["mix"][5],p["economic"]])
    write_csv(out/"box-cost.csv",["Мин/шт.","Цена цикла, руб.","Коробка L, руб.","Наборы","Средние","Большие","Вклад, руб."],rows)
    nominal = result["manual"]
    m = build_model(source_scenario(data,1,cycle),{})
    same = np.r_[np.array(nominal["by_branch"]).ravel(),nominal["q"],nominal["stock"]]
    rows = [[name,cap,used,max(0,used-cap)] for name,cap,used in zip(m.names,m.capacity,m.limits@same) if "Труд" in name]
    write_csv(out/"fixed-manual-labour.csv",["Труд на фиксированный ручной план при 1 мин/шт.","Фонд, мин","Расход, мин","Превышение, мин"],rows)
    print(f"Основной ручной план: выпуск {nominal['boxes']:.0f}, фигурок {nominal['pieces']:.0f}. Вклад {nominal['economic']:.2f} руб. по расходу, {nominal['cash_all_ingredients']:.2f} руб. после оплаты партий.")
