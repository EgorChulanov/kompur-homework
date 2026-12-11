"""Проверка правил планирования, фасовки, округления циклов и оборотных запасов."""
import argparse
import json
from pathlib import Path

import numpy as np
from named_scenarios import export

from procurement import calendar, lot_size, validate_inputs, ORDER_COLUMNS, DELIVERY_COLUMNS, INGREDIENT_COLUMNS
from solve_bakery import packaged, summary, X, I, T, J, STORE, SCENARIOS, build_model, load_inputs, solve, verify, round_robin, write_csv


def priority(m):
    """После обязательных заказов добавляем наиболее выгодный набор на минуту печи. Без переноса масла."""
    x = m.low.copy()
    x[X:STORE] = x[:X].reshape(T,J,I).sum(1) @ m.butter_per_set
    verify(m, x, m.costs @ x)
    for t in range(T):
        margin = -m.costs[t*J*I:(t+1)*J*I].reshape(J,I) - m.costs[X+t]*m.butter_per_set
        norm = m.cookies * m.cycle_minutes / m.cycle_capacity
        order = np.argsort(-(margin/norm).ravel(), kind="stable")
        for idx in order:
            j,i = divmod(int(idx), I)
            if margin[j,i] <= 0:
                break
            pos = t*J*I+idx
            while x[pos]+1 <= m.high[pos]+1e-8:
                y=x.copy()
                y[pos]+=1
                y[X+t]+=m.butter_per_set[i]
                if y[X+t]>m.high[X+t]+1e-8 or np.any(m.limits @ y > m.capacity+1e-8):
                    break
                x=y
    verify(m,x,m.costs @ x)
    return x


def compare_practical_inputs(data, pack):
    """Повторно решаем практическую задачу, меняя только один вид исходных условий."""
    scenarios = [
        ("Базовый пилот", "base"),
        ("Один дополнительный брикет во II декаде", "extra"),
        ("Без внутренних квот масла", "unlimited"),
        ("Ручная формовка 0,9 мин/шт.", "manual"),
    ]
    results = {}
    for label, variant in scenarios:
        inputs = data
        if variant == "manual":
            inputs = {**data, "process": data["process"].copy()}
            inputs["process"][5] = 0.9
        model = build_model(inputs, {})
        if variant == "extra":
            model.high[X + 1] = (np.floor(model.high[X + 1] / pack) + 1) * pack
        elif variant == "unlimited":
            model.high[X:STORE] = np.inf
        plan = packaged(model, pack, model.costs[STORE - 1])
        results[label] = summary(model, plan)
    return results


def compare_energy_price(data, pack, quotes, practical):
    """Цена кВт⋅ч меняется при прежних расходе электроэнергии и числе листов на загрузку."""
    reference = quotes["energy_reference"]
    paper = next(r["unit_price"] for r in quotes["packaging"] if r["id"] == "parchment")
    tariff = reference["price_per_kwh_rub_ex_vat"]
    cycle_price = data["process"][1] * paper + reference["kwh_per_cycle"] * tariff
    results = {}
    for label, labour, old_case in [
        ("Тариф октября", data["process"][5], "Базовый пилот"),
        ("Тариф октября и ручная формовка", 0.9, "Ручная формовка 0,9 мин/шт."),
    ]:
        inputs = {**data, "process": data["process"].copy()}
        inputs["process"][3] = cycle_price
        inputs["process"][5] = labour
        model = build_model(inputs, {})
        old = practical[old_case]
        fixed_x = np.r_[np.array(old["by_branch"]).ravel(), old["q"], old["stock"]]
        verify(model, fixed_x, model.costs @ fixed_x)
        fixed = summary(model, fixed_x)
        x = packaged(model, pack, model.costs[STORE - 1])
        optimum = summary(model, x)
        optimum.update(tariff=tariff, cycle_price=cycle_price, forming_minutes=labour,
                       fixed_plan=old_case, fixed_economic=fixed["economic"],
                       fixed_change=fixed["economic"] - old["economic"])
        results[label] = optimum
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook",type=Path)
    parser.add_argument("--out",type=Path,default=Path("results"))
    parser.add_argument("--quotes",type=Path,default=Path("data/wholesale.json"))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data=load_inputs(args.workbook)
    quotes=json.loads(args.quotes.read_text())
    validate_inputs(data, quotes)
    case={}
    comp=[]
    cols=["Условия","Метод","Наборы","Фигурки","Доход по нормативным циклам, руб.","Кассовый результат (масло и полные циклы), руб.","Результат по расходу масла с целыми циклами, руб.","Оценка остатка масла, руб."]
    for name,changes in [("База",{}),("Задержка",{"delay":0.5})]:
        m=build_model(data,changes)
        plans={"ЛП":solve(m).x,"Целые наборы":solve(m,True).x,"Приоритет по марже на минуту печи":priority(m),
               "Круговой приём":round_robin(m)}
        for rule,x in plans.items():
            o=summary(m,x);case[name+"/"+rule]=o
            comp.append([name,rule,o['boxes'],o['pieces'],o['z'],o['cash'],o['economic'],o['equity']])
    m=build_model(data,{})
    pack=lot_size(next(r for r in quotes['rows'] if r['id']=='butter'))
    practical = compare_practical_inputs(data, pack)
    energy = {}
    if "energy_reference" in quotes:
        energy = compare_energy_price(data, pack, quotes, practical)
    else:
        print("В выбранном реестре отсутствует цена электроэнергии для дополнительного сценария.")
    energy_headers = ["Сценарий", "Тариф без НДС, руб./кВт⋅ч", "Стоимость цикла, руб.",
                      "Формовка, мин/шт.", "Исходный план", "При прежнем плане, руб.",
                      "Изменение только расходов прежнего плана, руб.", "После оптимизации, руб.",
                      "Наборы", "Фигурки"] + [f"Набор {i+1}, шт." for i in range(I)]
    energy_headers += [f"Закупки масла {t+1}, кг" for t in range(T)] + [f"Циклы {t+1}" for t in range(T)]
    energy_rows = [[label, r["tariff"], r["cycle_price"], r["forming_minutes"], r["fixed_plan"],
                    r["fixed_economic"], r["fixed_change"], r["economic"], round(r["boxes"]),
                    round(r["pieces"]), *(round(n) for n in r["mix"]), *r["q"], *r["cycles"]]
                   for label,r in energy.items()]
    write_csv(args.out/"energy-sensitivity.csv", energy_headers, energy_rows)
    headers = ["Сценарий", "Результат по расходу, руб.", "Изменение к базе, руб.", "Наборы", "Фигурки"]
    headers += [f"Набор {i+1}, шт." for i in range(I)]
    headers += [f"Закупки масла {t+1}, кг" for t in range(T)] + [f"Циклы {t+1}" for t in range(T)]
    base_value = practical["Базовый пилот"]["economic"]
    rows = [[label, r["economic"], r["economic"] - base_value, round(r["boxes"]), round(r["pieces"]),
             *(round(n) for n in r["mix"]), *r["q"], *r["cycles"]] for label, r in practical.items()]
    write_csv(args.out/"practical-sensitivity.csv", headers, rows)
    for rule,v in [('Брикеты и циклы, кассовая цель',0),('Брикеты и циклы, учёт остатков',m.costs[STORE-1])]:
        x=packaged(m,pack,v)
        o=summary(m,x);case["База/"+rule]=o
        comp.append(["База",rule,o['boxes'],o['pieces'],o['z'],o['cash'],o['economic'],o['equity']])
    premiums=[]
    for extra in [100,120,150]:
        adjusted=dict(data)
        adjusted["items"]=data["items"].copy()
        counts=adjusted["items"][:,:2].sum(axis=1)
        adjusted["items"][:,3]=counts*(70+adjusted["items"][:,2]*extra/6)
        model=build_model(adjusted,{})
        x=packaged(model,pack,model.costs[STORE-1])
        o=summary(model,x)
        premiums.append([extra,o["economic"],o["boxes"],o["pieces"],*o["mix"]])
    write_csv(args.out/"glaze-premium.csv",["Премия за 6 шт., руб.","Результат по расходу, руб.","Наборы","Фигурки",*[f"Набор {i+1}" for i in range(I)]],premiums)
    write_csv(args.out/'comparisons.csv',cols,comp)
    mixes=[]
    for label,changes in SCENARIOS:
        ms=build_model(data,changes)
        y=solve(ms).x
        o=summary(ms,y)
        mixes.append([label,o['z'],o['boxes'],*o['mix']])
    write_csv(args.out/'assortment.csv',['Вариант','Доход ЛП, руб.','Наборов',*[f'Набор {i+1}' for i in range(I)]],mixes)
    # Оценка потребности всего пилота. Расход по рецептуре, кассовый заказ всех полных фасовок отдельно.
    o=case['База/Брикеты и циклы, учёт остатков']
    mix=np.array(o['mix'])
    pieces=mix @ m.cookies
    dough_kg=mix @ (data['items'][:,:2] @ data['unit'])/1000
    glaze_count=(mix*data['items'][:,2]) @ m.cookies
    raw = calendar(data,quotes,o)
    needs, spend, consumed_cost = raw["ingredients"], raw["ingredient_cash"], raw["ingredient_consumed"]
    standalone, deliveries = raw["delivery"], raw["baseline_delivery"]
    supplier_orders = raw["baseline_orders"]
    write_csv(args.out/"ingredients.csv", INGREDIENT_COLUMNS, needs)
    write_csv(args.out/"orders.csv", ORDER_COLUMNS, supplier_orders)
    write_csv(args.out/"orders-standalone.csv", ORDER_COLUMNS, raw["orders"])
    write_csv(args.out/"delivery.csv", DELIVERY_COLUMNS, deliveries)
    write_csv(args.out/"delivery-standalone.csv", DELIVERY_COLUMNS, standalone)
    base_int=case['База/Целые наборы']
    fix=np.r_[np.array(base_int['by_branch']).ravel(),base_int['q'],base_int['stock']]
    bad=build_model(data,dict(SCENARIOS[-1][1]))
    checks=dict(demand=int(np.sum(fix[:X]>bad.high[:X]+1e-7)),resource=int(np.sum(bad.limits @ fix>bad.capacity+1e-7)),purchases=int(np.sum(fix[X:STORE]>bad.high[X:STORE]+1e-7)))
    weighted=data['recipe'][:,0] @ data['recipe'][:,1]
    result=dict(energy_scenarios=energy,practical_scenarios=practical,premiums=premiums,standalone=standalone,deliveries=deliveries,supplier_orders=supplier_orders,plans=case,mixes=mixes,needs=needs,ingredient_cash=spend,ingredient_consumed=consumed_cost,ingredient_end=spend-consumed_cost,
                fixed_base_adverse_violations=checks,recipe_kg=float(sum(data['recipe'][:,0])),recipe_rub=float(weighted),mass_dough_kg=dough_kg,glazed_pieces=float(glaze_count))
    (args.out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    graph_rows=[]
    for rule in ["Целые наборы","Приоритет по марже на минуту печи","Брикеты и циклы, учёт остатков"]:
        for t,period in enumerate(case["База/"+rule]["by_branch"],1):
            for j,point in enumerate(period,1):
                graph_rows.append([rule,t,j,*point])
    write_csv(args.out/"methods-plan.csv",["Вариант","Декада","Точка",*[f"Набор {i+1}" for i in range(I)]],graph_rows)
    if "energy_reference" in quotes:
        export(data,quotes,args.out)
    print(f"Сопоставительный ускоренный план: выпуск {o['boxes']:.0f}, фигурок {pieces:.0f}. Вклад по расходу {o['economic']:.2f} руб., после оплаты всех партий сырья {raw['cash_all_ingredients']:.2f} руб.")
if __name__=='__main__':
    main()
