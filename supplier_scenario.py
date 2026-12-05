"""Проверка правил планирования, фасовки, округления циклов и оборотных запасов."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from solve_bakery import X, I, T, J, STORE, SCENARIOS, build_model, load_inputs, solve, verify, round_robin, write_csv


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


def packaged(m, pack_kg, closing_price):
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
    pack=next(r['inner_pack_mass_kg'] for r in quotes['rows'] if r['id']=='butter')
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
    used=dough_kg*data['recipe'][:,0]/sum(data['recipe'][:,0])
    rowlist=quotes['rows']
    needs=[];spend=0;consumed_cost=0
    for i,r in enumerate(rowlist):
        id=r['id']
        if i<10:need=used[i]
        elif id=='powder':need=glaze_count*data['process'][7]/1000
        elif id=='lemon':need=glaze_count*data['process'][9]/r['model_unit_price_rub']
        elif id=='sprinkle':need=glaze_count*data['process'][10]/1000
        else: raise ValueError(id)
        if id=='eggs': need=need/.018
        unit=r['model_unit'];price=r['model_unit_price_rub']
        lot=r['minimum_order_rub']/price
        count=int(np.ceil(need/lot-1e-9))
        # Оплата и остаток масла определяются фактическим календарём закупок.
        if id=='butter': count=round(sum(o['q'])/lot)
        buy=count*lot
        needs.append([r['item'],unit,need,price,lot,count,buy,buy-need,buy*price,need*price])
        spend+=buy*price;consumed_cost+=need*price
    write_csv(args.out/'ingredients.csv',['Сырьё','Ед.','Расход','Цена за ед., руб.','Минимальная партия, ед.','Партий','Закуплено, ед.','Остаток, ед.','Оплатить, руб.','Стоимость расхода, руб.'],needs)
    # Склад начинается с нуля. Для каждого сырья докупаем минимальные целые партии
    # ровно в декаде потребности. Масло следует оптимальному календарю.
    balances=np.zeros(len(rowlist))
    supplier_orders=[]
    deliveries=[]
    period_mix=np.array(o["by_period"])
    for t,baskets in enumerate(period_mix):
        raw_kg=baskets @ (data["items"][:,:2] @ data["unit"])/1000
        decorated=(baskets*data["items"][:,2]) @ m.cookies
        per_period=np.r_[raw_kg*data["recipe"][:,0]/sum(data["recipe"][:,0]),
                         decorated*data["process"][7]/1000,
                         decorated*data["process"][9]/rowlist[11]["model_unit_price_rub"],
                         decorated*data["process"][10]/1000]
        per_period[4]/=.018
        total=0.0
        for k,r in enumerate(rowlist):
            price=r["model_unit_price_rub"]
            lot=r["minimum_order_rub"]/price
            count=max(0,int(np.ceil((per_period[k]-balances[k])/lot-1e-9)))
            if r["id"]=="butter":
                count=round(o["q"][t]/lot)
            bought=count*lot
            opening=balances[k]
            balances[k]+=bought-per_period[k]
            if balances[k]<-1e-7:
                raise ArithmeticError("Отрицательный остаток после комплектования.")
            amount=bought*price
            total+=amount
            supplier_orders.append([t+1,r["item"],r["model_unit"],opening,per_period[k],count,bought,balances[k],amount])
        minimum=quotes["terms"]["minimum_for_delivery_rub"]
        deliveries.append([t+1,total,minimum,max(0,minimum-total)])
    if not np.isclose(sum(row[1] for row in deliveries),spend,rtol=0,atol=.01):
        raise ArithmeticError("Не сходятся помесячная ведомость и сумма заявок.")
    write_csv(args.out/"orders.csv",["Декада","Сырьё","Ед.","Остаток на начало","Расход","Партий","Заказ","Конечный запас","К оплате, руб."],supplier_orders)
    write_csv(args.out/"delivery.csv",["Декада","Заявка на сырьё, руб.","Минимум для доставки, руб.","Требуется добавить из закупки сети, руб."],deliveries)
    # Для самостоятельных доставок переносим один ведёрный лот мёда из III декады во II.
    # Число партий и итоговая стоимость месяца остаются прежними.
    honey=next(r for r in rowlist if r["id"]=="honey")
    independent=[row.copy() for row in supplier_orders]
    third_honey=next(r for r in independent if r[0]==3 and r[1]==honey["item"])
    transfer=(deliveries[1][3]>0 and third_honey[5]>=1
              and deliveries[2][1]-honey["minimum_order_rub"]>=deliveries[2][2])
    for row in independent:
        if not transfer or row[1]!=honey["item"] or row[0]==1:
            continue
        amount=honey["minimum_order_rub"]
        quantity=amount/honey["model_unit_price_rub"]
        if row[0]==2:
            row[5]+=1;row[6]+=quantity;row[7]+=quantity;row[8]+=amount
        else:
            row[3]+=quantity;row[5]-=1;row[6]-=quantity;row[8]-=amount
    standalone=[]
    for t,p in enumerate(deliveries,1):
        total=sum(v[8] for v in independent if v[0]==t)
        standalone.append([t,total,p[2],max(0,p[2]-total)])
    assert all(r[5]>=0 and abs(r[3]+r[6]-r[4]-r[7])<1e-6 for r in independent)
    assert np.isclose(sum(row[1] for row in standalone),spend,atol=.01,rtol=0)
    write_csv(args.out/"orders-standalone.csv",["Декада","Сырьё","Ед.","Остаток на начало","Расход","Партий","Заказ","Конечный запас","К оплате, руб."],independent)
    write_csv(args.out/"delivery-standalone.csv",["Декада","Заявка на сырьё, руб.","Минимум для доставки, руб.","Требуется добавить из закупки сети, руб."],standalone)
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
    print(f"Практический план: {o['boxes']:.0f} наборов, {pieces:.0f} фигурок, кассовый результат {o['cash']:.2f} руб., по расходу масла {o['economic']:.2f} руб.")
if __name__=='__main__':
    main()
