"""Расход по рецептуре, физические партии и перенос закупок между декадами."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

RAW_IDS = ("flour", "butter", "sugar", "honey", "eggs", "ginger", "cinnamon",
           "nutmeg", "soda", "salt", "powder", "lemon", "sprinkle")
ORDER_COLUMNS = ["Декада", "Сырьё", "Ед.", "Остаток на начало", "Расход", "Партий", "Заказ", "Конечный запас", "К оплате, руб."]
DELIVERY_COLUMNS = ["Декада", "Заявка на сырьё, руб.", "Минимум для доставки, руб.", "Требуется добавить из закупки сети, руб."]
INGREDIENT_COLUMNS = ["Сырьё", "Ед.", "Расход", "Цена за ед., руб.", "Минимальная партия, ед.", "Партий", "Закуплено, ед.", "Остаток, ед.", "Оплатить, руб.", "Стоимость расхода, руб."]


def recipe_parameters(quotes):
    # В опубликованном до 11 декабря реестре эти физические нормы были записаны
    # только в примечаниях к рецептуре.
    return quotes.get("recipe_parameters", {"lemon_ml_per_decorated_piece":0.5,"yolk_kg_per_egg":0.018})


def lot_size(row):
    field = {"кг": "inner_pack_mass_kg", "л": "inner_pack_volume_l", "шт": "inner_pack_pcs"}[row["model_unit"]]
    quantity = row[field] * row["minimum_order_packs"]
    if quantity <= 0:
        raise ValueError(f"Недопустимая фасовка: {row['id']}.")
    return quantity


def validate_inputs(data, quotes):
    rows = quotes["rows"]
    if [r["id"] for r in rows] != list(RAW_IDS):
        raise ValueError("Порядок компонентов реестра должен совпадать с рецептурой.")
    prices = np.array([r["model_unit_price_rub"] for r in rows])
    kg_per_egg = recipe_parameters(quotes)["yolk_kg_per_egg"]
    ml_per_piece = recipe_parameters(quotes)["lemon_ml_per_decorated_piece"]
    if not np.isfinite([kg_per_egg,ml_per_piece,*prices]).all() or min(kg_per_egg, ml_per_piece, *prices) <= 0:
        raise ValueError("Цены и физические нормы должны быть положительными.")
    def match(label, calculated, reference):
        if not np.allclose(calculated, reference, rtol=1e-9, atol=1e-6):
            raise ValueError(f"Различаются параметры книги и реестра: {label}.")
    if "lemon_ml" in data:
        match("физическая норма сока", data["lemon_ml"], ml_per_piece)
    if "yolk_kg" in data:
        match("масса желтка", data["yolk_kg"], kg_per_egg)
    if "supplier_lots" in data:
        match("размеры закупочных партий", data["supplier_lots"], [lot_size(r) for r in rows])
        match("цены закупочных единиц", data["supplier_prices"], prices)
    if "energy_reference" in quotes:
        ref = quotes["energy_reference"]
        paper = next(r["unit_price"] for r in quotes["packaging"] if r["id"] == "parchment")
        energy_values = [("electricity_tariff", ref["price_per_kwh_rub_ex_vat"]),
                         ("cycle_kwh", ref["kwh_per_cycle"]),
                         ("manual_cycle", data["process"][1]*paper + ref["price_per_kwh_rub_ex_vat"]*ref["kwh_per_cycle"])]
        for key,value in energy_values:
            if key in data:
                match(key, data[key], value)
    for row in rows:
        match(row["item"] + ", стоимость партии", lot_size(row) * row["model_unit_price_rub"], row["minimum_order_rub"])
    for i, row in enumerate(rows[:10]):
        price = prices[i] / kg_per_egg if row["id"] == "eggs" else prices[i]
        match(row["item"] + ", цена рецептуры", data["recipe"][i,1], price)
    match("масло в трёх декадах", data["resources"][3], prices[1])
    match("пудра", data["process"][8], prices[10])
    match("сок на фигурку", data["process"][9], ml_per_piece * prices[11] / 1000)
    match("посыпка", data["process"][11], prices[12])


def physical_usage(data, quotes, period_mix):
    """Три декады × 13 видов сырья в кг, литрах и штуках закупки."""
    recipe = data["recipe"][:,0]
    items = data["items"]
    dough = period_mix @ (items[:,:2] @ data["unit"]) / 1000
    decorated = period_mix @ (items[:,2] * items[:,:2].sum(axis=1))
    usage = np.column_stack((dough[:,None] * recipe / recipe.sum(),
                            decorated * data["process"][7] / 1000,
                            decorated * recipe_parameters(quotes)["lemon_ml_per_decorated_piece"] / 1000,
                            decorated * data["process"][10] / 1000))
    usage[:,4] /= recipe_parameters(quotes)["yolk_kg_per_egg"]
    return usage


def calendar(data, quotes, plan):
    rows = quotes["rows"]
    lots = np.array([lot_size(r) for r in rows])
    prices = np.array([r["model_unit_price_rub"] for r in rows])
    lot_prices = lots * prices
    threshold = quotes["terms"]["minimum_for_delivery_rub"]
    usage = physical_usage(data, quotes, np.array(plan["by_period"]))
    periods, items = usage.shape
    base = np.zeros((periods, items), dtype=int)
    stock = np.zeros(items)
    for t in range(periods):
        base[t] = np.maximum(0, np.ceil((usage[t]-stock)/lots-1e-9)).astype(int)
        butter_lots = plan["q"][t] / lots[1]
        if not np.isclose(butter_lots, round(butter_lots), atol=1e-7):
            raise ValueError("Закупка масла содержит дробное число партий.")
        base[t,1] = round(butter_lots)
        stock += base[t]*lots-usage[t]
        if min(stock) < -1e-7:
            raise ValueError("Закупки не покрывают физический расход.")
    # Первыми пробуем перенести ведро мёда, затем мешок муки.
    # Объём месячного заказа и даты поставки масла во всех вариантах фиксированы.
    selected = base.copy()
    amounts = selected @ lot_prices
    for key in ("honey", "flour"):
        k = RAW_IDS.index(key)
        if 0 < amounts[1] < threshold-1e-7 and selected[2,k] and amounts[2]-lot_prices[k] >= threshold-1e-7:
            selected[2,k] -= 1
            selected[1,k] += 1
            amounts = selected @ lot_prices
    def enough(amounts):
        return np.all((amounts < 1e-7) | (amounts >= threshold-1e-7))
    if not enough(amounts):
        # Целые партии можно заказать заранее. Модель ищет самый поздний выполнимый
        # календарь по рубле-декадам вложений. Пустая декада не требует доставки.
        n = periods * items
        all_counts = np.tile(base.sum(axis=0), (periods, 1)).astype(float)
        lower = np.zeros((periods, items))
        lower[:,1] = base[:,1]
        all_counts[:,1] = base[:,1]
        month_total = float((base @ lot_prices).sum())
        order_value = np.kron(np.eye(periods), lot_prices)
        stock_bounds = np.kron(np.tril(np.ones((periods, periods))), np.diag(lots))
        def pad(matrix):
            return np.pad(matrix, ((0,0),(0,periods)))
        constraints = [
            LinearConstraint(pad(np.tile(np.eye(items), periods)), base.sum(axis=0), base.sum(axis=0)),
            LinearConstraint(pad(stock_bounds), usage.cumsum(axis=0).ravel()-1e-8, np.inf),
            LinearConstraint(np.column_stack((order_value,-threshold*np.eye(periods))), 0, np.inf),
            LinearConstraint(np.column_stack((order_value,-month_total*np.eye(periods))), -np.inf, 0)]
        result = milp(np.r_[np.outer(np.arange(periods-1,-1,-1),lot_prices).ravel(),np.zeros(periods)],
                      integrality=np.ones(n+periods), constraints=constraints,
                      bounds=Bounds(np.r_[lower.ravel(),np.zeros(periods)],np.r_[all_counts.ravel(),np.ones(periods)]))
        if result.success:
            selected = np.rint(result.x[:n]).astype(int).reshape(periods, items)
        elif result.status == 2:
            selected = base.copy()
        else:
            raise RuntimeError(f"Проверка доставки прервана: {result.message}")
    if not np.array_equal(selected.sum(axis=0), base.sum(axis=0)) or not np.array_equal(selected[:,1], base[:,1]):
        raise ArithmeticError("Перенос изменил месячные закупки или поставку масла.")

    def tables(counts):
        result = []
        stock = np.zeros(items)
        for t in range(periods):
            opening = stock.copy()
            bought = counts[t] * lots
            stock = opening + bought - usage[t]
            if min(stock) < -1e-7:
                raise ArithmeticError("Календарь оставляет непокрытый расход.")
            for i,r in enumerate(rows):
                result.append([t+1,r["item"],r["model_unit"],opening[i],usage[t,i],int(counts[t,i]),
                               bought[i],stock[i],bought[i]*prices[i]])
        delivery = [[t+1,v,threshold,max(0,threshold-v) if v>1e-7 else 0] for t,v in enumerate(counts@lot_prices)]
        return result, delivery

    baseline_orders, baseline_delivery = tables(base)
    actual_orders, actual_delivery = tables(selected)
    total_lots = selected.sum(axis=0)
    total_buy = total_lots * lots
    used = usage.sum(axis=0)
    ingredients = [[r["item"],r["model_unit"],used[i],prices[i],lots[i],int(total_lots[i]),
                    total_buy[i],total_buy[i]-used[i],total_buy[i]*prices[i],used[i]*prices[i]] for i,r in enumerate(rows)]
    spend = float(total_buy @ prices)
    consumed = float(used @ prices)
    end = spend - consumed
    if abs(sum(r[1] for r in actual_delivery)-spend)>1e-5:
        raise ArithmeticError("Стоимость трёх заявок расходится с месячной закупкой.")
    return dict(ingredients=ingredients, orders=actual_orders, delivery=actual_delivery,
                baseline_orders=baseline_orders, baseline_delivery=baseline_delivery,
                ingredient_cash=spend, ingredient_consumed=consumed, ingredient_end=end,
                cash_all_ingredients=plan["economic"]-end, feasible=all(row[3]<1e-6 for row in actual_delivery))
