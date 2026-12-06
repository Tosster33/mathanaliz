# -*- coding: utf-8 -*-
"""Способы интегрирования: распознавание типа, выбор метода «как вручную», альтернативы.

Строки шагов: обычный текст начинается с «T:», остальное — LaTeX.
"""
import sympy as sp

import checks
from engine import integration_steps, tex, x

u = sp.Symbol("u", real=True)
UNKNOWNS = sp.symbols("A B C D F G H K L M")
MAX_NEST = 3
TRIG = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sinh, sp.cosh)
INVTRIG = (sp.asin, sp.acos, sp.atan, sp.acot)


def L(e):
    return tex(e)


def Ls(e):
    try:
        return tex(sp.simplify(e))
    except Exception:
        return tex(e)


def I(f, var="x"):
    return rf"\int {L(f)}\,d{var}"


def ops(e):
    return sp.count_ops(e)


def antiderivative(g):
    """Первообразная sympy без остатка Integral; иначе ValueError."""
    F = sp.integrate(g, x)
    if F.has(sp.Integral):
        raise ValueError("no elementary antiderivative")
    return F


def _ok(F, f, pts=None):
    try:
        return checks.check_antiderivative(F, f, pts or checks.SAMPLES)[0] != "bad"
    except Exception:
        return False


# ------------------------------------------------------------
# Распознавание типа
# ------------------------------------------------------------
def _is_rational(f):
    num, den = sp.fraction(sp.cancel(f))
    return f.is_rational_function(x) and den.has(x) and sp.degree(den, x) >= 1


def _sqrt_quadratic(f):
    for p in f.atoms(sp.Pow):
        if p.exp.is_Rational and p.exp.q == 2 and p.base.has(x):
            try:
                if sp.Poly(p.base, x).degree() == 2:
                    return p.base
            except Exception:
                pass
    return None


def _liate(t):
    if t.has(sp.log) or t.has(*INVTRIG):
        return 0
    if t.has(*TRIG):
        return 2
    if t.has(sp.exp):
        return 3
    return 1


def describe(f):
    if f.is_polynomial(x):
        return "Многочлен (или выражение, которое после раскрытия скобок становится многочленом)."
    if _is_rational(f):
        num, den = sp.fraction(sp.cancel(f))
        kind = "неправильная" if sp.degree(num, x) >= sp.degree(den, x) else "правильная"
        return f"Рациональная дробь (многочлен / многочлен), {kind}: степень числителя {sp.degree(num, x)}, знаменателя {sp.degree(den, x)}."
    if _sqrt_quadratic(f) is not None:
        return "Выражение с корнем из квадратного трёхчлена."
    c, rest = f.as_independent(x)
    classes = {_liate(t) for t in sp.Mul.make_args(rest)}
    if len(sp.Mul.make_args(rest)) >= 2 and 1 in classes and 0 in classes:
        return "Произведение степени x и логарифма (или обратной тригонометрической функции)."
    if len(sp.Mul.make_args(rest)) >= 2 and 1 in classes and classes & {2, 3}:
        return "Произведение многочлена (степени x) и показательной или тригонометрической функции."
    if classes == {2, 3}:
        return "Произведение показательной и тригонометрической функций."
    if rest.has(*TRIG) and not rest.has(sp.exp, sp.log):
        return "Тригонометрическое выражение."
    if f.has(sp.log) or f.has(*INVTRIG):
        return "Выражение с логарифмом или обратной тригонометрической функцией."
    return "Сложная функция: внутри функции стоит выражение от x."


# ------------------------------------------------------------
# Способы
# ------------------------------------------------------------
BANNED = ("Замена переменной", "частям", "Преобразуем", "Тригонометрическая подстановка",
          "Циклическое", "Преобразование", "Дальше разложить", "Возвращаемся")


EXTRA_TABLE = [
    (1 / sp.cos(x) ** 2, r"\int\frac{dx}{\cos^{2}x}=\operatorname{tg}x", sp.tan(x)),
    (1 / sp.sin(x) ** 2, r"\int\frac{dx}{\sin^{2}x}=-\operatorname{ctg}x", -sp.cot(x)),
    (sp.tan(x), r"\int\operatorname{tg}x\,dx=-\ln|\cos x|", -sp.log(sp.Abs(sp.cos(x)))),
    (sp.cot(x), r"\int\operatorname{ctg}x\,dx=\ln|\sin x|", sp.log(sp.Abs(sp.sin(x)))),
]


def m_extra_table(f):
    c, rest = f.as_independent(x)
    for key, formula, F0 in EXTRA_TABLE:
        if sp.simplify(rest - key) == 0:
            F = c * F0
            return {"steps": [("Табличный интеграл", [formula, rf"{I(f)}={L(F)}"])], "F": F,
                    "name": "Табличный интеграл",
                    "why": "Это один из табличных интегралов тригонометрических функций: его нужно знать наизусть или получить из производных (tg x)′ = 1/cos²x и т. п."}
    return None


def m_table(f):
    extra = m_extra_table(f)
    if extra is not None:
        return extra
    data = integration_steps(f)
    if not data["ok"] or any(b in t for t, _ in data["steps"] for b in BANNED):
        return None
    return {"steps": data["steps"], "F": data["answer"],
            "why": "Подынтегральная функция — сумма табличных выражений. Используем линейность (константы выносим, сумму интегрируем почленно) и таблицу первообразных.",
            "name": "Табличные интегралы и линейность"}


def m_expand(f):
    if not f.is_polynomial(x):
        return None
    ex = sp.expand(f)
    if ex == f:
        return None
    terms = list(ex.as_ordered_terms())
    lines = []
    F = sp.Integer(0)
    for t in terms:
        Ft = antiderivative(t)
        F += Ft
        lines.append(rf"{I(t)}={L(Ft)}")
    steps = [
        ("Раскрываем скобки", [rf"{L(f)}={L(ex)}"]),
        ("Интегрируем каждое слагаемое по таблице", [r"\int x^{n}\,dx=\frac{x^{n+1}}{n+1}", *lines]),
        ("Складываем", [rf"F(x)={Ls(F)}"]),
    ]
    return {"steps": steps, "F": F, "name": "Раскрыть скобки и интегрировать почленно",
            "why": "Выражение — многочлен в скобках. Раскрываем скобки и интегрируем каждое слагаемое по формуле степени. Для высоких степеней подстановка короче."}


def _subst_candidates(f):
    cands = []

    def add(g):
        if g.has(x) and g != x and not g.is_Number and g not in cands:
            cands.append(g)
    for node in sp.preorder_traversal(f):
        if node.is_Pow:
            if node.base != x:
                add(node.base)
            if node.exp.has(x):
                add(node.exp)
        elif node.func in TRIG + INVTRIG + (sp.exp, sp.log) and len(node.args) == 1:
            add(node.args[0])
            if node is not f:
                add(node)
        elif node.is_Add and node is not f:
            add(node)
    den = sp.fraction(f)[1]
    if den != 1:
        add(den)
    return cands


def _express_in_u(f, g):
    du = sp.diff(g, x)
    if du == 0:
        return None
    ratio = sp.simplify(f / du)
    quick = ratio.xreplace({g: u})
    if not quick.has(x):
        return sp.simplify(quick)
    try:
        sols = sp.solve(sp.Eq(g, u), x)
    except Exception:
        return None
    outs = []
    for s_ in sols:
        if s_.has(sp.I):
            continue
        cand = sp.simplify(ratio.subs(x, s_))
        if cand.has(x):
            return None
        outs.append(cand)
    if not outs:
        return None
    for other in outs[1:]:
        if sp.simplify(outs[0] - other) != 0:
            return None
    return outs[0]


def _best_subst(f):
    best = None
    for g in _subst_candidates(f):
        try:
            eu = _express_in_u(f, g)
        except Exception:
            continue
        if eu is None or eu.has(x) or ops(eu) > ops(f):
            continue
        key = (ops(eu), -ops(g))
        if best is None or key < best[0]:
            best = (key, g, eu)
    return None if best is None else (best[1], best[2])


def m_subst(f):
    found = _best_subst(f)
    if found is None:
        return None
    g, eu = found
    du = sp.simplify(sp.diff(g, x))
    Fu = antiderivative_u(eu)
    if Fu is None:
        return None
    F = Fu.subs(u, g)
    linear = sp.Poly(g, x).degree() == 1 if g.is_polynomial(x) else False
    if linear:
        why = (f"Выражение {sp.sstr(g)} линейное и входит в подынтегральную функцию как «единое целое». "
               f"Подстановка u = {sp.sstr(g)} превращает интеграл в табличный, а dx = du/{sp.sstr(du)}.")
    else:
        why = (f"В подынтегральной функции есть выражение {sp.sstr(g)} и (с точностью до числа) его производная {sp.sstr(du)}. "
               "Это признак подстановки: u = внутреннее выражение, du = его производная · dx.")
    steps = [
        ("Выбираем замену", [
            f"T:Ищем «внутреннее» выражение, производная которого (с точностью до числа) тоже есть в интеграле.",
            rf"u={L(g)},\qquad du={L(du)}\,dx",
        ]),
        ("Переписываем интеграл через u", [
            rf"{I(f)}={I(eu, 'u')}",
            "T:Все x исчезли: замена выбрана верно.",
        ]),
        ("Интегрируем по u", [rf"{I(eu, 'u')}={L(Fu)}"]),
        ("Возвращаемся к x", [rf"u={L(g)}\ \Rightarrow\ F(x)={Ls(F)}"]),
    ]
    return {"steps": steps, "F": F, "why": why, "name": f"Замена переменной (u = {sp.sstr(g)})", "expr_u": eu}


def _is_direct(eu):
    """Интеграл (записанный через u) берётся напрямую по таблице, без новых приёмов."""
    try:
        d = integration_steps(eu.subs(u, x))
    except Exception:
        return False
    return bool(d["ok"]) and not any(b in t for t, _ in d["steps"] for b in BANNED)


def antiderivative_u(eu):
    F = sp.integrate(eu, u)
    return None if F.has(sp.Integral) else F


def _nested(g, depth):
    """Рекомендуемое решение вложенного (более простого) интеграла."""
    res = compute_methods(g, depth)
    if not res["methods"]:
        return None
    m = res["methods"][0]
    return m["steps"], m["F"]


def _nest_title(t):
    if t == "Собираем ответ":
        return "Вложенный интеграл: результат"
    return t if t.startswith("Вложенный интеграл") else "Вложенный интеграл: " + t


def m_parts(f, depth=0):
    if depth >= MAX_NEST:
        return None
    c, rest = f.as_independent(x)
    factors = list(sp.Mul.make_args(rest))
    classes = {}
    for fac in factors:
        classes.setdefault(_liate(fac), []).append(fac)
    if set(classes) == {2, 3}:
        data = integration_steps(f)
        if data["ok"] and any("Циклическое" in t for t, _ in data["steps"]):
            return {"steps": data["steps"], "F": data["answer"], "name": "Интегрирование по частям (циклический случай)",
                    "why": "Показательная функция умножена на синус или косинус. Дважды применяем интегрирование по частям: исходный интеграл появляется в правой части, и уравнение решается относительно него."}
        return None
    if len(factors) == 1 and _liate(rest) == 0:
        U, dV = rest, sp.Integer(1)
    elif len(classes) >= 2:
        low = min(classes)
        U = sp.Mul(*classes[low])
        dV = sp.Mul(*[fac for k, v in classes.items() if k != low for fac in v])
    else:
        return None
    dU = sp.simplify(sp.diff(U, x))
    V = antiderivative(dV)
    new = sp.simplify(V * dU)
    if ops(new) > 1.6 * ops(f) + 2:
        return None
    if not new.has(x) or _is_direct(new.subs(x, u)):
        try:
            F2 = antiderivative(new)
        except Exception:
            return None
        steps2 = [("Берём оставшийся интеграл по таблице", [rf"{I(new)}={L(F2)}"])]
    else:
        nested = _nested(new, depth + 1)
        if nested is None:
            return None
        steps2, F2 = nested
    F = c * (U * V - F2)
    rank_name = {0: "логарифм или обратная тригонометрическая функция", 1: "многочлен (степень x)",
                 2: "тригонометрическая функция", 3: "показательная функция"}[_liate(U)]
    steps = [
        ("Выбираем U и dV по правилу ЛАТЕ", [
            r"\int U\,dV=UV-\int V\,dU",
            "T:Правило ЛАТЕ: U берут в порядке Логарифм, Арктангенс (обратные тригонометрические), Алгебраическая функция (степень x), Тригонометрическая, Экспонента. Тогда dU проще U, а V легко найти.",
            rf"U={L(U)},\quad dV={L(dV)}\,dx",
            rf"dU={L(dU)}\,dx,\quad V={L(V)}",
        ]),
        ("Применяем формулу", [rf"{I(f)}={L(sp.simplify(U * V))}-{I(new)}"]),
        ("Решаем новый интеграл", [rf"T:Остаётся интеграл от V·dU, он проще исходного."]),
        *[(_nest_title(t), ls) for t, ls in steps2],
        ("Собираем ответ", [rf"F(x)={Ls(F)}"]),
    ]
    return {"steps": steps, "F": F, "name": f"Интегрирование по частям (U — {rank_name})",
            "why": f"Подынтегральная функция — произведение разных типов функций. По правилу ЛАТЕ за U берём {rank_name}: после дифференцирования она упрощается, а оставшуюся часть dV легко проинтегрировать."}


def _simple_fraction_integral(t):
    """∫ c/(a x + b) dx = (c/a)·ln|a x + b|; остальные дроби — через sympy."""
    num, den = sp.fraction(sp.together(t))
    try:
        if not num.has(x) and sp.Poly(den, x).degree() == 1:
            a_ = sp.Poly(den, x).coeff_monomial(x)
            return sp.simplify(num / a_) * sp.log(sp.Abs(sp.expand(den / a_)))
    except Exception:
        pass
    r = sp.integrate(t, x)
    return None if r.has(sp.Integral) else r


def m_partial(f):
    if not _is_rational(f):
        return None
    num, den = sp.fraction(sp.cancel(f))
    if sp.degree(den, x) < 2 and sp.degree(num, x) < sp.degree(den, x):
        return None
    steps = []
    poly_part, r = sp.Integer(0), num
    if sp.degree(num, x) >= sp.degree(den, x):
        poly_part, r = sp.div(num, den, x)
        steps.append(("Выделяем целую часть (делим многочлен на многочлен)", [
            rf"\frac{{{L(num)}}}{{{L(den)}}}={L(poly_part)}+\frac{{{L(r)}}}{{{L(den)}}}",
            "T:Дробь неправильная (степень числителя не меньше степени знаменателя), поэтому сначала делим с остатком.",
        ]))
    coeff, facs = sp.factor_list(den)
    steps.append(("Раскладываем знаменатель на множители", [rf"{L(den)}={L(sp.factor(den))}"]))
    names = iter(UNKNOWNS)
    terms, unknowns = [], []
    try:
        for fac, mult in facs:
            deg = sp.degree(fac, x)
            for i in range(1, mult + 1):
                if deg == 1:
                    a = next(names)
                    terms.append(a / fac ** i)
                    unknowns.append(a)
                elif deg == 2:
                    b, c2 = next(names), next(names)
                    terms.append((b * x + c2) / fac ** i)
                    unknowns += [b, c2]
                else:
                    return None
    except StopIteration:
        return None
    total = sum(terms)
    steps.append(("Записываем разложение с неизвестными коэффициентами", [
        rf"\frac{{{L(r)}}}{{{L(den)}}}={L(total)}",
        "T:Каждому линейному множителю соответствует дробь A/(x − a), квадратичному, не раскладывающемуся на множители, дробь (Bx + C)/(…). Кратному множителю соответствуют дроби всех степеней до кратности.",
    ]))
    lhs = sp.expand(sp.cancel(total * den))
    rhs = sp.expand(r)
    pl, pr = sp.Poly(lhs, x), sp.Poly(rhs, x)
    top = max(pl.degree(), pr.degree())
    steps.append(("Приводим к общему знаменателю и приравниваем коэффициенты", [
        rf"{L(r)}={L(lhs)}",
        r"\begin{cases}" + r"\\".join(
            rf"{L(pl.coeff_monomial(x ** k))}={L(pr.coeff_monomial(x ** k))}" for k in range(top, -1, -1)) + r"\end{cases}",
        "T:Многочлены равны, когда равны коэффициенты при одинаковых степенях x.",
    ]))
    sol = sp.solve([pl.coeff_monomial(x ** k) - pr.coeff_monomial(x ** k) for k in range(top + 1)], unknowns, dict=True)
    if not sol:
        return None
    sol = sol[0]
    decomposed = total.subs(sol)
    steps.append(("Решаем систему", [", \\quad ".join(rf"{L(k)}={L(v)}" for k, v in sol.items()),
                                     rf"\frac{{{L(r)}}}{{{L(den)}}}={L(decomposed)}"]))
    if sp.simplify(decomposed - r / den) != 0:
        return None
    term_lines, F = [], sp.integrate(poly_part, x) if poly_part != 0 else sp.Integer(0)
    if poly_part != 0:
        term_lines.append(rf"{I(poly_part)}={L(F)}")
    for t in sp.Add.make_args(decomposed):
        Ft = _simple_fraction_integral(t)
        if Ft is None:
            return None
        F += Ft
        term_lines.append(rf"{I(t)}={L(Ft)}")
    steps.append(("Интегрируем простейшие дроби по таблице", [
        r"\int\frac{dx}{x-a}=\ln|x-a|,\quad \int\frac{dx}{(x-a)^k}=\frac{(x-a)^{1-k}}{1-k},\quad \int\frac{dx}{x^2+a^2}=\frac1a\operatorname{arctg}\frac{x}{a}",
        *term_lines]))
    steps.append(("Складываем", [rf"F(x)={L(sp.expand(F, log=False))}"]))
    return {"steps": steps, "F": F, "name": "Разложение на простейшие дроби",
            "why": "Подынтегральная функция — рациональная дробь. Стандартный путь: выделить целую часть, разложить знаменатель на множители и представить дробь суммой простейших, каждая из которых интегрируется по таблице."}


def m_trig(f):
    c, rest = f.as_independent(x)
    pd = rest.as_powers_dict()
    sin_arg = cos_arg = None
    m = n = 0
    for base, e in pd.items():
        if base.func == sp.sin and e.is_Integer and e > 0:
            sin_arg, m = base.args[0], int(e)
        elif base.func == sp.cos and e.is_Integer and e > 0:
            cos_arg, n = base.args[0], int(e)
        else:
            return None
    arg = sin_arg if sin_arg is not None else cos_arg
    if m + n < 2:
        return None
    if arg is None or (sin_arg is not None and cos_arg is not None and sin_arg != cos_arg):
        return None
    a = sp.simplify(arg / x)
    if a.has(x) or a == 0:
        return None
    s_, c_ = sp.sin(arg), sp.cos(arg)
    steps = []
    if m % 2 == 1:
        k = (m - 1) // 2
        eu = -c * (1 - u ** 2) ** k * u ** n / a
        steps += [("Нечётная степень синуса: отделяем один синус", [
            rf"\sin^{{{m}}}\!{L(arg)}\cos^{{{n}}}\!{L(arg)}=\sin^{{{m - 1}}}\!{L(arg)}\cos^{{{n}}}\!{L(arg)}\cdot\sin {L(arg)}",
            rf"\sin^{{{m - 1}}}\!{L(arg)}=\left(1-\cos^2 {L(arg)}\right)^{{{k}}}",
            "T:Оставшийся чётный показатель выражаем через косинус по формуле sin² = 1 − cos².",
        ]), ("Замена u = cos", [
            rf"u=\cos {L(arg)},\qquad du=-{L(a)}\sin {L(arg)}\,dx" if a != 1 else rf"u=\cos x,\qquad du=-\sin x\,dx",
            rf"{I(f)}={I(sp.expand(eu), 'u')}",
        ])]
        Fu = sp.integrate(sp.expand(eu), u)
        F = Fu.subs(u, c_)
        steps += [("Интегрируем по u и возвращаемся", [rf"{L(Fu)}\ \Rightarrow\ F(x)={Ls(F)}"])]
        why = "Нечётная степень синуса: один синус «забираем» в дифференциал, остальные выражаем через косинус. Тогда подстановка u = cos x даёт многочлен от u."
        name = "Подстановка u = cos x (нечётная степень синуса)"
    elif n % 2 == 1:
        k = (n - 1) // 2
        eu = c * (1 - u ** 2) ** k * u ** m / a
        steps += [("Нечётная степень косинуса: отделяем один косинус", [
            rf"\sin^{{{m}}}\!{L(arg)}\cos^{{{n}}}\!{L(arg)}=\sin^{{{m}}}\!{L(arg)}\cos^{{{n - 1}}}\!{L(arg)}\cdot\cos {L(arg)}",
            rf"\cos^{{{n - 1}}}\!{L(arg)}=\left(1-\sin^2 {L(arg)}\right)^{{{k}}}",
            "T:Оставшийся чётный показатель выражаем через синус по формуле cos² = 1 − sin².",
        ]), ("Замена u = sin", [
            rf"u=\sin {L(arg)},\qquad du={L(a)}\cos {L(arg)}\,dx" if a != 1 else rf"u=\sin x,\qquad du=\cos x\,dx",
            rf"{I(f)}={I(sp.expand(eu), 'u')}",
        ])]
        Fu = sp.integrate(sp.expand(eu), u)
        F = Fu.subs(u, s_)
        steps += [("Интегрируем по u и возвращаемся", [rf"{L(Fu)}\ \Rightarrow\ F(x)={Ls(F)}"])]
        why = "Нечётная степень косинуса: один косинус «забираем» в дифференциал, остальные выражаем через синус. Тогда подстановка u = sin x даёт многочлен от u."
        name = "Подстановка u = sin x (нечётная степень косинуса)"
    else:
        t2 = 2 * arg
        reduced = sp.expand(c * ((1 - sp.cos(t2)) / 2) ** (m // 2) * ((1 + sp.cos(t2)) / 2) ** (n // 2))
        F = sp.integrate(f, x)
        if F.has(sp.Integral):
            return None
        steps += [("Понижаем степень по формулам половинного угла", [
            rf"\sin^2 {L(arg)}=\frac{{1-\cos {L(t2)}}}{{2}},\qquad \cos^2 {L(arg)}=\frac{{1+\cos {L(t2)}}}{{2}}",
            rf"{L(f)}={L(reduced)}",
            "T:Если после раскрытия скобок снова встречаются чётные степени, формулу применяем повторно.",
        ]), ("Интегрируем каждое слагаемое", [rf"F(x)={Ls(F)}"])]
        why = "Обе степени чётные, подстановка не помогает. Используем формулы понижения степени sin² = (1 − cos 2x)/2 и cos² = (1 + cos 2x)/2."
        name = "Понижение степени (чётные степени sin и cos)"
    return {"steps": steps, "F": F, "why": why, "name": name}


W, TH = sp.Symbol("w", real=True), sp.Symbol("t", real=True)


def m_trig_subst(f):
    R = _sqrt_quadratic(f)
    if R is None:
        return None
    al, b1, c0 = sp.Poly(R, x).all_coeffs()
    steps, shift, var, fw, R_w = [], None, x, f, R
    if b1 != 0:
        shift = sp.nsimplify(b1 / (2 * al))
        c1 = sp.simplify(c0 - al * shift ** 2)
        R_w = sp.expand(al * W ** 2 + c1)
        fw = f.subs(x, W - shift)
        var, al, c0 = W, al, c1
        steps.append(("Выделяем полный квадрат под корнем", [
            rf"{L(R)}={L(al * (x + shift) ** 2 + c1)}",
            rf"w=x{'+' if shift >= 0 else '-'}{L(abs(shift))},\qquad dw=dx",
            rf"{L(R_w)}\text{{ — теперь нет линейного члена}}",
        ]))
    if al < 0 and c0 > 0:
        a = sp.sqrt(c0 / (-al)); xt = a * sp.sin(TH); rt = sp.sqrt(c0) * sp.cos(TH); back = sp.asin(var / a)
        what = f"Под корнем разность a² − {sp.sstr(var)}²: подставляем {sp.sstr(var)} = a·sin t, тогда корень превращается в a·cos t."
        name = "Тригонометрическая подстановка x = a·sin t"
    elif al > 0 and c0 > 0:
        a = sp.sqrt(c0 / al); xt = a * sp.tan(TH); rt = sp.sqrt(c0) / sp.cos(TH); back = sp.atan(var / a)
        what = f"Под корнем сумма a² + {sp.sstr(var)}²: подставляем {sp.sstr(var)} = a·tg t, тогда корень превращается в a/cos t."
        name = "Тригонометрическая подстановка x = a·tg t"
    elif al > 0 and c0 < 0:
        a = sp.sqrt(-c0 / al); xt = a / sp.cos(TH); rt = sp.sqrt(-c0) * sp.tan(TH); back = sp.acos(a / var)
        what = f"Под корнем разность {sp.sstr(var)}² − a²: подставляем {sp.sstr(var)} = a/cos t, тогда корень превращается в a·tg t."
        name = "Тригонометрическая подстановка x = a/cos t"
    else:
        return None
    ft = fw.replace(lambda z: z.is_Pow and z.exp.is_Rational and z.exp.q == 2 and sp.expand(z.base - R_w) == 0,
                    lambda z: rt ** (2 * z.exp))
    ft = sp.simplify(sp.simplify(ft.subs(var, xt)) * sp.diff(xt, TH))
    if ft.has(var) or ft.has(sp.sqrt):
        return None
    Ft = sp.integrate(ft, TH)
    if Ft.has(sp.Integral):
        return None
    F = sp.simplify(Ft.subs(TH, back))
    if shift is not None:
        F = sp.simplify(F.subs(W, x + shift))
    vname = sp.sstr(var)
    steps += [
        ("Выбираем тригонометрическую подстановку", [
            f"T:{what}",
            rf"{vname}={L(xt)},\qquad dx={L(sp.simplify(sp.diff(xt, TH)))}\,dt,\qquad \sqrt{{{L(R_w)}}}={L(rt)}",
        ]),
        ("Переписываем интеграл через t", [rf"{I(f)}={I(ft, 't')}", "T:Корень исчез, остался интеграл от тригонометрического выражения."]),
        ("Интегрируем по t", [rf"{I(ft, 't')}={L(Ft)}"]),
        ("Возвращаемся к x", [rf"t={L(back)}\ \Rightarrow\ F(x)={Ls(F)}"]),
    ]
    res = {"steps": steps, "F": F, "name": name,
           "why": "В подынтегральной функции есть корень из квадратного трёхчлена. " + what}
    if al > 0 and c0 < 0:
        res["pts"] = [p for p in checks.SAMPLES if p > 0] if shift is None else None
    return res


def m_result_only(f):
    F = sp.integrate(f, x)
    if F.has(sp.Integral):
        return None
    return {"steps": [("Ответ", [rf"{I(f)}={L(F)}+C",
                               "T:Подробный учебный разбор для этого интеграла автоматически не построен. Ответ найден аналитически и проверен дифференцированием."])],
            "F": F, "name": "Результат без пошагового разбора",
            "why": "Для этого интеграла нет подходящего типового приёма среди известных программе. Проверьте ответ дифференцированием: F′(x) должна совпасть с подынтегральной функцией."}


def m_generic(f):
    data = integration_steps(f)
    if not data["ok"] or data["answer"] is None:
        return None
    return {"steps": data["steps"], "F": data["answer"], "name": "Алгоритм SymPy (преобразования подобраны автоматически)",
            "why": "Для этого интеграла нет единого учебного приёма: шаги подобраны алгоритмом. Они математически верны, но порядок может отличаться от привычного."}


# ------------------------------------------------------------
# Выбор способа
# ------------------------------------------------------------
def compute_methods(f, depth=0):
    found = {}
    runners = [("table", lambda: m_table(f)), ("expand", lambda: m_expand(f)), ("subst", lambda: m_subst(f)),
               ("parts", lambda: m_parts(f, depth)), ("partial", lambda: m_partial(f)),
               ("trig", lambda: m_trig(f)), ("trig_subst", lambda: m_trig_subst(f))]
    for mid, run in runners:
        try:
            m = run()
        except Exception:
            m = None
        if m is None or m.get("F") is None or not _ok(m["F"], f, m.get("pts")):
            continue
        m["id"] = mid
        found[mid] = m
    if not found:
        try:
            g = m_generic(f)
        except Exception:
            g = None
        if g is not None and _ok(g["F"], f):
            g["id"] = "generic"
            found["generic"] = g
        else:
            try:
                r = m_result_only(f)
            except Exception:
                r = None
            if r is not None and _ok(r["F"], f):
                r["id"] = "generic"
                found["generic"] = r

    # порядок: как выбрал бы преподаватель
    subst = found.get("subst")
    simple_subst = subst is not None and ops(subst["expr_u"]) <= 4 and _is_direct(subst["expr_u"])
    if f.is_polynomial(x):
        if f.is_Pow and f.base.is_Add and f.exp.is_Integer and f.exp >= 3:
            order = ["subst", "expand", "table"]
        elif f.is_Add:
            order = ["table", "expand"]
        else:
            order = ["expand", "subst", "table"]
    elif _is_rational(f):
        short_table = "table" in found and len(found["table"]["steps"]) <= 2
        order = (["table"] if short_table else []) + (["subst", "partial"] if simple_subst else ["partial", "subst"])
    elif _sqrt_quadratic(f) is not None:
        sqrt_up = any(p.exp.is_Rational and p.exp.q == 2 and p.exp > 0 for p in f.atoms(sp.Pow) if p.base.has(x))
        base_f = f.as_independent(x)[1]
        R_ = _sqrt_quadratic(f)
        canonical_inv = base_f.is_Pow and base_f.exp == sp.Rational(-1, 2) and sp.expand(base_f.base - R_) == 0
        if simple_subst:
            order = ["subst", "trig_subst", "table"]
        elif canonical_inv:
            order = ["table", "trig_subst"]
        else:
            order = ["trig_subst", "table"]
    elif "trig" in found:
        order = ["trig", "subst"]
    elif "parts" in found:
        order = ["subst", "parts"] if simple_subst else ["parts", "subst"]
    else:
        order = ["subst", "table"]
    for m in ("table", "subst", "parts", "partial", "trig", "trig_subst", "expand", "generic"):
        if m not in order:
            order.append(m)
    methods = [found[m] for m in order if m in found]
    return {"kind": describe(f), "methods": methods}


def integral_methods(f):
    """{"kind", "methods":[{"id","name","why","steps","F"}], "value": F}"""
    res = compute_methods(f, 0)
    for m in res["methods"]:
        m["value"] = m.pop("F")
        m["caution"] = None
    res["value"] = res["methods"][0]["value"] if res["methods"] else None
    return res
