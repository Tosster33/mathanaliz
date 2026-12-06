# -*- coding: utf-8 -*-
"""Способы дифференцирования: выбор подходящего и альтернативные решения."""
import sympy as sp

import checks
from engine import tex, x

T, U = sp.Symbol("t", real=True), sp.Symbol("u", real=True)
ELEM = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc, sp.asin, sp.acos, sp.atan, sp.acot,
        sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.exp, sp.log, sp.Abs)


def dx(e):
    return sp.diff(e, x)


def L(e):
    return tex(e)


def Ls(e):
    try:
        return tex(sp.simplify(e))
    except Exception:
        return tex(e)


def is_table(e):
    if not e.has(x) or e == x:
        return True
    if e.is_Pow and e.base == x and not e.exp.has(x):
        return True
    if e.is_Pow and not e.base.has(x) and e.exp == x:
        return True
    return e.func in ELEM and e.args[0] == x


# ------------------------------------------------------------
# Правила дифференцирования (способ по умолчанию)
# ------------------------------------------------------------
def rules_steps(e, steps, depth=0):
    if is_table(e) or depth > 3:
        return
    if e.is_Add:
        terms = list(e.as_ordered_terms())
        lines = [r"(u_1+u_2+\dots)'=u_1'+u_2'+\dots"]
        lines += [rf"u_{{{i}}}={L(t)},\quad u_{{{i}}}'={Ls(dx(t))}" for i, t in enumerate(terms, 1)]
        steps.append(("Правило суммы", lines))
        for t in terms:
            rules_steps(t, steps, depth + 1)
    elif e.is_Mul:
        c, rest = e.as_independent(x)
        if c != 1:
            steps.append(("Вынос постоянного множителя",
                          [r"(c\,u)'=c\,u'", rf"c={L(c)},\quad u={L(rest)},\quad u'={Ls(dx(rest))}"]))
            rules_steps(rest, steps, depth + 1)
        else:
            num, den = sp.fraction(e)
            if den != 1 and den.has(x):
                steps.append(("Правило частного", [
                    r"\left(\frac{u}{v}\right)'=\frac{u'v-uv'}{v^2}",
                    rf"u={L(num)},\quad u'={Ls(dx(num))}",
                    rf"v={L(den)},\quad v'={Ls(dx(den))}",
                ]))
                rules_steps(num, steps, depth + 1)
                rules_steps(den, steps, depth + 1)
            else:
                factors = list(e.as_ordered_factors())
                lines = [r"(u_1u_2\cdots u_n)'=\sum_i u_i'\prod_{j\ne i}u_j"]
                lines += [rf"u_{{{i}}}={L(f)},\quad u_{{{i}}}'={Ls(dx(f))}" for i, f in enumerate(factors, 1)]
                steps.append(("Правило произведения", lines))
                for f in factors:
                    rules_steps(f, steps, depth + 1)
    elif e.is_Pow:
        base, p = e.base, e.exp
        if not p.has(x):
            steps.append(("Степень сложной функции", [
                r"(u^n)'=n\,u^{n-1}\cdot u'",
                rf"u={L(base)},\quad n={L(p)},\quad u'={Ls(dx(base))}"]))
            rules_steps(base, steps, depth + 1)
        elif not base.has(x):
            steps.append(("Показательная функция", [
                r"(a^u)'=a^u\ln a\cdot u'",
                rf"a={L(base)},\quad u={L(p)},\quad u'={Ls(dx(p))}"]))
            rules_steps(p, steps, depth + 1)
        else:
            steps.append(("Степенно-показательная функция", [
                r"(u^v)'=u^v\left(v'\ln u+\frac{v\,u'}{u}\right)",
                rf"u={L(base)},\quad v={L(p)}"]))
            rules_steps(base, steps, depth + 1)
            rules_steps(p, steps, depth + 1)
    elif e.func in ELEM and len(e.args) == 1:
        inner = e.args[0]
        outer = sp.diff(e.func(T), T).subs(T, U)
        steps.append(("Правило сложной функции", [
            r"(f(u))'=f'(u)\cdot u'",
            rf"f(u)={L(e.func(U))},\quad u={L(inner)}",
            rf"f'(u)={L(outer)},\quad u'={Ls(dx(inner))}"]))
        rules_steps(inner, steps, depth + 1)
    else:
        steps.append(("Общий случай", [rf"\left({L(e)}\right)'={Ls(dx(e))}"]))
    if depth > 0:
        steps.append(("Результат для части выражения", [rf"\left({L(e)}\right)'={Ls(dx(e))}"]))


def _table_steps(e):
    return [("Табличная производная", [rf"\left({L(e)}\right)'={Ls(dx(e))}"])]


def _rules_block(e):
    steps = []
    rules_steps(e, steps)
    return steps or _table_steps(e)


# ------------------------------------------------------------
# Анализ структуры
# ------------------------------------------------------------
def _factors_count(e):
    n, d = sp.fraction(e)
    return len([f for f in sp.Mul.make_args(n) if f.has(x)]) + len([f for f in sp.Mul.make_args(d) if f.has(x)])


def describe(e):
    if is_table(e):
        return "Табличная производная."
    if e.is_Add:
        return "Сумма нескольких слагаемых."
    if e.is_Mul:
        c, rest = e.as_independent(x)
        num, den = sp.fraction(rest)
        if den != 1 and den.has(x):
            return "Частное двух функций" + (" с постоянным множителем." if c != 1 else ".")
        return f"Произведение {len([f for f in rest.args if f.has(x)]) or 2} множителей" + (" с постоянным множителем." if c != 1 else ".")
    if e.is_Pow:
        if e.exp.has(x) and e.base.has(x):
            return "Степенно-показательная функция u^v: переменная и в основании, и в показателе."
        if e.exp.has(x):
            return "Показательная функция a^u."
        return "Степень сложной функции uⁿ (u — не просто x)."
    if e.func in ELEM:
        return f"Сложная функция: внешняя функция от выражения {sp.sstr(e.args[0])}."
    return "Составное выражение."


# ------------------------------------------------------------
# Альтернативные способы
# ------------------------------------------------------------
def _simplified(e):
    best, label = None, None
    tries = (
        ("сократили дробь", sp.cancel),
        ("применили свойства логарифма", lambda z: sp.expand_log(z, force=True)),
        ("применили тригонометрические формулы", sp.trigsimp),
        ("применили свойства степеней", sp.powsimp),
        ("упростили выражение", sp.simplify),
    )
    base = sp.count_ops(e)
    strong = False
    for name, fn in tries:
        try:
            c = fn(e)
        except Exception:
            continue
        if c == e:
            continue
        cost = sp.count_ops(c)
        is_strong = cost <= 0.7 * base or (name == "применили свойства логарифма" and e.has(sp.log))
        if cost <= base and (best is None or (is_strong, -cost) > (strong, -sp.count_ops(best))):
            best, label, strong = c, name, is_strong
    return best, label, strong


def _is_monomial_den(den):
    try:
        return den.has(x) and sp.Poly(den, x).is_monomial
    except Exception:
        return False


def _method_log_diff(e, result):
    log_expr = sp.expand_log(sp.log(sp.Abs(e)) if not e.is_positive else sp.log(e), force=True)
    log_expr = log_expr.replace(sp.Abs, lambda a: a) if log_expr.has(sp.Abs) else log_expr
    derivative_of_log = sp.diff(log_expr, x)
    steps = [
        ("Логарифмируем обе части", [
            rf"y={L(e)}",
            rf"\ln|y|={L(log_expr)}",
            r"\text{Свойства: }\ln(ab)=\ln a+\ln b,\ \ln\frac{a}{b}=\ln a-\ln b,\ \ln a^{k}=k\ln a",
        ]),
        ("Дифференцируем обе части по x", [
            r"\frac{y'}{y}=(\ln|y|)'",
            rf"\frac{{y'}}{{y}}={Ls(derivative_of_log)}",
        ]),
        ("Выражаем y′", [
            rf"y'=y\cdot\left({Ls(derivative_of_log)}\right)",
            rf"y'={Ls(result)}",
        ]),
    ]
    return steps


def derivative_methods(expr):
    """{"kind", "methods":[{"id","name","why","caution","steps","value"}], "value"}"""
    result = sp.diff(expr, x)
    kind = describe(expr)
    methods = []

    def add(mid, name, why, steps, value, caution=None):
        status = checks.check_derivative(expr, value, 1, checks.SAMPLES[:8])[0]
        if status != "bad":
            methods.append({"id": mid, "name": name, "why": why, "caution": caution,
                            "steps": steps, "value": value})

    rules = _rules_block(expr)
    # --- упрощение заранее
    simple, simple_label, simple_strong = _simplified(expr)
    simp_step = None
    if simple is not None:
        simp_step = [("Сначала упрощаем функцию", [
            rf"f(x)={L(expr)}",
            rf"\text{{{simple_label}:}}\quad f(x)={L(simple)}",
        ])] + _rules_block(simple)
    # --- почленное деление
    num, den = sp.fraction(expr)
    termwise = None
    if den != 1 and _is_monomial_den(den) and num.is_Add:
        expanded = sp.expand(expr)
        if expanded != expr and expanded.is_Add:
            termwise = [("Делим числитель на знаменатель почленно", [
                rf"\frac{{{L(num)}}}{{{L(den)}}}={L(expanded)}",
                r"\text{Дробь с одночленом в знаменателе проще превратить в сумму, чем применять правило частного.}",
            ])] + _rules_block(expanded)
    # --- логарифмическое дифференцирование
    log_ok = (expr.is_Pow and expr.exp.has(x)) or (_factors_count(expr) >= 3 and (expr.is_Mul or expr.is_Pow))
    log_steps = _method_log_diff(expr, result) if log_ok else None

    # --- выбор рекомендуемого
    order = []
    if expr.is_Pow and expr.exp.has(x) and expr.base.has(x):
        order = ["log_diff", "rules"]
    elif termwise is not None:
        order = ["termwise", "simplify", "rules"]
    elif simple is not None and simple_strong:
        order = ["simplify", "rules"]
    elif log_ok and _factors_count(expr) >= 3:
        order = ["log_diff", "rules"]
    else:
        order = ["rules", "simplify", "log_diff"]
    for m in ("rules", "simplify", "termwise", "log_diff"):
        if m not in order:
            order.append(m)

    builders = {
        "rules": lambda: add("rules", "Правила дифференцирования",
            "Раскладываем функцию на части и применяем правила: сумма, произведение, частное, цепное правило. Это универсальный способ, он работает всегда.",
            rules, result),
        "simplify": lambda: simple is not None and add("simplify", "Сначала упростить, потом дифференцировать",
            f"Выражение можно заметно упростить ({simple_label}). Производная упрощённой функции считается быстрее и с меньшим риском ошибки. "
            "Не забудьте, что упрощение не должно менять область определения.",
            simp_step, sp.diff(simple, x),
            "Если при упрощении сократили множитель, исключённые точки остаются выколотыми." if simple_label == "сократили дробь" else None),
        "termwise": lambda: termwise is not None and add("termwise", "Почленное деление, затем правила",
            "В знаменателе одночлен, поэтому дробь можно разбить на сумму степеней x и дифференцировать каждое слагаемое, не используя правило частного.",
            termwise, sp.diff(sp.expand(expr), x)),
        "log_diff": lambda: log_steps is not None and add("log_diff", "Логарифмическое дифференцирование",
            ("Переменная стоит и в основании, и в показателе, поэтому обычные правила не работают: логарифм превращает степень в произведение."
             if expr.is_Pow and expr.exp.has(x) and expr.base.has(x) else
             "Много множителей и степеней: после логарифмирования произведение превращается в сумму, и дифференцировать намного проще."),
            log_steps, result, "Логарифм определён при y > 0; для y < 0 берут ln|y|, итоговая формула та же."),
    }
    built = {}
    for m in order:
        builders[m]()
    methods.sort(key=lambda mm: order.index(mm["id"]))
    return {"kind": kind, "methods": methods, "value": result}
