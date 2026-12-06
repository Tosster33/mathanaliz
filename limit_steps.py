# -*- coding: utf-8 -*-
"""Пошаговое решение пределов. Не зависит от Streamlit; выполняется в рабочем процессе."""
import sympy as sp

from engine import tex, x

MAX_DEPTH = 5


def _lim(e, p, d="+"):
    if p.is_infinite:
        return sp.limit(e, x, p)
    return sp.limit(e, x, p, dir=d)


def _is_inf(v):
    return v in (sp.oo, -sp.oo, sp.zoo) or v.is_infinite is True


def _finite(v):
    return v is not None and v.is_number and v.is_finite is True and not v.has(sp.nan, sp.zoo)


def _same(a, b):
    try:
        if a == b:
            return True
        if _is_inf(a) or _is_inf(b):
            return a == b
        return sp.simplify(a - b) == 0
    except Exception:
        return False


def _arrow(p, d):
    side = {"+": "^{+}", "-": "^{-}"}.get(d, "") if not p.is_infinite else ""
    return rf"x\to {tex(p)}{side}"


def _L(e, p, d):
    return rf"\lim_{{{_arrow(p, d)}}}"


def _has_sqrt(t):
    return any(a.exp.is_Rational and a.exp.q == 2 for a in t.atoms(sp.Pow))


def _form(num, den, p, d):
    ln, ld = _lim(num, p, d), _lim(den, p, d)
    if ln == 0 and ld == 0:
        return "0/0"
    if _is_inf(ln) and _is_inf(ld):
        return "∞/∞"
    return None


# ------------------------------------------------------------
# Приёмы
# ------------------------------------------------------------
def _direct(e, p, d, steps):
    if e.is_Pow and e.exp.has(x):
        return None
    try:
        val = e.subs(x, p)
    except Exception:
        return None
    if not _finite(val):
        return None
    if p.is_infinite:
        steps.append(("Подставляем бесконечность", [rf"{_L(e, p, d)}{tex(e)}={tex(val)}"]))
    else:
        steps.append(("Подставляем значение", [
            rf"\left.{tex(e)}\right|_{{x={tex(p)}}}={tex(val)}",
            r"\text{Выражение непрерывно в этой точке, поэтому предел равен его значению.}",
        ]))
    return val


def _polynomial_infinity(e, p, d, steps):
    if not p.is_infinite or not e.is_polynomial(x):
        return None
    poly = sp.Poly(e, x)
    lead, deg = poly.LC(), poly.degree()
    if deg == 0:
        return None
    sign = lead * (1 if p == sp.oo else (-1) ** deg)
    value = sp.oo if sign > 0 else -sp.oo
    steps.append(("Старший член многочлена", [
        rf"{_L(e, p, d)}{tex(e)}=\lim {tex(lead * x ** deg)}={tex(value)}",
        r"\text{При } |x|\to\infty \text{ определяющим является слагаемое старшей степени.}",
    ]))
    return value


def _rational_infinity(e, p, d, steps):
    if not p.is_infinite or not e.is_rational_function(x):
        return None
    num, den = sp.fraction(sp.cancel(sp.together(e)))
    if not den.has(x) or not num.has(x):
        return None
    pn, pd = sp.Poly(num, x), sp.Poly(den, x)
    dn, dd = pn.degree(), pd.degree()
    m = max(dn, dd)
    steps.append(("Делим числитель и знаменатель на старшую степень", [
        rf"{_L(e, p, d)}\frac{{{tex(num)}}}{{{tex(den)}}}="
        rf"{_L(e, p, d)}\frac{{{tex(sp.expand(num / x ** m))}}}{{{tex(sp.expand(den / x ** m))}}}",
        rf"\text{{Деление на }}x^{{{m}}}\text{{; слагаемые вида }}c/x^k\text{{ при }}x\to\infty\text{{ стремятся к 0.}}",
    ]))
    if dn < dd:
        value = sp.Integer(0)
        why = r"\text{Степень числителя меньше степени знаменателя: предел равен 0.}"
    elif dn == dd:
        value = sp.nsimplify(pn.LC() / pd.LC())
        why = rf"\text{{Степени равны: предел равен отношению старших коэффициентов }}\frac{{{tex(pn.LC())}}}{{{tex(pd.LC())}}}."
    else:
        sign = (pn.LC() / pd.LC()) * (1 if p == sp.oo else (-1) ** (dn - dd))
        value = sp.oo if sign > 0 else -sp.oo
        why = r"\text{Степень числителя больше степени знаменателя: предел бесконечен.}"
    steps.append(("Результат", [why, rf"\lim={tex(value)}"]))
    return value


def _nonzero_over_zero(e, p, d, steps, depth):
    """c/0 при конечном x → a: знак знаменателя определяет ±∞."""
    if p.is_infinite or d not in ("+", "-"):
        return None
    num, den = sp.fraction(e)
    if not den.has(x):
        return None
    ln, ld = _lim(num, p, d), _lim(den, p, d)
    if not (_finite(ln) and ln != 0 and ld == 0):
        return None
    eps = sp.Rational(1, 10 ** 6) * (1 if d == "+" else -1)
    s_den = sp.sign(sp.N(den.subs(x, p + eps), 30))
    if s_den == 0:
        return None
    s_num = sp.sign(ln)
    value = sp.oo if s_num * s_den > 0 else -sp.oo
    sign_word = "положителен" if s_den > 0 else "отрицателен"
    steps.append(("Числитель не равен нулю, знаменатель стремится к нулю", [
        rf"\text{{Числитель}}\to {tex(ln)}\neq 0,\qquad \text{{знаменатель}}\to 0",
        rf"\text{{При }}{_arrow(p, d)}\text{{ знаменатель {sign_word}, поэтому дробь уходит в }}{tex(value)}",
    ]))
    return value


def _rational_cancel(e, p, d, steps, depth):
    if p.is_infinite or not e.is_rational_function(x):
        return None
    num, den = sp.fraction(sp.together(e))
    if not den.has(x):
        return None
    if sp.simplify(num.subs(x, p)) != 0 or sp.simplify(den.subs(x, p)) != 0:
        return None
    steps.append(("Неопределённость 0/0: раскладываем на множители", [
        rf"{tex(num)}={tex(sp.factor(num))},\qquad {tex(den)}={tex(sp.factor(den))}"]))
    reduced = sp.cancel(e)
    steps.append(("Сокращаем общий множитель", [rf"{_L(e, p, d)}{tex(e)}={_L(e, p, d)}{tex(reduced)}"]))
    return _solve(reduced, p, d, steps, depth + 1)


SMALL = {sp.sin: "sin", sp.tan: "tan", sp.asin: "arcsin", sp.atan: "arctan", sp.sinh: "sinh", sp.tanh: "tanh"}


def _match_small(t, p, d):
    """Распознаёт бесконечно малую вида F(g) ~ g. Возвращает (g, формула) или None."""
    g, name = None, None
    if t.func in SMALL and len(t.args) == 1:
        g, name = t.args[0], SMALL[t.func]
        formula = rf"\lim_{{u\to0}}\frac{{\{name} u}}{{u}}=1"
    elif sp.expand(t + 1).func == sp.exp:
        g = sp.expand(t + 1).args[0]
        formula = r"\lim_{u\to0}\frac{e^{u}-1}{u}=1"
    elif t.func == sp.log:
        g = t.args[0] - 1
        formula = r"\lim_{u\to0}\frac{\ln(1+u)}{u}=1"
    if g is None or not g.has(x):
        return None
    try:
        if _lim(g, p, d) != 0:
            return None
    except Exception:
        return None
    return g, formula


def _remarkable_first(e, p, d, steps, depth):
    num, den = sp.fraction(e)
    if not den.has(x):
        return None
    mn, md = _match_small(num, p, d), _match_small(den, p, d)
    if mn and md:
        g1, g2 = mn[0], md[0]
        ratio = sp.simplify(g1 / g2)
        steps.append(("Первый замечательный предел", [
            mn[1],
            rf"u_1={tex(g1)}\to0,\quad u_2={tex(g2)}\to0",
            rf"{_L(e, p, d)}{tex(e)}={_L(e, p, d)}\frac{{u_1}}{{u_2}}={_L(e, p, d)}{tex(ratio)}",
        ]))
        return _solve(ratio, p, d, steps, depth + 1)
    if mn:
        g, formula = mn
        c = sp.simplify(den / g)
        if not c.has(x):
            steps.append(("Первый замечательный предел", [
                formula, rf"u={tex(g)}\to0",
                rf"{_L(e, p, d)}{tex(e)}={_L(e, p, d)}\frac{{F(u)}}{{u}}\cdot\frac{{u}}{{{tex(den)}}}=1\cdot\frac{{1}}{{{tex(c)}}}",
            ]))
            return 1 / c
        ratio = sp.simplify(g / den)
        steps.append(("Первый замечательный предел", [
            formula, rf"u={tex(g)}\to0",
            rf"{_L(e, p, d)}{tex(e)}={_L(e, p, d)}\frac{{F(u)}}{{u}}\cdot{tex(ratio)}",
        ]))
        return _solve(ratio, p, d, steps, depth + 1)
    if md:
        g, formula = md
        c = sp.simplify(num / g)
        if not c.has(x):
            steps.append(("Первый замечательный предел", [
                formula, rf"u={tex(g)}\to0",
                rf"{_L(e, p, d)}{tex(e)}={_L(e, p, d)}\frac{{{tex(num)}}}{{u}}\cdot\frac{{u}}{{F(u)}}={tex(c)}\cdot1",
            ]))
            return c
        ratio = sp.simplify(num / g)
        steps.append(("Первый замечательный предел", [
            formula, rf"u={tex(g)}\to0",
            rf"{_L(e, p, d)}{tex(e)}={_L(e, p, d)}{tex(ratio)}\cdot\frac{{u}}{{F(u)}}",
        ]))
        return _solve(ratio, p, d, steps, depth + 1)
    # 1 - cos g  ~  g^2 / 2
    if sp.expand(1 - num).func == sp.cos:
        g = sp.expand(1 - num).args[0]
        try:
            if g.has(x) and _lim(g, p, d) == 0:
                c = sp.simplify(den / g ** 2)
                if not c.has(x):
                    steps.append(("Замечательный предел для косинуса", [
                        r"\lim_{u\to0}\frac{1-\cos u}{u^{2}}=\frac{1}{2}", rf"u={tex(g)}\to0",
                        rf"{_L(e, p, d)}{tex(e)}=\frac{{1}}{{2}}\cdot\frac{{1}}{{{tex(c)}}}",
                    ]))
                    return sp.Rational(1, 2) / c
        except Exception:
            pass
    return None


def _one_to_infinity(e, p, d, steps, depth):
    if not e.is_Pow or not e.exp.has(x):
        return None
    b, ex = e.as_base_exp()
    lb, le = _lim(b, p, d), _lim(ex, p, d)
    if lb == 1 and _is_inf(le):
        inner = sp.simplify(ex * (b - 1))
        steps.append(("Неопределённость 1^∞: второй замечательный предел", [
            r"u^{v}=e^{v\ln u},\qquad \ln u\sim u-1\ \ (u\to1)",
            rf"{_L(e, p, d)}u^v=e^{{\lim v(u-1)}},\quad u={tex(b)},\ v={tex(ex)}",
            rf"\text{{Находим предел показателя: }}{_L(e, p, d)}{tex(inner)}",
        ]))
        L_inner = _solve(inner, p, d, steps, depth + 1)
        if L_inner is None:
            return None
        steps.append(("Результат", [rf"\lim = e^{{{tex(L_inner)}}}={tex(sp.exp(L_inner))}"]))
        return sp.exp(L_inner)
    if (lb == 0 and le == 0) or (_is_inf(lb) and le == 0):
        kind = "0^0" if lb == 0 else "∞^0"
        inner = ex * sp.log(b)
        steps.append((f"Неопределённость {kind}: логарифмируем", [
            r"u^{v}=e^{v\ln u}",
            rf"\text{{Находим предел показателя: }}{_L(e, p, d)}{tex(inner)}",
        ]))
        L_inner = _solve(inner, p, d, steps, depth + 1)
        if L_inner is None:
            return None
        steps.append(("Результат", [rf"\lim=e^{{{tex(L_inner)}}}={tex(sp.exp(L_inner))}"]))
        return sp.exp(L_inner)
    return None


def _divide_leading(e, p, d, steps, depth):
    """∞/∞ при x → ±∞ для дробей с корнями и другими не рациональными выражениями."""
    if not p.is_infinite:
        return None
    num, den = sp.fraction(e)
    if not den.has(x) or _form(num, den, p, d) != "∞/∞":
        return None
    kn = sp.limit(x * sp.diff(num, x) / num, x, p)
    kd = sp.limit(x * sp.diff(den, x) / den, x, p)
    if not (kn.is_Rational and kd.is_Rational):
        return None
    m = max(kn, kd)
    qn, qd = sp.simplify(num / x ** m), sp.simplify(den / x ** m)
    cn, cd = _lim(qn, p, d), _lim(qd, p, d)
    if cd == 0 or not (_finite(cn) and _finite(cd)):
        return None
    steps.append(("Делим числитель и знаменатель на старшую степень x", [
        rf"\text{{Старшая степень: }}x^{{{tex(m)}}}",
        rf"{_L(e, p, d)}\frac{{{tex(num)}}}{{{tex(den)}}}={_L(e, p, d)}\frac{{{tex(qn)}}}{{{tex(qd)}}}",
        rf"\text{{Числитель}}\to {tex(cn)},\qquad \text{{знаменатель}}\to {tex(cd)}",
    ]))
    return cn / cd


def _conjugate(e, p, d, steps, depth):
    if e.is_Add and len(e.args) == 2 and any(_has_sqrt(t) for t in e.args):
        a, b = e.args
        conj = a - b
        numer = sp.simplify(sp.expand(a ** 2 - b ** 2))
        steps.append(("Неопределённость ∞−∞: умножаем и делим на сопряжённое", [
            rf"\left({tex(a)}+{tex(b)}\right)\cdot\frac{{{tex(conj)}}}{{{tex(conj)}}}=\frac{{{tex(numer)}}}{{{tex(conj)}}}"]))
        return _solve(numer / conj, p, d, steps, depth + 1)
    num, den = sp.fraction(e)
    if not den.has(x) or _form(num, den, p, d) != "0/0":
        return None
    for which, label in ((num, "числителе"), (den, "знаменателе")):
        if which.is_Add and len(which.args) == 2 and _has_sqrt(which):
            a, b = which.args
            conj = a - b
            squared = sp.simplify(sp.expand(which * conj))
            if which is num:
                new_num, new_den = squared, sp.simplify(sp.expand(den * conj))
            else:
                new_num, new_den = sp.simplify(sp.expand(num * conj)), squared
            steps.append((f"Иррациональность в {label}: умножаем на сопряжённое", [
                rf"\frac{{{tex(num)}}}{{{tex(den)}}}=\frac{{{tex(num)}}}{{{tex(den)}}}\cdot\frac{{{tex(conj)}}}{{{tex(conj)}}}"
                rf"=\frac{{{tex(new_num)}}}{{{tex(new_den)}}}",
            ]))
            return _solve(sp.simplify(new_num / new_den), p, d, steps, depth + 1)
    return None


def _lhopital_pair(num, den, p, d, steps, depth, rewritten=False):
    cur_n, cur_d = num, den
    for k in range(1, 5):
        dn, dd = sp.diff(cur_n, x), sp.diff(cur_d, x)
        if dd == 0:
            return None
        ratio = sp.simplify(dn / dd)
        steps.append((f"Правило Лопиталя (шаг {k})", [
            rf"{_L(num / den, p, d)}\frac{{{tex(cur_n)}}}{{{tex(cur_d)}}}="
            rf"{_L(num / den, p, d)}\frac{{{tex(dn)}}}{{{tex(dd)}}}={_L(num / den, p, d)}{tex(ratio)}"]))
        mark = len(steps)
        direct = _direct(ratio, p, d, steps)
        if direct is not None:
            return direct
        del steps[mark:]
        try:
            if _form(dn, dd, p, d) is None:
                return _solve(ratio, p, d, steps, depth + 1)
        except Exception:
            return None
        cur_n, cur_d = dn, dd
    return None


def _lhopital(e, p, d, steps, depth):
    num, den = sp.fraction(e)
    if not den.has(x):
        return None
    form = _form(num, den, p, d)
    if form is None:
        return None
    steps.append((f"Неопределённость {form}", [
        r"\text{Применяем правило Лопиталя: }\lim\frac{f}{g}=\lim\frac{f'}{g'}"]))
    return _lhopital_pair(num, den, p, d, steps, depth)


def _principal_parts(e, p, d, steps, depth):
    if p.is_infinite:
        return None
    num, den = sp.fraction(e)
    if not den.has(x) or _form(num, den, p, d) != "0/0":
        return None
    t = sp.Symbol("t", real=True)
    nt, dt = num.subs(x, p + t), den.subs(x, p + t)
    ln_, ld_ = nt.as_leading_term(t), dt.as_leading_term(t)
    ratio = sp.simplify(ln_ / ld_)
    steps.append(("Главные части (эквивалентные бесконечно малые)", [
        rf"t=x-{tex(p)}\to0",
        rf"{tex(num)}\sim {tex(ln_)},\qquad {tex(den)}\sim {tex(ld_)}",
        rf"\lim\frac{{{tex(num)}}}{{{tex(den)}}}=\lim\frac{{{tex(ln_)}}}{{{tex(ld_)}}}=\lim {tex(ratio)}",
    ]))
    return sp.limit(ratio, t, 0, dir=d if d in "+-" else "+")


def _zero_times_infinity(e, p, d, steps, depth):
    if not e.is_Mul or sp.fraction(e)[1].has(x):
        return None
    zero_part, inf_part = [], []
    for a in e.args:
        v = _lim(a, p, d)
        if v == 0:
            zero_part.append(a)
        elif _is_inf(v):
            inf_part.append(a)
    if not zero_part or not inf_part or len(zero_part) + len(inf_part) != len(e.args):
        return None
    zero, inf = sp.Mul(*zero_part), sp.Mul(*inf_part)
    options = [(zero, sp.simplify(1 / inf)), (inf, sp.simplify(1 / zero))]
    if inf.has(sp.log):
        options.reverse()
    for num, den in options:
        mark = len(steps)
        steps.append(("Неопределённость 0·∞: переписываем как дробь", [
            rf"{tex(e)}=\frac{{{tex(num)}}}{{{tex(den)}}}"]))
        val = _lhopital_pair(num, den, p, d, steps, depth)
        if val is not None:
            return val
        del steps[mark:]
    return None


def _infinity_minus_infinity(e, p, d, steps, depth):
    if not e.is_Add:
        return None
    lims = [_lim(t, p, d) for t in e.args]
    if sp.oo in lims and -sp.oo in lims:
        new = sp.together(e)
        if new == e:
            return None
        steps.append(("Неопределённость ∞−∞: приводим к общему знаменателю", [
            rf"{tex(e)}={tex(new)}"]))
        return _solve(new, p, d, steps, depth + 1)
    return None


# ------------------------------------------------------------
# Диспетчер
# ------------------------------------------------------------
def _attempt(steps, fn, *args):
    mark = len(steps)
    try:
        val = fn(*args)
    except Exception:
        val = None
    if val is None:
        del steps[mark:]
    return val


_ACTIVE = set()

TECHNIQUES = [
    ("direct", _direct, False), ("poly", _polynomial_infinity, False),
    ("rational_inf", _rational_infinity, False), ("sign", _nonzero_over_zero, True),
    ("factor", _rational_cancel, True), ("exp_log", _one_to_infinity, True),
    ("remarkable", _remarkable_first, True), ("divide_leading", _divide_leading, True),
    ("conjugate", _conjugate, True), ("common_den", _infinity_minus_infinity, True),
    ("zero_inf", _zero_times_infinity, True), ("lhopital", _lhopital, True),
    ("principal", _principal_parts, True),
]


def _solve(e, p, d, steps, depth, only=None):
    key = (sp.srepr(e), sp.srepr(p), d)
    if depth > MAX_DEPTH or key in _ACTIVE:
        return None
    _ACTIVE.add(key)
    try:
        return _solve_inner(e, p, d, steps, depth, only)
    finally:
        _ACTIVE.discard(key)


def _solve_inner(e, p, d, steps, depth, only=None):
    for tid, fn, needs_depth in TECHNIQUES:
        if only is not None and tid not in only:
            continue
        extra = (depth,) if needs_depth else ()
        val = _attempt(steps, fn, e, p, d, steps, *extra)
        if val is not None:
            return val
    return None


FORM_TEX = {
    "0/0": r"\frac{0}{0}", "∞/∞": r"\frac{\infty}{\infty}", "0·∞": r"0\cdot\infty",
    "∞−∞": r"\infty-\infty", "1^∞": r"1^{\infty}", "0^0": r"0^{0}", "∞^0": r"\infty^{0}",
    "c/0": r"\frac{c}{0}",
}


def _form_name(e, p, d):
    """Вид неопределённости при прямой подстановке (или None)."""
    try:
        num, den = sp.fraction(e)
        if den != 1 and den.has(x):
            form = _form(num, den, p, d)
            if form:
                return form
            if not p.is_infinite:
                ln_, ld_ = _lim(num, p, d), _lim(den, p, d)
                if _finite(ln_) and ln_ != 0 and ld_ == 0:
                    return "c/0"
        if e.is_Mul:
            lims = [_lim(a, p, d) for a in e.args]
            if any(v == 0 for v in lims) and any(_is_inf(v) for v in lims):
                return "0·∞"
        if e.is_Add:
            lims = [_lim(t, p, d) for t in e.args]
            if sp.oo in lims and -sp.oo in lims:
                return "∞−∞"
        if e.is_Pow and e.exp.has(x):
            lb, le = _lim(e.base, p, d), _lim(e.exp, p, d)
            if lb == 1 and _is_inf(le):
                return "1^∞"
            if lb == 0 and le == 0:
                return "0^0"
            if _is_inf(lb) and le == 0:
                return "∞^0"
    except Exception:
        pass
    return None


def _intro_step(e, p, d):
    try:
        val = e.subs(x, p)
    except Exception:
        val = sp.nan
    shown = r"\text{не определено}" if val.has(sp.nan) else tex(val)
    lines = [rf"f({tex(p)})\to {shown}"]
    form = _form_name(e, p, d)
    if form == "c/0":
        lines.append(r"\text{Подстановка даёт }\frac{c}{0}\text{, где }c\ne0\text{: предел бесконечен.}")
    elif form:
        lines.append(rf"\text{{Прямая подстановка не даёт числа: неопределённость вида }}{FORM_TEX[form]}")
    else:
        lines.append(r"\text{Прямая подстановка не даёт конечного числа.}")
    return ("Пробуем подставить значение", lines)


def limit_solution(expr, p, d="+"):
    """Возвращает {"steps": [(заголовок, [latex])], "value": предел, "method": bool}."""
    value = _lim(expr, p, d)
    steps = []
    attempt = _solve(expr, p, d, steps, 0)
    used = attempt is not None and steps and _same(attempt, value)
    if used and not steps[0][0].startswith("Подставляем"):
        steps.insert(0, _intro_step(expr, p, d))
    if not used:
        steps = [("Вычисление предела", [
            rf"{_L(expr, p, d)}{tex(expr)}={tex(value)}",
            r"\text{Подробный разбор для этого вида предела автоматически не построен.}"])]
    return {"steps": steps, "value": value, "method": bool(used)}


# ------------------------------------------------------------
# Способы решения: классификация, выбор и альтернативы
# ------------------------------------------------------------
CANON = {  # способ -> набор внутренних приёмов
    "direct": {"direct"}, "leading": {"poly", "rational_inf", "divide_leading"},
    "sign": {"sign"}, "factor": {"factor"}, "exp_log": {"exp_log"},
    "remarkable": {"remarkable"}, "conjugate": {"conjugate"},
    "common_den": {"common_den"}, "zero_inf": {"zero_inf"},
    "lhopital": {"lhopital"}, "principal": {"principal"},
}
METHOD_NAMES = {
    "direct": "Прямая подстановка",
    "leading": "Деление на старшую степень",
    "sign": "Анализ знака знаменателя",
    "factor": "Разложение на множители и сокращение",
    "exp_log": "Логарифмирование: u^v = e^{v ln u}",
    "remarkable": "Замечательные пределы",
    "conjugate": "Умножение на сопряжённое выражение",
    "common_den": "Приведение к общему знаменателю",
    "zero_inf": "Преобразование 0·∞ в дробь",
    "lhopital": "Правило Лопиталя",
    "principal": "Эквивалентные бесконечно малые (главные части)",
}
METHOD_WHY = {
    "direct": "Функция определена и непрерывна в этой точке, поэтому предел равен её значению. Это всегда первая попытка.",
    "leading": "При x → ∞ главную роль играют старшие степени. Делим числитель и знаменатель на старшую степень x: все остальные слагаемые вида c/xᵏ стремятся к нулю.",
    "sign": "Числитель стремится к ненулевому числу, а знаменатель к нулю, поэтому ответ ±∞. Знак определяется знаком знаменателя с нужной стороны.",
    "factor": "Это дробь из многочленов (или рациональных выражений) вида 0/0. Числитель и знаменатель делятся на (x − a); после сокращения неопределённость исчезает. Для рациональных дробей это обычно самый короткий путь.",
    "exp_log": "Неопределённости 1^∞, 0⁰ и ∞⁰ раскрываются через тождество u^v = e^{v·ln u}: задача сводится к пределу показателя v·ln u (для 1^∞ достаточно v·(u − 1)).",
    "remarkable": "В выражении виден вид sin u / u, tg u / u, (eᵘ − 1)/u, ln(1 + u)/u или (1 − cos u)/u² при u → 0. Это замечательные пределы с известными значениями (1, 1, 1, 1 и ½).",
    "conjugate": "В выражении есть иррациональность (корень) в разности или в числителе или знаменателе. Умножение на сопряжённое по формуле (a − b)(a + b) = a² − b² убирает корни и снимает неопределённость.",
    "common_den": "Неопределённость ∞ − ∞ раскрывается объединением слагаемых в одну дробь: для дроби уже есть приёмы (сокращение, Лопиталь).",
    "zero_inf": "Произведение 0·∞ переписываем как дробь u·v = u/(1/v) и дальше решаем как 0/0 или ∞/∞ (обычно правилом Лопиталя).",
    "lhopital": "Универсальный способ для неопределённостей 0/0 и ∞/∞: отношение функций заменяется отношением производных. Условия: производные существуют, а предел отношения производных существует. Часто длиннее, чем специальные приёмы.",
    "principal": "Заменяем числитель и знаменатель их главными (первыми ненулевыми) членами разложения в ряд Тейлора, например sin t ∼ t, 1 − cos t ∼ t²/2, eᵗ − 1 ∼ t, ln(1 + t) ∼ t. Остаётся предел простого отношения.",
}


def _has_trig_exp(e):
    return e.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.asin, sp.acos, sp.atan, sp.exp, sp.log, sp.sinh, sp.cosh)


def _describe(e, p, d, form):
    where = f"x → {sp.sstr(p)}" + ("" if p.is_infinite or d == "+-" else ("⁺" if d == "+" else "⁻"))
    traits = []
    if e.is_rational_function(x) and sp.fraction(e)[1].has(x):
        traits.append("рациональная дробь")
    elif _has_sqrt(e):
        traits.append("с корнем")
    if e.has(sp.sin, sp.cos, sp.tan, sp.asin, sp.atan):
        traits.append("с тригонометрическими функциями")
    if e.has(sp.exp, sp.log):
        traits.append("с показательной или логарифмической функцией")
    t = (", " + ", ".join(traits)) if traits else ""
    if form == "c/0":
        f = "при подстановке получается c/0: это не неопределённость, предел бесконечный, нужно определить знак"
    else:
        f = f"неопределённость вида {form}" if form else "неопределённости при подстановке нет"
    return f"Предел при {where}: {f}{t}."


def _preference(e, p, d, form):
    """Порядок способов так, как выбрал бы преподаватель."""
    rational = e.is_rational_function(x)
    sqrt = _has_sqrt(e)
    small = _has_trig_exp(e)
    algebraic = not _has_trig_exp(e)
    if form == "c/0":
        base = ["sign"]
    elif form is None:
        base = ["direct", "leading"] if algebraic else ["direct"]
    elif form == "0/0":
        if rational:
            base = ["factor", "lhopital", "principal"]
        elif sqrt and not e.has(sp.sin, sp.cos, sp.tan, sp.exp, sp.log):
            base = ["conjugate", "lhopital", "principal"]
        elif small:
            base = ["remarkable", "principal", "lhopital"]
        else:
            base = ["lhopital", "principal", "conjugate"]
    elif form == "∞/∞":
        base = ["leading", "lhopital"] if algebraic else ["lhopital"]
    elif form == "∞−∞":
        base = ["conjugate", "common_den"] if sqrt else ["common_den", "conjugate"]
    elif form == "0·∞":
        base = ["zero_inf"]
    else:
        base = ["exp_log"]
    rest = [m for m in CANON if m not in base and not (m == "leading" and not algebraic)]
    return base + rest


def _caution(method, e, p, d):
    """Предупреждение, когда формально применимый способ нежелателен."""
    if method == "lhopital":
        try:
            num, den = sp.fraction(e)
            if _match_small(num, p, d) or _match_small(den, p, d):
                return ("Осторожно: для пределов вида sin u / u правило Лопиталя формально даст верный ответ, "
                        "но это круговое рассуждение: сам предел sin x / x используется при выводе (sin x)′ = cos x. "
                        "В учебных работах здесь требуют замечательный предел.")
        except Exception:
            pass
        if e.is_rational_function(x):
            return "Работает, но для рациональных дробей сокращение или деление на старшую степень обычно короче."
    return None


def limit_methods(expr, p, d="+"):
    """Возвращает все применимые способы решения предела, рекомендуемый первым.

    {"kind": ..., "methods": [{"id","name","why","caution","steps","value"}...], "value": ответ}
    """
    value = _lim(expr, p, d)
    form = None
    try:
        form = _form_name(expr, p, d)
    except Exception:
        pass
    methods = []
    seen_steps = set()
    for mid in _preference(expr, p, d, form):
        steps = []
        try:
            val = _solve(expr, p, d, steps, 0, only=CANON[mid])
        except Exception:
            val = None
        if val is None or not steps or not _same(val, value):
            continue
        if not steps[0][0].startswith("Подставляем") and mid != "direct":
            steps.insert(0, _intro_step(expr, p, d))
        sig = tuple(t for t, _ in steps)
        if sig in seen_steps:
            continue
        seen_steps.add(sig)
        name, why = METHOD_NAMES[mid], METHOD_WHY[mid]
        if mid == "exp_log" and form == "1^∞":
            name = "Второй замечательный предел (1^∞)"
            why = ("Неопределённость 1^∞ — случай второго замечательного предела: (1 + u)^{1/u} → e при u → 0. "
                   "Общий приём: u^v = e^{v·ln u}, а при u → 1 имеем ln u ∼ u − 1, поэтому достаточно найти предел v·(u − 1).")
        methods.append({
            "id": mid, "name": name, "why": why,
            "caution": _caution(mid, expr, p, d), "steps": steps, "value": val,
        })
    return {"kind": _describe(expr, p, d, form), "form": form, "methods": methods, "value": value}
