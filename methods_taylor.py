# -*- coding: utf-8 -*-
"""Способы разложения в ряд Тейлора: стандартные ряды и формула через производные."""
import sympy as sp

from engine import tex, x

t = sp.Symbol("t", real=True)


class Unsupported(Exception):
    pass


def _trunc(p, n):
    p = sp.expand(p)
    return sum(p.coeff(t, k) * t ** k for k in range(n + 1))


def _odd(sign_alt, fact):
    def coef(j):
        if j % 2 == 0:
            return sp.Integer(0)
        k = (j - 1) // 2
        return (sp.Integer(-1) ** k if sign_alt else 1) / (sp.factorial(j) if fact else j)
    return coef


STD = {
    sp.exp: (r"e^{u}=1+u+\frac{u^{2}}{2!}+\frac{u^{3}}{3!}+\dots", lambda j: 1 / sp.factorial(j)),
    sp.sin: (r"\sin u=u-\frac{u^{3}}{3!}+\frac{u^{5}}{5!}-\dots", _odd(True, True)),
    sp.cos: (r"\cos u=1-\frac{u^{2}}{2!}+\frac{u^{4}}{4!}-\dots",
             lambda j: sp.Integer(0) if j % 2 else sp.Integer(-1) ** (j // 2) / sp.factorial(j)),
    sp.sinh: (r"\operatorname{sh}u=u+\frac{u^{3}}{3!}+\frac{u^{5}}{5!}+\dots", _odd(False, True)),
    sp.cosh: (r"\operatorname{ch}u=1+\frac{u^{2}}{2!}+\frac{u^{4}}{4!}+\dots",
              lambda j: sp.Integer(0) if j % 2 else 1 / sp.factorial(j)),
    sp.atan: (r"\operatorname{arctg}u=u-\frac{u^{3}}{3}+\frac{u^{5}}{5}-\dots", _odd(True, False)),
}
LOG_TEX = r"\ln(1+u)=u-\frac{u^{2}}{2}+\frac{u^{3}}{3}-\dots"
BINOM_TEX = r"(1+u)^{\alpha}=1+\alpha u+\frac{\alpha(\alpha-1)}{2!}u^{2}+\dots"


def _standard(expr_t, n):
    """Возвращает (многочлен по t, список использованных стандартных рядов)."""
    notes = []

    def compose(coef, g, start=0):
        total = sum(coef(j) * g ** j for j in range(start, n + 1))
        return _trunc(total, n)

    def ser(e):
        e = sp.sympify(e)
        if not e.has(t):
            return e
        if e == t:
            return t
        if e.is_Add:
            return sum(ser(a) for a in e.args)
        if e.is_Mul:
            res = sp.Integer(1)
            for f in e.args:
                res = _trunc(res * ser(f), n)
            return res
        if e.is_Pow:
            b, p = e.args
            if p.is_Integer and p >= 0:
                return _trunc(ser(b) ** p, n)
            if p.has(t):
                raise Unsupported
            s = ser(b)
            c0 = s.subs(t, 0)
            if c0 == 0:
                raise Unsupported
            h = sp.expand(s / c0 - 1)
            res = _trunc(c0 ** p * sum(sp.binomial(p, j) * h ** j for j in range(n + 1)), n)
            notes.append({"kind": "binom", "u": h, "alpha": p, "c": c0, "series": res, "of": e})
            return res
        if e.func in STD and len(e.args) == 1:
            s = ser(e.args[0])
            c0 = s.subs(t, 0)
            tex_f, coef = STD[e.func]
            if e.func == sp.exp and c0 != 0:
                h = sp.expand(s - c0)
                res = _trunc(sp.exp(c0) * compose(STD[sp.exp][1], h), n)
                notes.append({"kind": e.func, "u": h, "series": res, "of": e, "c": sp.exp(c0)})
                return res
            if c0 != 0:
                raise Unsupported
            res = compose(coef, sp.expand(s))
            notes.append({"kind": e.func, "u": sp.expand(s), "series": res, "of": e})
            return res
        if e.func == sp.log and len(e.args) == 1:
            s = ser(e.args[0])
            c0 = s.subs(t, 0)
            if not (c0.is_number and c0.is_positive):
                raise Unsupported
            h = sp.expand(s / c0 - 1)
            res = _trunc(sp.log(c0) + sum((-1) ** (j + 1) * h ** j / j for j in range(1, n + 1)), n)
            notes.append({"kind": sp.log, "u": h, "series": res, "of": e, "c": c0})
            return res
        raise Unsupported

    return _trunc(ser(expr_t), n), notes


def _definition(expr, a, n):
    lines, cur = [], expr
    for k in range(n + 1):
        val = sp.simplify(cur.subs(x, a))
        if not (val.is_number and val.is_finite is True and not val.has(sp.nan, sp.zoo)):
            return None
        lines.append(rf"f^{{({k})}}(a)={tex(val)},\quad c_{{{k}}}=\frac{{f^{{({k})}}(a)}}{{{k}!}}={tex(sp.simplify(val / sp.factorial(k)))}")
        cur = sp.diff(cur, x)
    return lines


def taylor_methods(expr, a, n):
    n = int(n)
    a = sp.sympify(a)
    series_poly = sp.series(expr, x, a, n + 1).removeO()
    methods = []
    kind = (f"Разложение в точке a = {sp.sstr(a)} до порядка {n}" + (" (ряд Маклорена)." if a == 0 else "."))

    # --- стандартные ряды
    expr_t = expr.subs(x, a + t)
    removable = None
    try:
        num_, den_ = sp.fraction(sp.together(expr_t))
        k_ = None
        if den_ == t:
            k_ = 1
        elif den_.is_Pow and den_.base == t and den_.exp.is_Integer and den_.exp > 0:
            k_ = int(den_.exp)
        if k_ and num_.has(t):
            raw_poly, notes = _standard(num_, n + k_)
            if any(raw_poly.coeff(t, j) != 0 for j in range(k_)):
                raise Unsupported
            poly_t = _trunc(sp.expand(raw_poly / t ** k_), n)
            removable = (num_, k_)
        else:
            poly_t, notes = _standard(expr_t, n)
        poly_x = poly_t.subs(t, x - a)
        if sp.expand(poly_x - series_poly) == 0:
            disp = (lambda e: e) if a != 0 else (lambda e: e.subs(t, x))
            poly_show = disp(poly_t)
            lines = []
            if removable is not None:
                lines.append(rf"f=\frac{{{tex(disp(removable[0]))}}}{{{tex(disp(t ** removable[1]))}}}")
            if a != 0:
                lines.append(rf"t=x-{tex(a)},\qquad f={tex(sp.simplify(expr_t))}")
            seen = set()
            for note in notes:
                kind_ = note["kind"]
                key = (str(kind_), str(note["u"]))
                if key in seen:
                    continue
                seen.add(key)
                if kind_ == "binom":
                    lines += [BINOM_TEX, rf"\alpha={tex(note['alpha'])},\quad u={tex(disp(note['u']))}"]
                elif kind_ == sp.log:
                    lines += [LOG_TEX, rf"u={tex(disp(note['u']))}"]
                else:
                    lines += [STD[kind_][0], rf"u={tex(disp(note['u']))}"]
                lines.append(rf"{tex(disp(note['of']))}\approx {tex(disp(note['series']))}")
            if removable is not None:
                lines.append(r"\text{Делим весь ряд числителя на }" + rf"{tex(disp(t ** removable[1]))}" + r"\text{ (младшие слагаемые сокращаются).}")
            steps = [
                ("Узнаём стандартные ряды в выражении", ["T:Берём известные разложения функций и подставляем вместо u выражение из задачи. Производные считать не нужно."] + lines),
                ("Перемножаем и приводим подобные", [rf"f\approx {tex(poly_show)}", rf"\text{{(оставляем слагаемые до }}t^{{{n}}}\text{{ включительно)}}" if a != 0 else rf"\text{{(оставляем слагаемые до }}x^{{{n}}}\text{{ включительно)}}"]),
                ("Возвращаемся к x", [rf"P_{{{n}}}(x)={tex(sp.expand(poly_x))}"]) if a != 0 else
                ("Ответ", [rf"P_{{{n}}}(x)={tex(sp.expand(poly_x))}"]),
            ]
            methods.append({"id": "standard", "name": "Стандартные разложения (подстановка в известные ряды)",
                            "why": "Функция составлена из элементарных функций, ряды которых известны (eᵘ, sin u, cos u, ln(1+u), (1+u)ᵅ, arctg u). Подставив вместо u выражение из задачи и перемножив, получаем ответ без вычисления производных, это намного быстрее.",
                            "caution": ("В точке a функция не определена, но предел существует (устранимый разрыв): значение f(a) доопределяют по непрерывности."
                                        if removable is not None else None),
                            "steps": steps, "value": poly_x})
    except Unsupported:
        pass
    except Exception:
        pass

    # --- по определению
    lines = _definition(expr, a, n)
    if lines is not None:
        methods.append({"id": "definition", "name": "По определению (формула Тейлора через производные)",
                        "why": "Универсальный способ: находим производные f′, f″, … до порядка n, вычисляем их значения в точке a и подставляем в формулу. Работает для любой достаточно гладкой функции, но с ростом n быстро становится громоздким.",
                        "caution": None if n <= 4 else "При большом n считать производные вручную долго: ищите стандартный ряд.",
                        "steps": [
                            ("Записываем формулу Тейлора", [r"f(x)=\sum_{k=0}^{n}\frac{f^{(k)}(a)}{k!}(x-a)^{k}+o\left((x-a)^{n}\right)"]),
                            ("Находим производные и их значения в точке a", [r"\begin{aligned}" + r"\\".join(lines) + r"\end{aligned}"]),
                            ("Подставляем коэффициенты", [rf"P_{{{n}}}(x)={tex(series_poly)}"]),
                        ], "value": series_poly})
    return {"kind": kind, "methods": methods, "value": series_poly}
