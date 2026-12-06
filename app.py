# -*- coding: utf-8 -*-
"""Math Solver 5.0 — математический помощник с обучающим тренажёром."""
import re
import warnings
import random
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import streamlit as st
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr as sympy_parse,
    standard_transformations,
)

st.set_page_config(page_title="Math Solver 5.3", page_icon="📘", layout="wide",
                   initial_sidebar_state="collapsed")

import engine
from checks import SAMPLES
from engine import ComputationTimeout, heavy, tex, x, y

# ------------------------------------------------------------
# Безопасный разбор ввода
# ------------------------------------------------------------
FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot,
    "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "acot": sp.acot,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "coth": sp.coth,
    "sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "lg": lambda u: sp.log(u, 10), "abs": sp.Abs, "sign": sp.sign,
    # русские и альтернативные обозначения
    "tg": sp.tan, "ctg": sp.cot, "arcsin": sp.asin, "arccos": sp.acos,
    "arctan": sp.atan, "arctg": sp.atan, "arcctg": sp.acot,
    "sh": sp.sinh, "ch": sp.cosh, "th": sp.tanh, "cth": sp.coth,
}
LOCALS = {**FUNCTIONS, "x": x, "pi": sp.pi, "e": sp.E}
SAFE_GLOBALS = {
    "__builtins__": {}, "Integer": sp.Integer, "Float": sp.Float,
    "Rational": sp.Rational, "Symbol": sp.Symbol, "Function": sp.Function,
    "factorial": sp.factorial,
}
TRANSFORMS = standard_transformations + (convert_xor, implicit_multiplication_application)
ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9_+\-*/^().,\s!]*$")
POS_INF = {"oo", "+oo", "inf", "+inf", "infinity", "+infinity", "бесконечность", "+бесконечность"}
NEG_INF = {"-oo", "-inf", "-infinity", "-бесконечность"}
EXAMPLE_HINT = "Примеры: x**2/(x**2-4), 2x+1, sin(x)/x, sqrt(x+1), exp(-x^2), tg(x), ln(x)."


def normalize(raw):
    s = (raw or "").strip()
    for old, new in {
        "−": "-", "–": "-", "—": "-", "×": "*", "·": "*", "÷": "/",
        "х": "x", "Х": "x", "X": "x", "е": "e", "π": "pi", "∞": "oo",
        "²": "**2", "³": "**3",
    }.items():
        s = s.replace(old, new)
    s = re.sub(r"^\s*(f\s*\(\s*x\s*\)|y)\s*=\s*", "", s)
    return s.strip()


def fix_symbols(expr):
    """Символы, созданные разбором (x, e, pi), приводим к настоящим объектам."""
    rep = {}
    for sym in expr.free_symbols:
        if sym.name == "x":
            rep[sym] = x
        elif sym.name == "e":
            rep[sym] = sp.E
        elif sym.name == "pi":
            rep[sym] = sp.pi
    return expr.xreplace(rep) if rep else expr


def parse_expr(raw, allow_x=True):
    s = normalize(raw)
    if not s:
        raise ValueError("Введите выражение.")
    if (not ALLOWED_CHARS.match(s)) or "__" in s or re.search(r"[A-Za-z_)]\s*\.", s):
        raise ValueError("В записи есть недопустимые символы. " + EXAMPLE_HINT)
    try:
        expr = sympy_parse(
            s, local_dict=dict(LOCALS), global_dict=dict(SAFE_GLOBALS),
            transformations=TRANSFORMS, evaluate=True,
        )
    except Exception as exc:
        raise ValueError("Не удалось распознать выражение. Проверьте скобки и знаки. " + EXAMPLE_HINT) from exc
    if not isinstance(expr, sp.Expr):
        raise ValueError("Ожидается математическое выражение, а не уравнение или условие.")
    expr = fix_symbols(expr)
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise ValueError("Выражение содержит деление на ноль или бесконечность.")
    names = {sym.name for sym in expr.free_symbols} - {"x"}
    if names:
        raise ValueError(
            "Неизвестные обозначения: " + ", ".join(sorted(names))
            + ". Допустима только переменная x; функции пишите со скобками: sin(x), а не sinx."
        )
    if not allow_x and expr.has(x):
        raise ValueError("Здесь нужно число (можно с pi, sqrt(2) и т. п.), без переменной x.")
    return expr


def parse_point(raw):
    s = normalize(raw).lower().replace(" ", "")
    if s in POS_INF:
        return sp.oo
    if s in NEG_INF:
        return -sp.oo
    value = parse_expr(raw, allow_x=False)
    if value.is_real is False:
        raise ValueError("Точка должна быть действительным числом.")
    return value


# ------------------------------------------------------------
# Вспомогательные математические функции
# ------------------------------------------------------------
def safe_simplify(e):
    if getattr(e, "is_Atom", False):
        return e
    try:
        return heavy("simplify", e, timeout=8)
    except ComputationTimeout:
        return e
    except Exception:
        return e


def fl(v):
    """Число -> float, либо None, если число не действительное."""
    try:
        c = complex(sp.N(v))
    except Exception:
        return None
    return c.real if abs(c.imag) < 1e-9 else None


def is_finite_number(v):
    return v is not None and v.is_number and v.is_finite is True and not v.has(sp.nan, sp.zoo)


def finite_points(s):
    """Конечное множество действительных точек -> отсортированный список, иначе None."""
    if s is sp.S.EmptySet:
        return []
    if isinstance(s, sp.FiniteSet):
        pts = [p for p in s if fl(p) is not None]
        return sorted(pts, key=fl)
    return None


def unique_points(points):
    out = []
    for p in points:
        fp = fl(p)
        if fp is not None and not any(abs(fp - fl(q)) < 1e-10 for q in out):
            out.append(p)
    return sorted(out, key=fl)


def in_set(S, value):
    try:
        if isinstance(value, float):
            value = sp.Rational(value).limit_denominator(10 ** 6)
        return bool(S.contains(value))
    except Exception:
        return True


def real_at(expr, value):
    """True, если выражение принимает действительное значение при x = value."""
    try:
        v = expr.subs(x, sp.Rational(value).limit_denominator(10 ** 6))
        return fl(sp.N(v)) is not None
    except Exception:
        return True


def get_domain(expr):
    """Область определения (множество действительных x)."""
    try:
        D = heavy("continuous_domain", expr, x, sp.S.Reals)
        if isinstance(D, sp.Set):
            return D
    except Exception:
        pass
    try:
        den = sp.fraction(sp.together(expr))[1]
        pts = finite_points(heavy("solveset", den, x, sp.S.Reals)) or []
    except Exception:
        pts = []
    return sp.S.Reals - sp.FiniteSet(*pts)


def has_finite_boundary(D):
    try:
        b = D.boundary
        return b is sp.S.EmptySet or isinstance(b, sp.FiniteSet)
    except Exception:
        return False


def roots_finite(e, D):
    if e == 0:
        return True
    try:
        return finite_points(heavy("solveset", e, x, D)) is not None
    except Exception:
        return False


def study_domain(expr, xmin, xmax):
    """Возвращает (D, D_полная, окно_ли). Если особенностей или критических точек
    бесконечно много (tg x, sin x и т. п.), исследование ведётся на отрезке графика."""
    D_full = get_domain(expr)
    W = sp.Interval(xmin, xmax)
    if has_finite_boundary(D_full):
        d1 = sp.diff(expr, x)
        if roots_finite(d1, D_full) and roots_finite(sp.diff(d1, x), D_full):
            return D_full, D_full, False
        try:
            return sp.Intersection(D_full, W), D_full, True
        except Exception:
            return W, D_full, True
    try:
        if isinstance(D_full, sp.Complement) and D_full.args[0] == sp.S.Reals:
            pts = finite_points(sp.Intersection(D_full.args[1], W))
            if pts is not None:
                return W - sp.FiniteSet(*pts), D_full, True
        Dw = sp.Intersection(D_full, W)
        if has_finite_boundary(Dw):
            return Dw, D_full, True
    except Exception:
        pass
    return W, D_full, True


def numeric_roots(expr, lo, hi, n=4001):
    try:
        f = sp.lambdify(x, expr, "numpy")
        xs = np.linspace(lo, hi, n)
        ys = to_array(f, xs)
    except Exception:
        return []
    roots = []
    for i in range(n - 1):
        a, b, fa, fb = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if np.isnan(fa) or np.isnan(fb):
            continue
        if fa == 0:
            roots.append(a)
        elif fa * fb < 0 and abs(fa) < 1e3 and abs(fb) < 1e3:
            for _ in range(60):
                m = (a + b) / 2
                fm = to_array(f, np.array([m]))[0]
                if np.isnan(fm):
                    break
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            else:
                roots.append((a + b) / 2)
    return [sp.Float(r, 8) for r in roots[:60]]


def solve_roots(expr, D, W, window):
    """Корни expr = 0 в области D. Возвращает (список, примечание)."""
    if expr == 0:
        return [], ""
    attempts = [(D, "")]
    if not window:
        attempts.append((sp.Intersection(D, W), "найдены только на отрезке графика"))
    for dom, note in attempts:
        try:
            pts = finite_points(heavy("solveset", expr, x, dom))
        except Exception:
            pts = None
        if pts is not None:
            return pts, note
    lo, hi = float(W.start), float(W.end)
    pts = [p for p in numeric_roots(expr, lo, hi) if in_set(D, float(p))]
    return pts, "найдены численно на отрезке графика (приближённо)"


def nondifferentiable_points(d, D, base):
    """Точки из D, где производная d не определена."""
    try:
        Dd = heavy("continuous_domain", d, x, sp.S.Reals)
        bad = sp.Intersection(D, sp.Complement(base, Dd))
        return finite_points(bad) or []
    except Exception:
        return []


def sign_of(expr, sample):
    try:
        val = expr.subs(x, sp.Rational(sample).limit_denominator(10 ** 6))
        num = complex(sp.N(val, 30))
        if abs(num.imag) > 1e-12:
            return "—"
        if num.real > 1e-12:
            return "+"
        if num.real < -1e-12:
            return "−"
        return "0"
    except Exception:
        return "?"


def label_point(p):
    return "−∞" if p is None else sp.sstr(p)


def sign_table(expr, points, D, lo=None, hi=None):
    """Таблица знаков expr между точками. lo/hi — границы окна (None = ±∞)."""
    pts = unique_points(points)
    bounds = [lo] + pts + [hi]
    rows = []
    for i, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
        fl_left = None if left is None else fl(left)
        fl_right = None if right is None else fl(right)
        if left is None and right is None:
            sample = 0.0
        elif left is None:
            sample = fl_right - 1
        elif right is None:
            sample = fl_left + 1
        else:
            sample = (fl_left + fl_right) / 2
        left_label = "−∞" if left is None else sp.sstr(left)
        right_label = "+∞" if right is None else sp.sstr(right)
        sign = sign_of(expr, sample) if in_set(D, float(sample)) else "—"
        rows.append({"Промежуток": f"({left_label}; {right_label})", "Знак": sign})
    return rows, pts


def join_intervals(rows, sign):
    items = [r["Промежуток"] for r in rows if r["Знак"] == sign]
    return "; ".join(items) if items else "не обнаружено"


def to_array(f, xs):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ys = np.asarray(f(xs))
    ys = np.array(np.broadcast_to(ys, xs.shape))
    if np.iscomplexobj(ys):
        ys = np.where(np.abs(ys.imag) < 1e-9, ys.real, np.nan)
    ys = ys.astype(float)
    ys[~np.isfinite(ys)] = np.nan
    return ys


# ------------------------------------------------------------
# Вывод и графики
# ------------------------------------------------------------
def L(e):
    return tex(e)


def Ls(e):
    return tex(safe_simplify(e))


def show_math(label, expr, simplify=True):
    st.markdown(f"**{label}**")
    st.latex(tex(safe_simplify(expr) if simplify else expr))


def show_eq(label, lhs, rhs):
    st.markdown(f"**{label}**")
    st.latex(f"{tex(lhs)} = {tex(safe_simplify(rhs))}")


def show_points(label, points, var="x"):
    if not points:
        st.write(f"**{label}** не обнаружены.")
        return
    st.markdown(f"**{label}**")
    st.latex(r",\ \ ".join(f"{var}_{{{i}}}={L(p)}" for i, p in enumerate(points, 1)))


@contextmanager
def section(title):
    # В полном исследовании подробные разделы не перегружают страницу.
    # График оставляем открытым, остальные блоки пользователь раскрывает по необходимости.
    with st.expander(title, expanded=(title == "8. График")):
        engine.start_budget(engine.current_limit())
        try:
            yield
        except ComputationTimeout:
            st.warning("Этот пункт не уложился в лимит времени и был пропущен.")
        except Exception as exc:
            st.warning(f"Этот пункт не удалось выполнить автоматически ({type(exc).__name__}). Проверьте его вручную.")


def numeric_plot(expr, x_min, x_max, extra=None, breaks=None, vlines=None,
                 guides=None, marks=None):
    """Интерактивный график: extra — дополнительные функции, guides — асимптоты."""
    x_min, x_max = float(x_min), float(x_max)
    if not np.isfinite([x_min, x_max]).all() or x_min >= x_max:
        st.warning("Для графика нужны конечные границы, причём правая должна быть больше левой.")
        return
    span = max(x_max - x_min, 1.0)
    eps = span * 1e-5
    brs = sorted({float(b) for b in (breaks or []) if x_min < float(b) < x_max})
    edges = [x_min] + brs + [x_max]
    fig = go.Figure()
    all_y = []
    f = sp.lambdify(x, expr, modules=["numpy"])
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        a = left + (eps if i > 0 else 0)
        b = right - (eps if i < len(edges) - 2 else 0)
        if a >= b:
            continue
        xs = np.linspace(a, b, max(500, int(2400 * (b - a) / span)))
        ys = to_array(f, xs)
        ys[np.abs(ys) > 1e6] = np.nan
        finite = ys[np.isfinite(ys)]
        if finite.size:
            all_y.append(finite)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="f(x)" if i == 0 else None,
                                 showlegend=(i == 0), line={"width": 2.6},
                                 hovertemplate="x = %{x:.5g}<br>y = %{y:.5g}<extra>f(x)</extra>"))
    xs = np.linspace(x_min, x_max, 1800)
    for ex_expr, label in (extra or []):
        ey = to_array(sp.lambdify(x, ex_expr, modules=["numpy"]), xs)
        ey[np.abs(ey) > 1e6] = np.nan
        fig.add_trace(go.Scatter(x=xs, y=ey, mode="lines", name=label,
                                 line={"width": 2, "dash": "solid"}))
    seen = set()
    for g_expr, label in (guides or []):
        if label in seen:
            continue
        seen.add(label)
        gy = to_array(sp.lambdify(x, g_expr, modules=["numpy"]), xs)
        gy[np.abs(gy) > 1e6] = np.nan
        fig.add_trace(go.Scatter(x=xs, y=gy, mode="lines", name=label,
                                 line={"width": 1.5, "dash": "dash"}))
    for v in (vlines or []):
        v = float(v)
        if x_min < v < x_max:
            fig.add_vline(x=v, line_dash="dash", line_width=1, opacity=0.65,
                          annotation_text=f"x = {v:g}", annotation_position="top")
    marker_symbols = ["circle", "square", "diamond", "triangle-up"]
    for idx, (name, pts) in enumerate((marks or {}).items()):
        pts = [(a, b) for a, b in pts if a is not None and b is not None and x_min <= a <= x_max]
        if pts:
            fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts],
                                     mode="markers", name=name,
                                     marker={"size": 10, "symbol": marker_symbols[idx % len(marker_symbols)]},
                                     hovertemplate="x = %{x:.5g}<br>y = %{y:.5g}<extra>" + name + "</extra>"))
    yrange = None
    if all_y:
        data = np.concatenate(all_y)
        if data.size > 10:
            lo, hi = np.percentile(data, [2, 98])
            pad = (hi - lo) * 0.3 or 1.0
            yrange = [float(lo - pad), float(hi + pad)]
    fig.add_hline(y=0, line_width=1, line_color="gray", opacity=0.7)
    fig.add_vline(x=0, line_width=1, line_color="gray", opacity=0.7)
    fig.update_layout(height=520, margin={"l": 20, "r": 20, "t": 35, "b": 20},
                      hovermode="x unified", legend={"orientation": "h", "y": 1.08},
                      xaxis_title="x", yaxis_title="y", template="plotly_white",
                      uirevision="math-solver-graph")
    fig.update_xaxes(showgrid=True, zeroline=False, range=[x_min, x_max])
    fig.update_yaxes(showgrid=True, zeroline=False, range=yrange)
    style_figure(fig)
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})


def taylor_comparison_plot(expr, poly, point, degree):
    """Сравнение функции и многочлена Тейлора с отдельной шкалой ошибки."""
    center = float(point)
    xs = np.linspace(center - 3, center + 3, 1200)
    f_values = to_array(sp.lambdify(x, expr, modules=["numpy"]), xs)
    p_values = to_array(sp.lambdify(x, poly, modules=["numpy"]), xs)
    error = np.abs(f_values - p_values)
    error[~np.isfinite(error)] = np.nan
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=xs, y=f_values, mode="lines", name="Исходная функция"), secondary_y=False)
    fig.add_trace(go.Scatter(x=xs, y=p_values, mode="lines", name=f"Многочлен Тейлора, n={degree}",
                             line={"dash": "dash"}), secondary_y=False)
    fig.add_trace(go.Scatter(x=xs, y=error, mode="lines", name="Абсолютная ошибка",
                             line={"dash": "dot"}), secondary_y=True)
    fig.add_vline(x=center, line_dash="dash", line_color="gray",
                  annotation_text=f"a = {center:g}", annotation_position="top")
    fig.update_layout(title="Насколько многочлен Тейлора приближает функцию",
                      height=460, template="plotly_white", hovermode="x unified",
                      margin={"l": 20, "r": 20, "t": 55, "b": 20},
                      legend={"orientation": "h", "y": 1.12}, uirevision="taylor-comparison")
    fig.update_xaxes(title_text="x", showgrid=True)
    fig.update_yaxes(title_text="Значение функции", secondary_y=False, showgrid=True)
    fig.update_yaxes(title_text="Абсолютная ошибка", secondary_y=True, showgrid=False)
    style_figure(fig)
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
    st.caption("Приближай график к точке a: колёсико мыши — масштаб, перетаскивание — перемещение. Ошибка показана по правой оси.")


# ------------------------------------------------------------
# Объяснения: производные
# ------------------------------------------------------------
T = sp.Symbol("t", real=True)
U = sp.Symbol("u", real=True)
ELEM = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc, sp.asin, sp.acos, sp.atan,
        sp.acot, sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.exp, sp.log, sp.Abs)


def dx(e):
    return sp.diff(e, x)


def is_table(e):
    if not e.has(x) or e == x:
        return True
    if e.is_Pow and e.base == x and not e.exp.has(x):
        return True
    if e.is_Pow and not e.base.has(x) and e.exp == x:
        return True
    return e.func in ELEM and e.args[0] == x


def deriv_steps(e, steps, depth=0):
    """Добавляет в steps пары (заголовок, [latex-строки]) для производной e."""
    if is_table(e) or depth > 3:
        return
    if e.is_Add:
        terms = list(e.as_ordered_terms())
        lines = [r"(u_1+u_2+\dots)'=u_1'+u_2'+\dots"]
        lines += [rf"u_{{{i}}}={L(t)},\quad u_{{{i}}}'={Ls(dx(t))}" for i, t in enumerate(terms, 1)]
        steps.append(("Правило суммы", lines))
        for t in terms:
            deriv_steps(t, steps, depth + 1)
    elif e.is_Mul:
        c, rest = e.as_independent(x)
        if c != 1:
            steps.append(("Вынос постоянного множителя",
                          [r"(c\,u)'=c\,u'", rf"c={L(c)},\quad u={L(rest)},\quad u'={Ls(dx(rest))}"]))
            deriv_steps(rest, steps, depth + 1)
        else:
            num, den = sp.fraction(e)
            if den != 1 and den.has(x):
                steps.append(("Правило частного", [
                    r"\left(\frac{u}{v}\right)'=\frac{u'v-uv'}{v^2}",
                    rf"u={L(num)},\quad u'={Ls(dx(num))}",
                    rf"v={L(den)},\quad v'={Ls(dx(den))}",
                ]))
                deriv_steps(num, steps, depth + 1)
                deriv_steps(den, steps, depth + 1)
            else:
                factors = list(e.as_ordered_factors())
                lines = [r"(u_1u_2\cdots u_n)'=\sum_i u_i'\prod_{j\ne i}u_j"]
                lines += [rf"u_{{{i}}}={L(f)},\quad u_{{{i}}}'={Ls(dx(f))}" for i, f in enumerate(factors, 1)]
                steps.append(("Правило произведения", lines))
                for f in factors:
                    deriv_steps(f, steps, depth + 1)
    elif e.is_Pow:
        base, p = e.base, e.exp
        if not p.has(x):
            steps.append(("Степень сложной функции", [
                r"(u^n)'=n\,u^{n-1}\cdot u'",
                rf"u={L(base)},\quad n={L(p)},\quad u'={Ls(dx(base))}",
            ]))
            deriv_steps(base, steps, depth + 1)
        elif not base.has(x):
            steps.append(("Показательная функция", [
                r"(a^u)'=a^u\ln a\cdot u'",
                rf"a={L(base)},\quad u={L(p)},\quad u'={Ls(dx(p))}",
            ]))
            deriv_steps(p, steps, depth + 1)
        else:
            steps.append(("Логарифмическое дифференцирование", [
                r"(u^v)'=u^v\left(v'\ln u+\frac{v\,u'}{u}\right)",
                rf"u={L(base)},\quad v={L(p)}",
            ]))
            deriv_steps(base, steps, depth + 1)
            deriv_steps(p, steps, depth + 1)
    elif e.func in ELEM and len(e.args) == 1:
        inner = e.args[0]
        outer = sp.diff(e.func(T), T).subs(T, U)
        steps.append(("Правило сложной функции", [
            r"(f(u))'=f'(u)\cdot u'",
            rf"f(u)={L(e.func(U))},\quad u={L(inner)}",
            rf"f'(u)={L(outer)},\quad u'={Ls(dx(inner))}",
        ]))
        deriv_steps(inner, steps, depth + 1)
    else:
        steps.append(("Общий случай", [rf"\left({L(e)}\right)'={Ls(dx(e))}"]))
    if depth > 0:
        steps.append(("Результат для части выражения", [rf"\left({L(e)}\right)'={Ls(dx(e))}"]))


def explain_derivative(expr):
    steps = []
    deriv_steps(expr, steps)
    st.subheader("Пошаговое решение")
    learning_note("производная", "Производная показывает мгновенную скорость изменения функции; геометрически это наклон касательной к графику.", r"f'(x)=\lim_{h\to 0}\frac{f(x+h)-f(x)}{h}", "правило выбирают по строению выражения: сумма, произведение, частное или сложная функция.")
    if not steps:
        st.write("Это табличная производная.")
        st.latex(rf"\left({L(expr)}\right)'={Ls(dx(expr))}")
        return
    for n, (title, lines) in enumerate(steps, 1):
        st.markdown(f"**Шаг {n}. {title}**")
        notes = {
            "Правило суммы": "Производная суммы равна сумме производных. Правило применимо к дифференцируемым слагаемым.",
            "Вынос постоянного множителя": "Постоянный множитель не зависит от x, поэтому остаётся перед производной.",
            "Правило произведения": "Если оба множителя дифференцируемы, используем (uv)' = u'v + uv'. Нельзя дифференцировать оба множителя одновременно и просто перемножать производные.",
            "Правило частного": "Для u/v требуется дифференцируемость числителя и знаменателя и v ≠ 0 в рассматриваемой точке/окрестности.",
            "Степень сложной функции": "Используется цепное правило: сначала производная внешней степени, затем умножаем на производную внутренней функции.",
            "Показательная функция": "Для a^u используется формула (a^u)' = a^u·ln(a)·u'; в вещественном случае основание должно быть a > 0.",
            "Логарифмическое дифференцирование": "При переменных основании и показателе логарифмируем выражение; в вещественном выводе учитываем область, где основание положительно.",
            "Правило сложной функции": "Цепное правило применимо, когда внешняя и внутренняя функции дифференцируемы в нужных точках.",
        }
        if title in notes:
            st.caption(notes[title])
        for line in lines:
            st.latex(line)


# ------------------------------------------------------------
# Пределы
# ------------------------------------------------------------
def lim_dir(e, p, d="+"):
    if p.is_infinite:
        return heavy("limit", e, x, p)
    return heavy("limit", e, x, p, dir=d)


def detect_form(expr, p, d):
    """Распознаёт вид неопределённости. Возвращает (название, (числитель, знаменатель) | None)."""
    try:
        num, den = sp.fraction(expr)
        if den != 1 and den.has(x):
            ln, ld = lim_dir(num, p, d), lim_dir(den, p, d)
            if ln == 0 and ld == 0:
                return "0/0", (num, den)
            if ln.is_infinite and ld.is_infinite:
                return "∞/∞", (num, den)
        if expr.is_Mul:
            lims = [lim_dir(f, p, d) for f in expr.args]
            if any(v == 0 for v in lims) and any(v.is_infinite for v in lims):
                return "0·∞", None
        if expr.is_Add:
            lims = [lim_dir(t, p, d) for t in expr.args]
            if sp.oo in lims and -sp.oo in lims:
                return "∞−∞", None
        if expr.is_Pow:
            lb, le = lim_dir(expr.base, p, d), lim_dir(expr.exp, p, d)
            if lb == 1 and le.is_infinite:
                return "1^∞", None
            if lb == 0 and le == 0:
                return "0^0", None
            if lb.is_infinite and le == 0:
                return "∞^0", None
    except Exception:
        pass
    return None, None


FORM_HINTS = {
    "0·∞": "Запишите произведение как дробь: u·v = u/(1/v), затем примените правило Лопиталя.",
    "∞−∞": "Приведите разность к общему знаменателю или домножьте на сопряжённое выражение.",
    "1^∞": "Используйте второй замечательный предел или формулу u^v = e^{v·ln u}.",
    "0^0": "Перепишите как u^v = e^{v·ln u} и найдите предел показателя v·ln u.",
    "∞^0": "Перепишите как u^v = e^{v·ln u} и найдите предел показателя v·ln u.",
}


def fmt_result(value):
    if isinstance(value, sp.AccumBounds):
        return None
    return value




def learning_note(title, idea, formula=None, why=None):
    """Единый учебный блок: смысл метода, ключевая формула и контрольный вопрос."""
    st.markdown(f"**Идея: {title}**")
    st.write(idea)
    if formula:
        st.latex(formula)
    if why:
        st.caption("Зачем это нужно: " + why)


def fetch_methods(op, *args, timeout=25):
    """Способы решения из рабочего процесса. None — если построить не удалось."""
    try:
        data = heavy(op, *args, timeout=timeout)
    except ComputationTimeout:
        if engine.remaining() <= 0:
            raise
        return None
    except Exception:
        return None
    return data if data and data.get("methods") else None


def render_method_steps(steps):
    for n, (title, lines) in enumerate(steps, 1):
        st.markdown(f"**Шаг {n}. {title}**")
        for line in lines:
            if line.startswith("T:"):
                st.markdown(line[2:])
            else:
                st.latex(line)


def _short(name, limit=30):
    return name if len(name) <= limit else name[: limit - 1].rstrip() + "…"


def render_methods(data):
    """Блок «Как решать вручную»: тип примера, рекомендуемый способ и альтернативы во вкладках."""
    methods = data["methods"][:4]
    best = methods[0]
    with st.container(border=True):
        st.markdown("<div class='ms-eyebrow'>Как решать вручную</div>", unsafe_allow_html=True)
        st.markdown(f"**Что перед нами.** {data['kind']}")
        st.markdown(f"**Рекомендуемый способ:** {best['name']}")
        st.markdown(f"**Почему именно он.** {best['why']}")
        if best.get("caution"):
            st.caption("Важно: " + best["caution"])
        if len(methods) > 1:
            st.caption(f"Способов с тем же ответом: {len(methods)}. Откройте вкладки, чтобы сравнить решения.")
    if len(methods) == 1:
        render_method_steps(best["steps"])
        return
    tabs = st.tabs([f"{i}. {_short(m['name'])}" for i, m in enumerate(methods, 1)])
    for i, (tab, m) in enumerate(zip(tabs, methods)):
        with tab:
            if i > 0:
                st.markdown(f"**Когда подходит.** {m['why']}")
                if m.get("caution"):
                    st.caption("Важно: " + m["caution"])
            else:
                st.caption("Рекомендуемый способ.")
            render_method_steps(m["steps"])


def solve_limit_steps(expr, p, side):
    """Пошаговое решение предела в рабочем процессе. None — если разбор не построен."""
    try:
        sol = heavy("limit_solution", expr, p, side, timeout=15)
    except ComputationTimeout:
        if engine.remaining() <= 0:
            raise
        return None
    except Exception:
        return None
    return sol if sol and sol.get("method") else None


def render_limit_steps(sol):
    for n, (title, lines) in enumerate(sol["steps"], 1):
        st.markdown(f"**Шаг {n}. {title}**")
        for line in lines:
            st.latex(line)


def run_limit(raw, point_raw, direction):
    expr = parse_expr(raw)
    p = parse_point(point_raw)
    d = {"Обычный предел": "+-", "Справа (+)": "+", "Слева (-)": "-"}[direction]
    if p.is_infinite and d != "+-":
        d = "+-"
    # Сначала вычисляем итог и показываем его в верхней карточке.
    if p.is_infinite or d != "+-":
        result = lim_dir(expr, p, d if d != "+-" else "+")
        check = run_check("check_limit", expr, p, "" if p.is_infinite else d, result)
        two_sided = None
    else:
        left, right = lim_dir(expr, p, "-"), lim_dir(expr, p, "+")
        result = left if left == right else None
        check = combine_checks([
            run_check("check_limit", expr, p, "-", left),
            run_check("check_limit", expr, p, "+", right),
        ])
        two_sided = (left, right)

    with st.container(border=True):
        st.markdown("<div class='ms-eyebrow'>Результат</div>", unsafe_allow_html=True)
        st.markdown("**Исходная функция**")
        st.latex(rf"f(x)={L(expr)}")
        if two_sided is None:
            st.markdown("**Значение предела**")
            show_limit_result(result)
        else:
            left, right = two_sided
            st.latex(rf"\lim_{{x\to {L(p)}^-}}f(x)={L(left)},\qquad \lim_{{x\to {L(p)}^+}}f(x)={L(right)}")
            if left == right:
                show_limit_result(left)
            else:
                st.warning("Односторонние пределы различны, поэтому двусторонний предел не существует.")
        show_check(*check)

    with st.expander("Показать пошаговое решение", expanded=False):
        arrow = {"+-": "", "+": "^{+}", "-": "^{-}"}[d]
        learning_note("предел", "Предел описывает, к какому значению стремится f(x), когда x приближается к выбранной точке. Значение функции в самой точке может отличаться от предела или вообще не существовать.", r"\lim_{x\to a}f(x)=A", "сначала проверяем прямую подстановку, а затем выбираем преобразование по виду неопределённости.")
        st.latex(rf"\lim_{{x\to {L(p)}{arrow}}} {L(expr)}")
        if p.is_infinite and direction != "Обычный предел":
            st.caption("Для x → ±∞ направление подхода не используется.")
        d_for_forms = "+" if d == "+-" else d
        if two_sided is not None and two_sided[0] != two_sided[1]:
            sides = [("Слева (x → a⁻)", "-"), ("Справа (x → a⁺)", "+")]
        else:
            sides = [(None, d_for_forms)]
        shown = False
        for side_title, side in sides:
            data = fetch_methods("limit_methods", expr, p, side)
            if data is None:
                continue
            if side_title:
                st.markdown(f"##### {side_title}")
            render_methods(data)
            shown = True
        if not shown:
            st.caption("Для этого предела подробный разбор приёмами не построен, ниже общий порядок действий.")
            st.markdown("**Шаг 1. Пробуем подставить значение**")
            try:
                direct = expr.subs(x, p)
            except Exception:
                direct = sp.nan
            d_for_forms = "+" if d == "+-" else d
            if is_finite_number(direct) and not p.is_infinite:
                st.write("Функция определена в этой точке и непрерывна, поэтому предел равен её значению.")
                st.latex(rf"f({L(p)})={L(safe_simplify(direct))}")
            else:
                st.write("Прямая подстановка не даёт конечного числа:")
                direct_tex = L(direct) if not direct.has(sp.nan) else r"\text{не определено}"
                st.latex(rf"f({L(p)})\to {direct_tex}")
                form, parts = detect_form(expr, p, d_for_forms)
                st.markdown("**Шаг 2. Определяем тип неопределённости**")
                if form:
                    st.write(f"Получили неопределённость вида **{form}**.")
                    if parts:
                        num, den = parts
                        st.write("Применяем правило Лопиталя. Оно подходит для неопределённостей 0/0 или ∞/∞, если числитель и знаменатель дифференцируемы в проколотой окрестности, знаменатель не обращается там в ноль, а предел отношения производных существует (или равен бесконечности).")
                        st.latex(rf"\lim \frac{{{L(num)}}}{{{L(den)}}}=\lim \frac{{{Ls(dx(num))}}}{{{Ls(dx(den))}}}")
                        try:
                            lop = lim_dir(safe_simplify(dx(num) / dx(den)), p, d_for_forms)
                            st.latex(rf"\text{{Предел отношения производных}}={L(lop)}")
                        except Exception:
                            st.caption("Лопиталь с первого раза не дал результата — нужны дополнительные преобразования.")
                    elif form in FORM_HINTS:
                        st.write(FORM_HINTS[form])
                else:
                    st.write("Явной неопределённости не обнаружено — вычисляем предел аналитически.")

        st.caption("Итоговый ответ и численная проверка находятся над этим блоком.")


def parse_sequence_expr(raw):
    """Безопасно разбирает выражение последовательности, где разрешена только n."""
    text = normalize(raw)
    if not text:
        raise ValueError("Введите общий член последовательности.")
    if (not ALLOWED_CHARS.match(text)) or "__" in text or re.search(r"[A-Za-z_)]\s*\.", text):
        raise ValueError("В записи есть недопустимые символы. Используйте n, числа и знакомые функции.")
    n = sp.Symbol("n", integer=True, positive=True)
    local_dict = dict(LOCALS)
    local_dict["n"] = n
    try:
        expr = sympy_parse(text, local_dict=local_dict, global_dict=dict(SAFE_GLOBALS),
                           transformations=TRANSFORMS, evaluate=True)
    except Exception as exc:
        raise ValueError("Не удалось распознать последовательность. Например: (3*n+1)/(n+2).") from exc
    if not isinstance(expr, sp.Expr):
        raise ValueError("Ожидается математическое выражение.")
    expr = fix_symbols(expr)
    unknown = {sym.name for sym in expr.free_symbols} - {"n"}
    if unknown:
        raise ValueError("В последовательности разрешена только переменная n.")
    if expr.has(sp.zoo, sp.nan):
        raise ValueError("Выражение содержит неопределённость или деление на ноль.")
    return expr, n


def run_sequence_limit(raw):
    expr, n = parse_sequence_expr(raw)
    result = heavy("limit", expr, n, sp.oo)
    with st.container(border=True):
        st.markdown("<div class='ms-eyebrow'>Результат</div>", unsafe_allow_html=True)
        st.markdown("**Общий член последовательности**")
        st.latex(rf"a_n={L(expr)}")
        st.markdown("**Предел последовательности**")
        if isinstance(result, sp.AccumBounds) or result is sp.nan:
            st.warning("Последовательность не стремится к одному числу: предел не существует (возможны колебания).")
            if isinstance(result, sp.AccumBounds):
                st.latex(rf"\lim_{{n\to\infty}}a_n\;\text{{: колебание в }}{L(result)}")
        elif result.has(sp.Limit):
            st.warning("Не удалось получить точный предел автоматически. Попробуйте упростить общий член.")
        elif result in (sp.oo, -sp.oo):
            st.success("Последовательность неограниченно возрастает по модулю.")
            st.latex(rf"\lim_{{n\to\infty}}a_n={L(result)}")
        else:
            st.success("Предел последовательности найден.")
            st.latex(rf"\lim_{{n\to\infty}}a_n={Ls(result)}")

    with st.expander("Показать объяснение", expanded=False):
        learning_note("предел последовательности",
                      "Мы изучаем, к какому значению приближается общий член aₙ при неограниченном увеличении номера n.",
                      r"\lim_{n\to\infty}a_n=A",
                      "предел помогает понять поведение последовательности на больших номерах, а не её первые несколько членов.")
        expr_x = expr.subs(n, x)
        seq_data = fetch_methods("limit_methods", expr_x, sp.oo, "+")
        if seq_data is not None:
            st.caption("Для последовательности заменяем n на непрерывную переменную x: предел при n → ∞ равен пределу функции при x → ∞. Дальше работают те же приёмы, что и для функций.")
            render_methods(seq_data)
        else:
            st.markdown("**1. Записываем общий член**")
            st.latex(rf"a_n={L(expr)}")
            st.markdown("**2. Исследуем поведение при n → ∞**")
            try:
                leading = sp.limit(expr, n, sp.oo)
                st.latex(rf"\lim_{{n\to\infty}} {L(expr)}={L(leading)}")
                if expr.is_rational_function(n):
                    num, den = sp.fraction(sp.cancel(expr))
                    st.caption("Для рациональной дроби сравниваем степени числителя и знаменателя и их старшие коэффициенты.")
                    st.latex(rf"a_n=\frac{{{L(num)}}}{{{L(den)}}}")
            except Exception:
                st.write("Для точного результата использовано символьное вычисление предела.")
        st.markdown("**Проверяем первые значения**")
        values = []
        for k in (1, 2, 5, 10, 100):
            try:
                val = sp.N(expr.subs(n, k), 8)
                values.append(f"a_{{{k}}}={sp.sstr(val)}")
            except Exception:
                values.append(f"a_{{{k}}} не определён")
        st.write("; ".join(values))
        st.caption("Численные значения помогают увидеть тенденцию, но сами по себе не доказывают существование предела.")


def show_limit_result(res):
    if isinstance(res, sp.AccumBounds):
        st.warning("Предел не существует: функция колеблется и не приближается к одному значению.")
        st.latex(rf"\text{{значения заполняют}}\ {L(res)}")
    elif res.has(sp.Limit):
        st.warning("SymPy не смог вычислить этот предел. Попробуйте преобразовать выражение вручную.")
    elif res in (sp.oo, -sp.oo):
        st.success("Предел бесконечный.")
        st.latex(rf"\lim = {L(res)}")
    else:
        st.success("Предел существует.")
        st.latex(rf"\lim = {Ls(res)}")


# ------------------------------------------------------------
# Интегралы
# ------------------------------------------------------------
def diverges(v):
    return v is None or v.has(sp.oo, -sp.oo, sp.zoo, sp.nan) or v.has(sp.Integral)


def sample_points(D, need=8):
    return [s for s in SAMPLES if in_set(D, s)][:need]


def run_check(op, *args):
    """Численная проверка в отдельном процессе; всегда возвращает (статус, сообщение)."""
    try:
        return heavy(op, *args, timeout=10, own_budget=True)
    except ComputationTimeout:
        return ("skip", "Численная проверка заняла слишком много времени и была пропущена.")
    except Exception:
        return ("skip", "Численно проверить не удалось.")


def show_check(status, msg):
    if status == "ok":
        st.success("✓ " + msg)
    elif status == "bad":
        st.warning("⚠ " + msg)
    else:
        st.caption("ℹ " + msg)


def verify(op, *args):
    result = run_check(op, *args)
    show_check(*result)
    return result


def combine_checks(results):
    """Объединяет несколько проверок в одну."""
    if any(r[0] == "bad" for r in results):
        return next(r for r in results if r[0] == "bad")
    if results and all(r[0] == "ok" for r in results):
        return results[0]
    return next((r for r in results if r[0] == "skip"), ("skip", "Численно проверить не удалось."))


def render_steps(steps):
    learning_note("первообразная", "Первообразная F(x) — функция, производная которой равна подынтегральной функции f(x). Поэтому интегрирование можно проверить обратным дифференцированием.", r"F'(x)=f(x),\qquad \int f(x)\,dx=F(x)+C", "после каждого преобразования сохраняйте равенство и не забывайте постоянную C для неопределённого интеграла.")
    for n, (title, lines) in enumerate(steps, 1):
        st.markdown(f"**Шаг {n}. {title}**")
        st.caption(explain_integral_step(title))
        for line in lines:
            st.latex(line)


def antiderivative_with_steps(expr, pts, steps_slot=None):
    """Первообразная с пошаговым выводом. Возвращает (F, результат_проверки) или (None, None)."""
    methods_data = fetch_methods("integral_methods", expr, timeout=30)
    if methods_data is not None:
        candidate = methods_data["methods"][0]["value"]
        check = run_check("check_antiderivative", candidate, expr, pts)
        if check[0] != "bad":
            def show():
                learning_note("первообразная", "Первообразная F(x) — функция, производная которой равна подынтегральной функции f(x). Поэтому результат всегда можно проверить дифференцированием.", r"\int f(x)\,dx=F(x)+C,\quad F'(x)=f(x)")
                render_methods(methods_data)
            if steps_slot is not None:
                with steps_slot.container():
                    with st.expander("Показать пошаговое решение", expanded=False):
                        show()
            else:
                show()
            return candidate, check
    data = None
    try:
        data = heavy("integration_steps", expr, timeout=20)
    except ComputationTimeout:
        if engine.remaining() <= 0:
            raise
    except Exception:
        data = None
    if data and data["ok"] and data["answer"] is not None:
        candidate = data["answer"]
        check = run_check("check_antiderivative", candidate, expr, pts)
        if check[0] != "bad":
            if steps_slot is not None:
                with steps_slot.container():
                    with st.expander("Показать пошаговое решение", expanded=False):
                        render_steps(data["steps"])
            else:
                render_steps(data["steps"])
            return candidate, check
    if data is not None and not data["ok"]:
        if steps_slot is not None:
            with steps_slot.container():
                with st.expander("Пошаговое решение", expanded=False):
                    st.info("Для этого интеграла автоматический пошаговый разбор недоступен — показан только результат.")
        else:
            st.info("Для этого интеграла автоматический пошаговый разбор недоступен — показан только результат.")
    F = heavy("integrate", expr, x)
    if F.has(sp.Integral):
        st.warning("SymPy не нашёл первообразную в элементарных функциях. "
                   "Попробуйте замену переменной или интегрирование по частям вручную.")
        return None, None
    return F, run_check("check_antiderivative", F, expr, pts)


def run_integral(raw, bounded, a_raw, b_raw):
    expr = parse_expr(raw)
    D = get_domain(expr)
    pts = sample_points(D)
    answer_slot = st.empty()
    steps_slot = st.empty()

    if not bounded:
        F, check = antiderivative_with_steps(expr, pts, steps_slot)
        if F is None:
            return
        with answer_slot.container():
            with st.container(border=True):
                st.markdown("<div class='ms-eyebrow'>Результат</div>", unsafe_allow_html=True)
                st.markdown("**Первообразная**")
                st.latex(rf"\int {L(expr)}\,dx={Ls(F)}+C")
                if F.has(sp.log):
                    st.caption("Для логарифма подразумевается модуль аргумента: ln|…|. C — произвольная постоянная.")
                else:
                    st.caption("C — произвольная постоянная.")
                show_check(*check)
        return

    a, b = parse_point(a_raw), parse_point(b_raw)
    lo, hi = sorted([a, b], key=lambda v: float(v) if v.is_finite else (float("inf") if v == sp.oo else float("-inf")))
    bad = sp.Intersection(sp.Complement(sp.S.Reals, D), sp.Interval(lo, hi))
    sing = finite_points(bad)
    if sing is None:
        raise ValueError("Подынтегральная функция не определена на части промежутка интегрирования.")
    interior = [p for p in sing if (lo == -sp.oo or fl(p) > fl(lo) + 1e-12)
                and (hi == sp.oo or fl(p) < fl(hi) - 1e-12)]
    improper = a.is_infinite or b.is_infinite or bool(sing)
    sign = 1 if a == lo else -1

    if improper:
        with steps_slot.container():
            with st.expander("Показать исследование несобственного интеграла", expanded=False):
                st.caption("Несобственный интеграл определяют через пределы. Сходимость устанавливают отдельно для каждой бесконечной границы или внутренней особой точки; конечность одного формального выражения SymPy сама по себе не заменяет проверку этих пределов.")
                st.info("Интеграл **несобственный**: " + (
                    "есть бесконечный предел интегрирования. " if (a.is_infinite or b.is_infinite) else "")
                    + (f"подынтегральная функция имеет особенность в точке(ах): {', '.join(sp.sstr(p) for p in sing)}. " if sing else "")
                    + "Он сходится, только если конечны все предельные значения.")
                cuts = [lo] + interior + [hi]
                total, ok_all = sp.Integer(0), True
                for left, right in zip(cuts[:-1], cuts[1:]):
                    part = heavy("integrate", expr, (x, left, right))
                    bad_part = diverges(part)
                    shown = r"\text{расходится}" if bad_part else L(part)
                    st.latex(rf"\int_{{{L(left)}}}^{{{L(right)}}} f\,dx={shown}")
                    if bad_part:
                        ok_all = False
                    else:
                        total += part
        if not ok_all:
            with answer_slot.container():
                st.error("Интеграл расходится (или SymPy не смог доказать сходимость).")
            return
        result = total if sign == 1 else -total
        check = run_check("check_definite", expr, lo, hi, sign, interior, result)
    else:
        F, step_check = antiderivative_with_steps(expr, pts, steps_slot)
        if F is None:
            return
        with steps_slot.container():
            with st.expander("Промежуточные вычисления по формуле Ньютона — Лейбница", expanded=False):
                st.caption("Формула Ньютона — Лейбница применима, когда на отрезке существует первообразная и интеграл корректно определён: ∫ₐᵇ f(x)dx = F(b) − F(a).")
                st.latex(rf"F(x)={Ls(F)}")
                st.latex(rf"F({L(b)})-F({L(a)})={L(safe_simplify(F.subs(x, b) - F.subs(x, a)))}")
        result = heavy("integrate", expr, (x, a, b))
        check = run_check("check_definite", expr, lo, hi, sign, interior, result)

    with answer_slot.container():
        with st.container(border=True):
            st.markdown("<div class='ms-eyebrow'>Результат</div>", unsafe_allow_html=True)
            st.markdown("**Определённый интеграл**")
            st.latex(rf"\int_{{{L(a)}}}^{{{L(b)}}} {L(expr)}\,dx")
            st.markdown("**Значение**")
            st.latex(Ls(result))
            if is_finite_number(result):
                approx = fl(result)
                if approx is not None:
                    st.caption(f"Приближённое значение: {approx:.8g}")
            show_check(*check)


# ------------------------------------------------------------
# Ряд Тейлора
# ------------------------------------------------------------
def run_taylor(raw, point_raw, degree):
    expr = parse_expr(raw)
    point = parse_point(point_raw)
    if point.is_infinite:
        raise ValueError("Точка разложения должна быть конечной.")
    n = int(degree)
    result = heavy("series", expr, x, point, n + 1)
    poly = result.removeO()

    lines, current, regular = [], expr, True
    try:
        for k in range(n + 1):
            val = safe_simplify(current.subs(x, point))
            if not is_finite_number(val):
                regular = False
                break
            lines.append(rf"f^{{({k})}}(a)={L(val)},\quad c_{{{k}}}=\frac{{f^{{({k})}}(a)}}{{{k}!}}={L(safe_simplify(val / sp.factorial(k)))}")
            current = dx(current)
    except Exception:
        regular = False

    with st.container(border=True):
        st.markdown("<div class='ms-eyebrow'>Результат</div>", unsafe_allow_html=True)
        st.markdown("**Многочлен Тейлора**")
        st.latex(Ls(poly))
        st.caption(f"Разложение около точки a = {sp.sstr(point)}, порядок n = {n}.")
        if regular:
            show_check(*run_check("check_taylor", expr, poly, point, n))
        else:
            st.warning("В точке разложения не удалось подтвердить существование всех производных до заданного порядка.")

    with st.expander("Показать пошаговое решение", expanded=False):
        learning_note("ряд Тейлора", "Многочлен Тейлора заменяет исходную функцию многочленом, который вблизи точки a совпадает с ней по значениям производных до выбранного порядка.", r"T_n(x)=\sum_{k=0}^{n}\frac{f^{(k)}(a)}{k!}(x-a)^k", "центр разложения a задаёт точку локального приближения, а факториал k! обязателен в каждом коэффициенте.")
        st.info("Для обычного многочлена Тейлора до порядка n нужны значения производных f(a), f′(a), …, f⁽ⁿ⁾(a). Если функция или одна из этих производных не существует в точке a, стандартное построение в этой точке неприменимо.")
        taylor_data = fetch_methods("taylor_methods", expr, point, n)
        if taylor_data is not None:
            render_methods(taylor_data)
            if regular:
                taylor_comparison_plot(expr, poly, point, n)
        else:
            st.write("Формула Тейлора около точки a:")
            st.latex(r"f(x)=\sum_{k=0}^{n}\frac{f^{(k)}(a)}{k!}(x-a)^k+o\left((x-a)^n\right)")
            st.write(f"Находим производные до порядка {n} и их значения при a = {sp.sstr(point)}:")
            if regular:
                st.latex(r"\begin{aligned}" + r"\\".join(lines) + r"\end{aligned}")
            else:
                st.warning("В точке разложения функция или её производные не определены. Ниже показано разложение, которое нашёл SymPy.")
                if lines:
                    st.latex(r"\begin{aligned}" + r"\\".join(lines) + r"\end{aligned}")
            show_math("Разложение с остаточным членом", result, simplify=False)
            show_math("Многочлен Тейлора", poly)
            if regular:
                taylor_comparison_plot(expr, poly, point, n)


# ------------------------------------------------------------
# Касательная и нормаль
# ------------------------------------------------------------
def run_tangent(raw, x0_raw, half):
    expr = parse_expr(raw)
    x0 = parse_point(x0_raw)
    if x0.is_infinite:
        raise ValueError("Абсцисса точки касания должна быть конечным числом.")
    if not in_set(get_domain(expr), fl(x0)):
        raise ValueError("Функция не определена в точке x₀.")
    y0 = safe_simplify(expr.subs(x, x0))
    if not is_finite_number(y0):
        raise ValueError("Значение функции в точке x₀ не является конечным числом.")
    derivative = dx(expr)
    D_f = get_domain(expr)
    fx0 = fl(x0)
    sides = {}
    for side in ("-", "+"):
        probe = fx0 + (1 if side == "+" else -1) * 1e-3 * max(1.0, abs(fx0))
        if in_set(D_f, probe) and real_at(expr, probe):
            try:
                sides[side] = lim_dir(derivative, x0, side)
            except Exception:
                pass
    vals = list(sides.values())
    if not vals:
        slope = safe_simplify(derivative.subs(x, x0))
        if not is_finite_number(slope):
            raise ValueError("Не удалось найти производную в точке x₀.")
        case = "regular"
    elif all(v == vals[0] for v in vals) and is_finite_number(vals[0]):
        slope, case = vals[0], "regular"
    elif all(v == vals[0] for v in vals) and vals[0].is_infinite:
        slope, case = vals[0], "vertical"
    else:
        slope, case = None, "corner"

    with st.container(border=True):
        st.markdown("<div class='ms-eyebrow'>Результат</div>", unsafe_allow_html=True)
        st.markdown(f"**Точка касания:** \\(({L(x0)}; {L(y0)})\\)")
        if case == "vertical":
            st.success("Касательная вертикальна.")
            show_eq("Касательная", sp.Symbol("x"), x0)
            show_eq("Нормаль", y, y0)
        elif case == "corner":
            st.warning("Производная в точке не существует: односторонние наклоны различны. Единой касательной нет.")
            st.latex(rf"f'_-(x_0)={L(sides.get('-', sp.nan))},\qquad f'_+(x_0)={L(sides.get('+', sp.nan))}")
        else:
            tangent = sp.expand(safe_simplify(y0 + slope * (x - x0)))
            show_eq("Касательная", y, tangent)
            if slope == 0:
                st.caption("Касательная горизонтальна, поэтому нормаль вертикальна.")
                show_eq("Нормаль", sp.Symbol("x"), x0)
                normal = None
            else:
                normal = sp.expand(safe_simplify(y0 - (x - x0) / slope))
                show_eq("Нормаль", y, normal)
            show_check(*run_check("check_tangent", expr, x0, slope))

    with st.expander("Показать пошаговое решение", expanded=False):
        learning_note("касательная и нормаль", "Касательная проходит через точку графика и имеет тот же наклон, что и график в этой точке. Нормаль проходит через эту же точку под прямым углом к касательной.", r"y-y_0=f'(x_0)(x-x_0)", "сначала найдите координаты точки (x₀, f(x₀)), затем наклон f′(x₀); для нормали используйте перпендикулярный наклон, если он конечен и ненулевой.")
        st.info("Если f′(x₀) существует и конечна, её значение задаёт угловой коэффициент касательной. Нормаль перпендикулярна касательной, поэтому её наклон равен −1/k при k ≠ 0. Особые случаи (вертикальная касательная или излом) рассматриваются отдельно.")
        show_math("Исходная функция", expr)
        show_math("Шаг 1. Производная f′(x)", derivative)
        show_math("Шаг 2. Значение функции y₀ = f(x₀)", y0)
        if sides:
            st.markdown("**Односторонние значения производной**")
            st.latex(rf"f'_-(x_0)={L(sides.get('-', sp.nan))},\qquad f'_+(x_0)={L(sides.get('+', sp.nan))}")
        if case == "regular":
            show_math("Шаг 3. Угловой коэффициент k = f′(x₀)", slope)
            st.write("Уравнение касательной: y − y₀ = k(x − x₀).")
            if slope != 0:
                st.write("Уравнение нормали: y − y₀ = −(x − x₀)/k.")

    if case == "vertical":
        numeric_plot(expr, fx0 - half, fx0 + half,
                     extra=[(sp.Integer(0) * x + y0, "Нормаль")], vlines=[x0],
                     marks={"Точка касания": [(fx0, fl(y0))]})
    elif case == "corner":
        numeric_plot(expr, fx0 - half, fx0 + half, marks={"Точка": [(fx0, fl(y0))]})
    else:
        extra = [(tangent, "Касательная")]
        vlines = []
        if slope == 0:
            vlines = [x0]
        else:
            extra.append((normal, "Нормаль"))
        numeric_plot(expr, fx0 - half, fx0 + half, extra=extra, vlines=vlines,
                     marks={"Точка касания": [(fx0, fl(y0))]})


# ------------------------------------------------------------
# Исследование функции
# ------------------------------------------------------------
def parity(expr, D, window, xmin, xmax):
    probes = (0.5, 1.3, 2.7)
    symmetric = all(in_set(D, t) == in_set(D, -t) for t in probes)
    if window and abs(xmin + xmax) > 1e-9:
        symmetric = False
    if not symmetric:
        return "Область определения несимметрична относительно нуля — функция ни чётная, ни нечётная."
    diff_even = safe_simplify(expr.subs(x, -x) - expr)
    diff_odd = safe_simplify(expr.subs(x, -x) + expr)
    if diff_even == 0:
        return "f(−x) = f(x): функция **чётная** (график симметричен относительно оси Oy)."
    if diff_odd == 0:
        return "f(−x) = −f(x): функция **нечётная** (график симметричен относительно начала координат)."
    return "Функция не является ни чётной, ни нечётной."


def vertical_asymptotes(expr, candidates, D):
    found = []
    for p in candidates:
        fp = fl(p)
        sides = {}
        for side in ("-", "+"):
            probe = fp + (1 if side == "+" else -1) * 1e-3 * max(1.0, abs(fp))
            if not in_set(D, probe) or not real_at(expr, probe):
                continue
            try:
                sides[side] = heavy("limit", expr, x, p, dir=side)
            except Exception:
                pass
        if any(v in (sp.oo, -sp.oo) for v in sides.values()):
            found.append((p, sides))
    return found


def infinity_asymptotes(expr, D_full):
    """Горизонтальные и наклонные асимптоты при x → ±∞."""
    results = []
    for sgn, name in ((1, "+∞"), (-1, "−∞")):
        inf = sgn * sp.oo
        if not in_set(D_full, sgn * 1e6) or not real_at(expr, sgn * 1e6):
            continue
        try:
            lim = heavy("limit", expr, x, inf)
        except Exception:
            continue
        entry = {"name": name, "limit": lim, "line": None}
        if is_finite_number(lim):
            entry["line"] = lim
            entry["kind"] = "горизонтальная"
        elif lim in (sp.oo, -sp.oo):
            try:
                k = heavy("limit", expr / x, x, inf)
                if is_finite_number(k) and k != 0:
                    b = heavy("limit", expr - k * x, x, inf)
                    if is_finite_number(b):
                        entry["line"] = safe_simplify(k * x + b)
                        entry["kind"] = "наклонная"
            except Exception:
                pass
        results.append(entry)
    return results


def run_study(raw, xmin, xmax):
    summary_slot = st.empty()
    if not xmin < xmax:
        raise ValueError("Правая граница графика должна быть больше левой.")
    expr = parse_expr(raw)
    st.latex("f(x)=" + L(expr))
    learning_note("исследование функции", "Исследование строится последовательно: сначала выясняем, где функция существует, затем изучаем её значения и поведение с помощью первой и второй производных, пределов и графика.", r"f'(x)\;\text{ — монотонность},\qquad f''(x)\;\text{ — выпуклость}", "каждый вывод подтверждается аналитически; график служит дополнительной проверкой, а не заменяет вычисления.")
    xr, Xr = sp.nsimplify(xmin, rational=True), sp.nsimplify(xmax, rational=True)
    W = sp.Interval(xr, Xr)
    D, D_full, window = study_domain(expr, xr, Xr)
    base = W if window else sp.S.Reals
    lo, hi = (xr, Xr) if window else (None, None)
    d1, d2 = sp.diff(expr, x), sp.diff(expr, x, 2)

    bpts = finite_points(D.boundary) or []
    if window:
        bpts = [p for p in bpts if abs(fl(p) - xmin) > 1e-12 and abs(fl(p) - xmax) > 1e-12]
    excluded = [p for p in bpts if not in_set(D, p)]
    marks, guides, vlines = {}, [], []

    with section("1. Область определения"):
        st.latex(r"D(f)=" + L(D))
        if window:
            st.caption(f"У функции бесконечно много корней или особенностей (например, периодичность), поэтому весь анализ "
                       f"выполнен на отрезке [{xmin:g}; {xmax:g}].")
        else:
            st.caption("Область найдена автоматически (учтены знаменатели, корни, логарифмы, обратные функции).")

    with section("2. Чётность и точка пересечения с Oy"):
        st.write(parity(expr, D, window, xmin, xmax))
        if in_set(D, 0.0):
            st.latex(rf"f(0)={Ls(expr.subs(x, 0))}")
        else:
            st.write("График не пересекает ось Oy (x = 0 не входит в область определения).")

    zeros = []
    with section("3. Нули функции"):
        zeros, note = solve_roots(expr, D, W, window)
        show_points("Нули f(x) = 0:", zeros)
        if note and zeros:
            st.caption(note)
        elif note:
            st.caption("Действительных нулей не найдено (" + note + ").")

    with summary_slot.container():
        with st.container(border=True):
            st.markdown("<div class='ms-eyebrow'>Краткая сводка</div>", unsafe_allow_html=True)
            st.markdown("**Область определения**")
            st.latex(r"D(f)=" + L(D))
            st.write("**Чётность:**", parity(expr, D, window, xmin, xmax))
            if zeros:
                st.write("**Нули:**", ", ".join(sp.sstr(z) for z in zeros))
            else:
                st.write("**Нули:** не обнаружены на рассматриваемой области.")
            if window:
                st.caption(f"Подробный анализ выполнен на отрезке [{xmin:g}; {xmax:g}].")

    with section("4. Производные"):
        show_math("Первая производная", sp.factor(d1) if d1.is_rational_function(x) else d1)
        show_math("Вторая производная", sp.factor(d2) if d2.is_rational_function(x) else d2)

    extrema_marks = []
    maxima, minima = [], []
    with section("5. Возрастание, убывание и экстремумы"):
        st.caption("Знак f′(x) определяет монотонность: при f′ > 0 функция возрастает, при f′ < 0 — убывает. Кандидаты на экстремум — точки, где f′ = 0 или производная не существует; затем проверяем смену знака.")
        stat, note = solve_roots(d1, D, W, window)
        nd = nondifferentiable_points(d1, D, base)
        crit = unique_points(stat + nd + bpts)
        rows, pts = sign_table(d1, crit, D, lo, hi)
        st.table([
            {**r, "Знак": "Плюс (+)" if r["Знак"] == "+" else "Минус (−)" if r["Знак"] == "−" else r["Знак"]}
            for r in rows
        ])
        st.write("**Возрастает:**", join_intervals(rows, "+"))
        st.write("**Убывает:**", join_intervals(rows, "−"))
        if note:
            st.caption("Стационарные точки " + note + ".")
        extrema = []
        for i, p in enumerate(pts):
            if not in_set(D, p):
                continue
            ls, rs = rows[i]["Знак"], rows[i + 1]["Знак"]
            if ls == "+" and rs == "−":
                kind = "локальный максимум"
                maxima.append(fl(p))
            elif ls == "−" and rs == "+":
                kind = "локальный минимум"
                minima.append(fl(p))
            else:
                continue
            val = safe_simplify(expr.subs(x, p))
            extrema.append(f"{kind}: ({sp.sstr(p)}; {sp.sstr(val)})")
            extrema_marks.append((fl(p), fl(val)))
        st.write("**Экстремумы:**", "; ".join(extrema) if extrema else "не обнаружены.")
        if extrema_marks:
            marks["Экстремумы"] = extrema_marks

    inflection_marks = []
    with section("6. Выпуклость и точки перегиба"):
        st.caption("Знак f″(x) показывает направление выпуклости на промежутках. Точка, где f″ = 0 или не существует, является лишь кандидатом на перегиб: нужно проверить смену знака второй производной.")
        cand, note = solve_roots(d2, D, W, window)
        nd2 = nondifferentiable_points(d2, D, base)
        crit2 = unique_points(cand + nd2 + nd + bpts)
        rows2, pts2 = sign_table(d2, crit2, D, lo, hi)
        st.table([
            {**r, "Знак": "Плюс (+)" if r["Знак"] == "+" else "Минус (−)" if r["Знак"] == "−" else r["Знак"]}
            for r in rows2
        ])
        st.write("**f″(x) > 0 (выпукла вниз):**", join_intervals(rows2, "+"))
        st.write("**f″(x) < 0 (выпукла вверх):**", join_intervals(rows2, "−"))
        inflections = []
        for i, p in enumerate(pts2):
            if not in_set(D, p):
                continue
            ls, rs = rows2[i]["Знак"], rows2[i + 1]["Знак"]
            if ls in ("+", "−") and rs in ("+", "−") and ls != rs:
                val = safe_simplify(expr.subs(x, p))
                inflections.append(f"({sp.sstr(p)}; {sp.sstr(val)})")
                inflection_marks.append((fl(p), fl(val)))
        st.write("**Точки перегиба:**", "; ".join(inflections) if inflections else "не обнаружены.")
        if inflection_marks:
            marks["Точки перегиба"] = inflection_marks

    if zeros:
        marks["Нули"] = [(fl(z), 0.0) for z in zeros]

    with section("7. Асимптоты"):
        vert = vertical_asymptotes(expr, bpts, D)
        if vert:
            for p, sides in vert:
                parts = [rf"\lim_{{x\to {L(p)}^{{{sg}}}}}f={L(v)}" for sg, v in
                         (("-", sides.get("-")), ("+", sides.get("+"))) if v is not None]
                joined = r",\ ".join(parts)
                st.latex(rf"x={L(p)}\quad\left({joined}\right)")
            vlines = [fl(p) for p, _ in vert]
        else:
            st.write("**Вертикальные асимптоты:** не обнаружены.")
        inf_info = infinity_asymptotes(expr, D_full)
        if not inf_info:
            st.write("Область определения ограничена с этой стороны, асимптот при x → ±∞ нет.")
        for entry in inf_info:
            nm = entry["name"].replace("−", "-")
            st.latex(rf"\lim_{{x\to {nm}}}f(x)={L(entry['limit'])}")
            if entry["line"] is not None:
                st.latex(rf"y={L(entry['line'])}\ \text{{ — {entry['kind']} асимптота при }}x\to {nm}")
                guides.append((sp.sympify(entry["line"]), f"y = {sp.sstr(entry['line'])}"))
        if inf_info and not any(e["line"] is not None for e in inf_info):
            st.write("Горизонтальных и наклонных асимптот нет.")

    with section("8. График"):
        numeric_plot(expr, xmin, xmax, breaks=[fl(p) for p in bpts], vlines=vlines,
                     guides=guides, marks=marks)
    with section("9. Численная проверка"):
        verify("check_points", expr, [fl(z) for z in zeros], maxima, minima)
    st.info("Автоматический анализ может быть неполным для сложных функций — проверяйте ключевые пункты вручную.")


# ------------------------------------------------------------
# Интерфейс
# ------------------------------------------------------------
FORMULA_TEMPLATES = [
    ("Квадрат", "x**2"),
    ("Синус", "sin(x)"),
    ("Косинус", "cos(x)"),
    ("Экспонента", "exp(x)"),
    ("Логарифм", "ln(x)"),
    ("Корень", "sqrt(x)"),
    ("Дробь", "1/(x**2+1)"),
    ("Замечательный предел", "sin(x)/x"),
]


def set_formula_template(key, value):
    """Подставляет выбранный шаблон до создания виджета поля ввода."""
    st.session_state[key] = value


def function_input(label, default, key):
    # Шаблоны вынесены в popover, чтобы не перегружать рабочую область.
    with st.popover("Шаблоны формул"):
        st.caption("Выбери заготовку — её можно сразу изменить в поле ниже.")
        cols = st.columns(2)
        for i, (title, value) in enumerate(FORMULA_TEMPLATES):
            cols[i % 2].button(
                title, key=f"template_{key}_{i}", use_container_width=True,
                on_click=set_formula_template, args=(key, value),
            )
    raw = st.text_input(label, default, key=key,
                        placeholder="Например: x**2 + 3*sin(x)",
                        help="Можно вводить x^2, 2x, sin(x), sqrt(x), ln(x), exp(x) и другие поддерживаемые выражения.")
    try:
        parsed = parse_expr(raw)
        st.caption("Предпросмотр распознанной формулы")
        st.latex("f(x)=" + L(parsed))
    except ValueError as err:
        st.caption(f":red[{err}]")
    return raw


TIME_LIMIT_MAX = int(os.environ.get("MATHSOLVER_MAX_TIME", "60"))
TIME_LIMIT_DEFAULT = min(25, TIME_LIMIT_MAX)


def guarded(fn, *args):
    limit = float(st.session_state.get("time_limit", TIME_LIMIT_DEFAULT))
    engine.start_budget(limit)
    try:
        with st.spinner("Считаю…"):
            fn(*args)
    except ValueError as err:
        st.error(str(err))
    except ComputationTimeout:
        st.error(f"Вычисление не уложилось в {limit:.0f} с и было остановлено. "
                 "Упростите выражение или увеличьте лимит времени в боковой панели.")
    except Exception as err:
        st.error(f"Не удалось выполнить вычисление ({type(err).__name__}). "
                 "Проверьте запись или упростите выражение.")


def remember(key, args):
    """Запоминаем запрос, чтобы результат не пропадал при перерисовке страницы."""
    st.session_state[key] = args


def set_example(values):
    """Заполняет поля выбранного инструмента учебным примером до их отрисовки."""
    for key, value in values.items():
        st.session_state[key] = value


INTEGRAL_STEP_NOTES = [
    ("Сумма", "Интеграл суммы равен сумме интегралов: это свойство линейности интеграла."),
    ("Постоянный множитель", "Постоянный множитель можно вынести за знак интеграла."),
    ("Замена переменной", "Подстановка вводит новую переменную u и одновременно заменяет дифференциал; важно согласовать обе части."),
    ("Подстановка", "Здесь используется замена переменной. После вычисления нужно вернуться к исходной переменной."),
    ("по частям", "Используется формула интегрирования по частям: ∫u·dv = u·v − ∫v·du."),
    ("Частями", "Используется формула интегрирования по частям: ∫u·dv = u·v − ∫v·du."),
    ("Табличный", "Распознана стандартная табличная форма. Результат можно проверить дифференцированием."),
    ("ln|u|", "Это логарифмический случай: ∫u′/u dx = ln|u| + C."),
]


def explain_integral_step(title):
    lower = title.lower()
    for marker, note in INTEGRAL_STEP_NOTES:
        if marker.lower() in lower:
            return note
    if "возвращаемся" in lower:
        return "После вычисления в новой переменной возвращаемся к исходной переменной интегрирования."
    if "преобразование" in lower:
        return "Выполняется алгебраическое преобразование подынтегрального выражения; проверьте его обратным дифференцированием."
    return "Промежуточный шаг алгоритма интегрирования. Контрольный критерий: производная найденной первообразной должна совпадать с подынтегральной функцией."


LEARNING_GUIDES = {
    "Предел": {
        "goal": "Научиться выбирать способ вычисления предела, а не просто нажимать кнопку.",
        "hints": [
            "Начни с прямой подстановки. Для конечной точки проверь, определена ли функция и непрерывна ли она в этой точке.",
            "Если получилось 0/0 или ∞/∞, попробуй разложение на множители, сокращение или домножение на сопряжённое. Правило Лопиталя применяй только при выполнении его условий.",
            "Для двустороннего предела сравни левый и правый пределы. На бесконечности выделяй старшие степени или используй эквивалентные преобразования.",
        ],
    },
    "Производная": {
        "goal": "Научиться распознавать структуру функции и выбирать правило дифференцирования.",
        "hints": [
            "Разбей выражение на части: сумма, произведение, частное, степень или сложная функция. Постоянный множитель можно вынести за знак производной.",
            "Для произведения используй (uv)' = u'v + uv'; для частного — (u'v − uv')/v²; для сложной функции — f'(u)·u'.",
            "После дифференцирования упрости результат. Проверь, что не перепутал правило произведения с произведением производных, и сравни с численной проверкой.",
        ],
    },
    "Интеграл": {
        "goal": "Научиться подбирать метод интегрирования и проверять найденную первообразную.",
        "hints": [
            "Сначала определи тип задачи: неопределённый, определённый или несобственный интеграл. Упрости подынтегральное выражение.",
            "Ищи табличную форму, линейность, замену переменной или интегрирование по частям. При замене обязательно преобразуй и dx.",
            "Для определённого интеграла используй F(b) − F(a), если условия применимости выполнены. Для несобственного интеграла исследуй пределы; первообразную проверяй дифференцированием.",
        ],
    },
    "Ряд Тейлора": {
        "goal": "Понять, как строится многочлен Тейлора около заданной точки.",
        "hints": [
            "Зафиксируй центр разложения a и нужный порядок n. Сначала найди значение f(a).",
            "Последовательно вычисли f'(a), f''(a) и остальные производные до порядка n. Коэффициент при (x−a)^k равен f⁽ᵏ⁾(a)/k!.",
            "Собери сумму от k=0 до n. Проверь, что функция имеет необходимые производные в центре разложения; ряд около нуля — частный случай при a=0.",
        ],
    },
    "Касательная и нормаль": {
        "goal": "Научиться получать уравнения касательной и нормали из геометрического смысла производной.",
        "hints": [
            "Сначала найди точку графика: y₀ = f(x₀). Убедись, что функция определена в x₀.",
            "Найди наклон касательной k = f'(x₀). Тогда её уравнение: y − y₀ = k(x − x₀).",
            "Нормаль перпендикулярна касательной: при конечном k ≠ 0 её наклон −1/k. Если k=0 или касательная вертикальна, используй отдельный геометрический случай.",
        ],
    },
    "Исследование функции": {
        "goal": "Выстроить последовательный план исследования функции и не делать выводы только по графику.",
        "hints": [
            "Начни с области определения, пересечений с осями и чётности/нечётности. Отметь точки, исключённые из области определения.",
            "Используй f'(x): критические точки делят область на промежутки, а знак производной показывает возрастание и убывание. Для выпуклости исследуй f''(x).",
            "Кандидат на экстремум или перегиб ещё нужно проверить сменой знака. Асимптоты ищи через пределы; в конце сопоставь выводы с графиком.",
        ],
    },
}


# ------------------------------------------------------------
# История и статистика тренажёра: личные для каждого посетителя
# ------------------------------------------------------------
# Данные лежат только в сессии браузера: на сервере ничего не сохраняется и
# посетители не видят чужих результатов. Чтобы не потерять прогресс,
# историю можно скачать файлом и загрузить обратно (страница «История и статистика»).
TRAINER_LOG_KEY = "trainer_log"
MAX_LOG_ENTRIES = 2000
LOG_FIELDS = ("task_id", "created_at", "topic", "difficulty", "prompt", "user_answer", "expected_answer", "is_correct")


def _trainer_log():
    return st.session_state.setdefault(TRAINER_LOG_KEY, [])


def init_database():
    """Оставлено для совместимости: хранилище создаётся при первом обращении."""
    _trainer_log()


def save_trainer_attempt(task, user_answer, correct):
    """Сохраняет одну проверенную попытку; task_id защищает от дублей при rerun."""
    task_id = st.session_state.get("trainer_task_id") or str(uuid.uuid4())
    st.session_state["trainer_task_id"] = task_id
    log = _trainer_log()
    if any(item["task_id"] == task_id for item in log):
        return
    log.append({
        "task_id": task_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "topic": task["topic"],
        "difficulty": task.get("difficulty", st.session_state.get("trainer_difficulty", "Начальный")),
        "prompt": task.get("prompt", ""),
        "user_answer": str(user_answer)[:500],
        "expected_answer": sp.sstr(task["expected"]),
        "is_correct": int(bool(correct)),
    })
    del log[:-MAX_LOG_ENTRIES]


def get_trainer_stats():
    log = _trainer_log()
    total = len(log)
    correct = sum(item["is_correct"] for item in log)
    topics = {}
    for item in log:
        bucket = topics.setdefault(item["topic"], {"topic": item["topic"], "attempts": 0, "correct": 0})
        bucket["attempts"] += 1
        bucket["correct"] += item["is_correct"]
    by_topic = [topics[name] for name in sorted(topics)]
    streak = 0
    for item in reversed(log[-100:]):
        if item["is_correct"]:
            streak += 1
        else:
            break
    history = list(reversed(log[-200:]))
    return total, correct, streak, by_topic, history


def get_recent_topic_performance(limit_per_topic=12):
    """Последние попытки по каждой теме; используется только для адаптивного подбора."""
    result = {}
    for item in reversed(_trainer_log()):
        bucket = result.setdefault(item["topic"], [])
        if len(bucket) < limit_per_topic:
            bucket.append(dict(item))
    return result


def clear_trainer_history():
    _trainer_log().clear()


def get_latest_wrong_attempt():
    """Возвращает последнюю неверную попытку для повторного решения."""
    for item in reversed(_trainer_log()):
        if not item["is_correct"]:
            return item
    return None


def export_history_json():
    return json.dumps({"app": "Math Solver", "version": 1, "attempts": _trainer_log()},
                      ensure_ascii=False, indent=1).encode("utf-8")


def import_history_json(raw_bytes):
    """Безопасно добавляет попытки из файла. Возвращает число добавленных записей."""
    data = json.loads(raw_bytes.decode("utf-8"))
    items = data.get("attempts") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError("Файл не похож на сохранённую историю Math Solver.")
    log = _trainer_log()
    known = {item["task_id"] for item in log}
    added = 0
    for item in items[:MAX_LOG_ENTRIES]:
        if not isinstance(item, dict) or any(f not in item for f in LOG_FIELDS):
            continue
        clean = {f: str(item[f])[:600] for f in LOG_FIELDS}
        clean["is_correct"] = 1 if str(item["is_correct"]) in ("1", "True", "true") else 0
        if clean["task_id"] in known:
            continue
        known.add(clean["task_id"])
        log.append(clean)
        added += 1
    log.sort(key=lambda item: item["created_at"])
    del log[:-MAX_LOG_ENTRIES]
    return added


def adaptive_recommendation(topic_filter="Все темы", base_difficulty="Начальный", last_topic=None):
    """Подбирает слабую/недостаточно изученную тему и регулирует уровень по недавним ответам."""
    performance = get_recent_topic_performance()
    topics = TRAINER_TOPICS[1:]
    if topic_filter != "Все темы":
        topics = [topic_filter]

    ranked = []
    for topic in topics:
        recent = performance.get(topic, [])
        count = len(recent)
        accuracy = (sum(item["is_correct"] for item in recent) / count) if count else None
        # Неизученная тема получает умеренный приоритет; подтверждённые ошибки — более высокий.
        weakness = (1.0 - accuracy) if accuracy is not None else 0.45
        exploration = 0.35 / ((count + 1) ** 0.5)
        score = weakness * 0.72 + exploration
        if topic == last_topic and len(topics) > 1:
            score -= 0.18  # по возможности чередуем темы
        ranked.append((score, topic, count, accuracy, recent))

    ranked.sort(key=lambda item: (item[0], -item[2]), reverse=True)
    _, selected_topic, count, accuracy, recent = ranked[0]

    base_level = TRAINER_DIFFICULTIES.index(base_difficulty)
    # Продолжаем движение от последнего реально использованного уровня, а не
    # каждый раз от базового: так можно постепенно пройти все три уровня.
    current_level = base_level
    if recent:
        try:
            current_level = TRAINER_DIFFICULTIES.index(recent[0]["difficulty"])
        except (ValueError, KeyError):
            current_level = base_level
    recommended_level = current_level
    reason_parts = []
    if count == 0:
        reason_parts.append("по этой теме ещё нет попыток — начнём с выбранного базового уровня")
    elif count >= 3:
        recent_accuracy = accuracy or 0.0
        if recent_accuracy >= 0.80 and count >= 4:
            recommended_level = min(2, current_level + 1)
            reason_parts.append(f"точность последних {count} попыток — {recent_accuracy:.0%}, поэтому можно усложнить задания")
        elif recent_accuracy < 0.50:
            recommended_level = max(0, current_level - 1)
            reason_parts.append(f"точность последних {count} попыток — {recent_accuracy:.0%}, поэтому немного снизим сложность")
        else:
            reason_parts.append(f"текущая точность по теме — {recent_accuracy:.0%}; сохраняем текущий уровень")
    else:
        reason_parts.append(f"пока только {count} попытки по теме — сохраняем текущий уровень")

    if topic_filter == "Все темы":
        if count and accuracy is not None and accuracy < 0.65:
            reason_parts.insert(0, "выбрана тема, где сейчас больше всего затруднений")
        elif count == 0:
            reason_parts.insert(0, "выбрана тема, которую ещё почти не тренировали")
        else:
            reason_parts.insert(0, "подобрана тема с учётом недавних результатов")
    return {
        "topic": selected_topic,
        "difficulty": TRAINER_DIFFICULTIES[recommended_level],
        "accuracy": accuracy,
        "attempts": count,
        "reason": "; ".join(reason_parts),
    }


def load_wrong_attempt():
    row = get_latest_wrong_attempt()
    if not row:
        return
    try:
        expected = parse_expr(row["expected_answer"], allow_x=True)
    except Exception:
        st.session_state["trainer_feedback"] = {
            "correct": False,
            "message": "Не удалось восстановить старую задачу. Создай новую задачу по этой теме.",
        }
        return
    topic = row["topic"]
    topic_to_mode = {
        "Пределы": "Предел", "Производные": "Производная",
        "Интегралы": "Интеграл", "Ряды Тейлора": "Ряд Тейлора",
        "Касательная": "Касательная и нормаль",
        "Исследование функции": "Исследование функции",
    }
    st.session_state["trainer_task"] = {
        "topic": topic, "difficulty": row["difficulty"], "title": "Повтори задачу, в которой раньше была ошибка",
        "prompt": row["prompt"], "prompt_math": None,
        "expected": expected, "answer_label": "Введи ответ",
        "solution": "Это повтор ранее решавшейся задачи. Восстанови решение самостоятельно, затем открой разбор и сравни ключевые шаги.",
        "solution_math": expected,
        "kind": "expression" if expected.free_symbols else "scalar",
        "steps": [{"label": "Восстанови ответ к ранее неверно решённой задаче", "expected": expected,
                   "kind": "expression" if expected.free_symbols else "scalar"}],
    }
    st.session_state["trainer_task_id"] = str(uuid.uuid4())
    st.session_state["trainer_task_settings"] = (st.session_state.get("trainer_topic", "Все темы"), st.session_state.get("trainer_difficulty", "Начальный"))
    st.session_state["trainer_answer"] = ""
    st.session_state["trainer_submitted"] = False
    st.session_state["trainer_feedback"] = None
    st.session_state["trainer_hint_count"] = 0
    st.session_state["trainer_step_results"] = None
    st.session_state["trainer_replay_mode"] = True


# ------------------------------------------------------------
# Тренажёр: генерация задач и проверка ответов
# ------------------------------------------------------------
TRAINER_TOPICS = ["Все темы", "Пределы", "Производные", "Интегралы", "Ряды Тейлора", "Касательная", "Исследование функции"]
TRAINER_DIFFICULTIES = ["Начальный", "Средний", "Продвинутый"]


def make_trainer_task(topic, difficulty):
    """Создаёт задачу с точным символьным эталоном. Ответы не хранятся в UI-тексте."""
    if topic == "Все темы":
        topic = random.choice(TRAINER_TOPICS[1:])
    level = TRAINER_DIFFICULTIES.index(difficulty)

    if topic == "Производные":
        if level == 0:
            a, n = random.randint(2, 7), random.randint(2, 5)
            expr = a * x**n + 3*x
        elif level == 1:
            a, n, b = random.randint(2, 5), random.randint(2, 4), random.randint(1, 5)
            expr = a*x**n * (x + b)
        else:
            a, n, b = random.randint(2, 5), random.randint(2, 4), random.randint(1, 4)
            expr = (x**2 + a) * sp.sin(b*x)
        expected = sp.diff(expr, x)
        return {"topic": topic, "title": "Найди производную функции", "prompt": f"f(x) = {sp.sstr(expr)}", "prompt_math": rf"f(x)={sp.latex(expr)}", "expected": expected,
                "answer_label": "Введи f′(x)", "solution": f"Применяем правила дифференцирования к f(x) = {sp.sstr(expr)}.",
                "solution_math": expected, "kind": "expression",
                "steps": [{"label": "Найди производную f′(x)", "expected": expected, "kind": "expression"}]}

    if topic == "Пределы":
        if level == 0:
            a = random.randint(1, 8)
            expr = (x**2 - a**2)/(x-a)
            point = a
            expected = 2*a
            explanation = "Разложим числитель: x²−a²=(x−a)(x+a). При x≠a сокращаем общий множитель, затем подставляем x=a."
        elif level == 1:
            a, b = random.randint(2, 6), random.randint(2, 5)
            expr = (sp.sin(a*x))/(b*x)
            point = 0
            expected = sp.Rational(a, b)
            explanation = "Используем первый замечательный предел: sin(u)/u → 1 при u→0. Выносим отношение коэффициентов."
        else:
            a, b = random.randint(2, 5), random.randint(1, 4)
            expr = (a*x**2 + b*x + 1)/(x**2 - 3*x + 2)
            point = sp.oo
            expected = a
            explanation = "При x→∞ делим числитель и знаменатель на x². Слагаемые с 1/x и 1/x² стремятся к нулю, остаётся отношение старших коэффициентов."
        if level == 0:
            steps = [{"label": "После разложения разности квадратов и сокращения, какое выражение остаётся?", "expected": x + a, "kind": "expression"},
                     {"label": "Подставь точку в упрощённое выражение", "expected": expected, "kind": "scalar"}]
        else:
            steps = [{"label": "Определи итоговое значение после применения замечательного предела / выделения старших коэффициентов", "expected": expected, "kind": "scalar"}]
        return {"topic": topic, "title": "Вычисли предел", "prompt": f"lim (x → {sp.sstr(point)})  {sp.sstr(expr)}", "prompt_math": rf"\lim_{{x\to {sp.latex(point)}}} {sp.latex(expr)}", "expected": expected,
                "answer_label": "Введи значение предела", "solution": explanation, "solution_math": expected, "kind": "scalar", "steps": steps}

    if topic == "Интегралы":
        if level == 0:
            n = random.randint(1, 5)
            expr = x**n
            lo, hi = 0, 1
        elif level == 1:
            a, n = random.randint(2, 5), random.randint(1, 4)
            expr = a*x**n + 2*x
            lo, hi = 0, 1
        else:
            a, b = random.randint(1, 4), random.randint(2, 5)
            expr = a*x + b
            lo, hi = -1, 2
        primitive = sp.integrate(expr, x)
        expected = sp.integrate(expr, (x, lo, hi))
        return {"topic": topic, "title": "Вычисли определённый интеграл", "prompt": f"∫[{lo}; {hi}] ({sp.sstr(expr)}) dx", "prompt_math": rf"\int_{{{lo}}}^{{{hi}}} {sp.latex(expr)}\,dx", "expected": expected,
                "answer_label": "Введи числовой ответ", "solution": "Находим первообразную F(x), затем применяем формулу Ньютона — Лейбница: F(b) − F(a).",
                "solution_math": expected, "kind": "scalar",
                "steps": [{"label": "Найди первообразную F(x) без постоянной интегрирования", "expected": primitive, "kind": "expression"},
                          {"label": "Вычисли F(b) − F(a)", "expected": expected, "kind": "scalar"}]}

    if topic == "Ряды Тейлора":
        a = random.randint(2, 6)
        if level == 0:
            expr = sp.exp(a*x)
            expected = sp.Rational(a**2, 2)
            explanation = "Для e^(ax) коэффициент при x² равен f″(0)/2!. Здесь f″(x)=a²e^(ax), поэтому f″(0)/2=a²/2."
        elif level == 1:
            expr = sp.cos(a*x)
            expected = -sp.Rational(a**2, 2)
            explanation = "Коэффициент при x² равен f″(0)/2!. Для cos(ax) вторая производная равна −a²cos(ax), значит коэффициент −a²/2."
        else:
            expr = sp.log(1+a*x)
            expected = -sp.Rational(a**2, 2)
            explanation = "Используем формулу коэффициента Тейлора f″(0)/2!. Для ln(1+ax) вторая производная в нуле равна −a²."
        second_at_zero = sp.diff(expr, x, 2).subs(x, 0)
        return {"topic": topic, "title": "Найди коэффициент при x² в разложении Маклорена", "prompt": f"f(x) = {sp.sstr(expr)}", "prompt_math": rf"f(x)={sp.latex(expr)}", "expected": expected,
                "answer_label": "Коэффициент при x²", "solution": explanation, "solution_math": expected, "kind": "scalar",
                "steps": [{"label": "Вычисли f″(0)", "expected": second_at_zero, "kind": "scalar"},
                          {"label": "Раздели f″(0) на 2! и получи коэффициент при x²", "expected": expected, "kind": "scalar"}]}

    if topic == "Исследование функции":
        if level == 0:
            a, b = random.randint(1, 5), random.randint(-4, 4)
            expr = (x-a)**2 + b
            expected = sp.Integer(a)
        elif level == 1:
            a, b = random.randint(1, 5), random.randint(-5, 5)
            expr = 2*x**2 - 4*a*x + b
            expected = sp.Integer(a)
        else:
            a, b = random.randint(1, 5), random.randint(-5, 5)
            expr = 3*x**2 + 6*a*x + b
            expected = sp.Integer(-a)
        derivative = sp.diff(expr, x)
        return {"topic": topic, "title": "Найди абсциссу точки минимума функции", "prompt": f"f(x) = {sp.sstr(expr)}", "prompt_math": rf"f(x)={sp.latex(expr)}", "expected": expected,
                "answer_label": "Введи x координату минимума", "solution": "Это квадратичная функция с положительным коэффициентом при x², поэтому вершина является точкой минимума. Абсцисса вершины параболы: x₀ = −b/(2a), где a и b — коэффициенты при x² и x.",
                "solution_math": expected, "kind": "scalar",
                "steps": [{"label": "Найди производную f′(x)", "expected": derivative, "kind": "expression"},
                          {"label": "Приравняй производную к нулю и найди x₀", "expected": expected, "kind": "scalar"}]}

    # Касательная: проверяем наклон в заданной точке.
    a, b, x0 = random.randint(1, 5), random.randint(1, 5), random.randint(-3, 3)
    if level == 0:
        expr = a*x**2 + b*x
    elif level == 1:
        expr = a*x**3 - b*x
    else:
        expr = a*sp.sin(x) + b*x**2
    derivative = sp.diff(expr, x)
    expected = derivative.subs(x, x0)
    return {"topic": "Касательная", "title": "Найди угловой коэффициент касательной", "prompt": f"f(x) = {sp.sstr(expr)},  x₀ = {x0}", "prompt_math": rf"f(x)={sp.latex(expr)},\quad x_0={x0}", "expected": expected,
            "answer_label": "Введи f′(x₀)", "solution": "Угловой коэффициент касательной равен значению производной в точке: k = f′(x₀). Сначала дифференцируем функцию, затем подставляем x₀.",
            "solution_math": expected, "kind": "scalar",
            "steps": [{"label": "Найди производную f′(x)", "expected": derivative, "kind": "expression"},
                      {"label": f"Подставь x₀ = {x0} в производную", "expected": expected, "kind": "scalar"}]}


def start_trainer_task():
    topic_filter = st.session_state.get("trainer_topic", "Все темы")
    base_difficulty = st.session_state.get("trainer_difficulty", "Начальный")
    adaptive = bool(st.session_state.get("trainer_adaptive", False))
    if adaptive:
        recommendation = adaptive_recommendation(
            topic_filter, base_difficulty, st.session_state.get("trainer_last_adaptive_topic")
        )
        topic, difficulty = recommendation["topic"], recommendation["difficulty"]
        st.session_state["trainer_adaptive_recommendation"] = recommendation
        st.session_state["trainer_last_adaptive_topic"] = topic
    else:
        topic, difficulty = topic_filter, base_difficulty
        st.session_state["trainer_adaptive_recommendation"] = None
    task = make_trainer_task(topic, difficulty)
    task["difficulty"] = difficulty
    st.session_state["trainer_task"] = task
    st.session_state["trainer_task_id"] = str(uuid.uuid4())
    st.session_state["trainer_task_settings"] = (topic_filter, base_difficulty, adaptive)
    st.session_state["trainer_answer"] = ""
    st.session_state["trainer_submitted"] = False
    st.session_state["trainer_feedback"] = None
    st.session_state["trainer_hint_count"] = 0
    st.session_state["trainer_step_results"] = None
    st.session_state["trainer_replay_mode"] = False


def trainer_expressions_equal(raw_value, expected, kind="expression"):
    """Сравнивает математические выражения, а не текстовые записи."""
    answer = parse_expr(raw_value, allow_x=(kind != "scalar"))
    difference = sp.simplify(answer - expected)
    equal = difference == 0 or difference.equals(0) is True
    if not equal and kind == "scalar":
        numeric = sp.N(difference)
        try:
            equal = bool(numeric.is_real and abs(float(numeric)) < 1e-9)
        except (TypeError, ValueError):
            equal = False
    return bool(equal)


def trainer_step_diagnostic(task, step_index):
    """Даёт направляющую подсказку, не раскрывая правильный ответ."""
    topic = task.get("topic", "")
    hints = {
        "Пределы": [
            "Проверь разложение числителя на множители и убедись, что сокращаешь именно общий множитель.",
            "После упрощения подставь значение, к которому стремится x. Не подставляй его в исходную дробь до устранения неопределённости.",
        ],
        "Производные": ["Проверь правило дифференцирования для каждого слагаемого. Для сложной функции не забудь производную внутренней части."],
        "Интегралы": [
            "Проверь правило интегрирования степени: показатель увеличивается на единицу, а результат делится на новый показатель.",
            "Подставь сначала верхний предел, затем нижний и вычисли разность F(b) − F(a).",
        ],
        "Ряды Тейлора": [
            "Сначала найди вторую производную исходной функции, затем вычисли её значение в центре разложения.",
            "Коэффициент при x² получается делением второй производной в нуле на 2!.",
        ],
        "Касательная": [
            "Сначала дифференцируй всю исходную функцию. Вспомни правила произведения и цепное правило, если они нужны.",
            "Подставляй x₀ именно в производную: её значение и есть угловой коэффициент касательной.",
        ],
        "Исследование функции": [
            "Найди производную и аккуратно приведи подобные слагаемые. Проверь коэффициенты при x.",
            "Приравняй производную к нулю. Для квадратичной функции проверь знак в формуле вершины x₀ = −b/(2a).",
        ],
    }
    topic_hints = hints.get(topic, ["Проверь применённое правило и аккуратность алгебраических преобразований."])
    return topic_hints[min(step_index, len(topic_hints)-1)]


def check_trainer_answer():
    task = st.session_state.get("trainer_task")
    raw = st.session_state.get("trainer_answer", "")
    if not task:
        return
    try:
        expected = task["expected"]
        correct = trainer_expressions_equal(raw, expected, task["kind"])
        st.session_state["trainer_submitted"] = True
        st.session_state["trainer_feedback"] = {"correct": bool(correct), "message": "Верно! Отличная работа." if correct else "Пока неверно. Сверь свой ход решения с разбором ниже."}
        save_trainer_attempt(task, raw, correct)
    except ValueError as err:
        st.session_state["trainer_feedback"] = {"correct": False, "message": f"Не удалось проверить запись: {err}"}


def render_trainer():
    st.header("Тренажёр по математическому анализу")
    st.caption("Решай самостоятельно, проверяй ход рассуждений по этапам и возвращайся к задачам, в которых раньше ошибался.")
    settings = (st.session_state.get("trainer_topic", "Все темы"),
                st.session_state.get("trainer_difficulty", "Начальный"),
                bool(st.session_state.get("trainer_adaptive", False)))
    if ("trainer_task" not in st.session_state or
            (st.session_state.get("trainer_task_settings") != settings and not st.session_state.get("trainer_replay_mode"))):
        start_trainer_task()
    task = st.session_state["trainer_task"]

    attempts, correct, streak, by_topic, _ = get_trainer_stats()
    m1, m2, m3 = st.columns(3)
    m1.metric("Верных ответов", correct)
    m2.metric("Попыток", attempts)
    m3.metric("Текущая серия", streak)
    if attempts:
        st.progress(correct / attempts, text=f"Общая точность: {correct / attempts:.0%}")

    if st.session_state.get("trainer_adaptive", False):
        recommendation = st.session_state.get("trainer_adaptive_recommendation") or {}
        with st.container(border=True):
            st.markdown("**Персональный маршрут включён**")
            st.write(f"Сейчас тренируем: **{task['topic']} · {task.get('difficulty', 'Начальный')} уровень**")
            st.caption(recommendation.get("reason", "Подбор учитывает результаты предыдущих задач."))
            st.caption("Сложность меняется постепенно: после устойчиво хороших результатов повышается, при затруднениях снижается.")

    topic_to_guide = {
        "Пределы": "Предел", "Производные": "Производная",
        "Интегралы": "Интеграл", "Ряды Тейлора": "Ряд Тейлора",
        "Касательная": "Касательная и нормаль",
        "Исследование функции": "Исследование функции",
    }
    guide = LEARNING_GUIDES[topic_to_guide[task["topic"]]]
    hint_key = "trainer_hint_count"
    shown = st.session_state.get(hint_key, 0)

    with st.container(border=True):
        st.markdown(f"<div class='ms-eyebrow'>{task['topic']} · {task.get('difficulty', st.session_state.get('trainer_difficulty'))}</div>", unsafe_allow_html=True)
        st.subheader(task["title"])
        if task.get("prompt_math"):
            st.latex(task["prompt_math"])
        else:
            st.markdown(f"**{task['prompt']}**")
        st.caption("Учебная цель: " + guide["goal"])
        with st.expander("Подсказки по шагам", expanded=shown > 0):
            st.caption("Открывай подсказки по одной. Сначала попробуй разобраться самостоятельно.")
            for i in range(shown):
                st.markdown(f"**Шаг-подсказка {i + 1}.** {guide['hints'][i]}")
            h1, h2 = st.columns(2)
            with h1:
                if st.button("Открыть следующую подсказку", key="trainer_next_hint", disabled=shown >= 3, use_container_width=True):
                    st.session_state[hint_key] = min(shown + 1, 3)
                    st.rerun()
            with h2:
                if st.button("Скрыть подсказки", key="trainer_reset_hint", disabled=shown == 0, use_container_width=True):
                    st.session_state[hint_key] = 0
                    st.rerun()
            st.progress(shown / 3, text=f"Открыто подсказок: {shown} из 3")

        with st.expander("Проверка решения по шагам", expanded=False):
            st.caption("Заполни этапы решения по порядку. Приложение покажет, где впервые появилась ошибка, и даст подсказку без раскрытия ответа.")
            step_values = task.get("steps") or [{"label": "Промежуточный результат", "expected": task["expected"], "kind": task["kind"]}]
            step_key_prefix = f"trainer_step_{st.session_state.get('trainer_task_id')}"
            for i, step in enumerate(step_values):
                st.text_input(f"Шаг {i + 1}. {step['label']}", key=f"{step_key_prefix}_{i}",
                              placeholder="Введи результат этого шага")
            if st.button("Проверить ход решения", key="trainer_check_steps", use_container_width=True):
                checked = []
                first_error = None
                for i, step in enumerate(step_values):
                    raw_step = st.session_state.get(f"{step_key_prefix}_{i}", "").strip()
                    if not raw_step:
                        checked.append({"status": "empty", "message": "Шаг пока не заполнен"})
                        if first_error is None:
                            first_error = i
                        continue
                    try:
                        ok = trainer_expressions_equal(raw_step, step["expected"], step["kind"])
                        if ok:
                            checked.append({"status": "correct", "message": "Верно — этот этап выполнен правильно"})
                        else:
                            checked.append({"status": "incorrect", "message": "В этом шаге есть математическая ошибка"})
                            if first_error is None:
                                first_error = i
                    except ValueError as err:
                        checked.append({"status": "invalid", "message": str(err)})
                        if first_error is None:
                            first_error = i
                st.session_state["trainer_step_results"] = {"items": checked, "first_error": first_error,
                    "all_correct": all(item["status"] == "correct" for item in checked)}
            step_results = st.session_state.get("trainer_step_results")
            if step_results and len(step_results.get("items", [])) == len(step_values):
                for i, result in enumerate(step_results["items"]):
                    if result["status"] == "correct":
                        st.success(f"Шаг {i + 1}: {result['message']}")
                    elif result["status"] == "empty":
                        st.warning(f"Шаг {i + 1}: {result['message']}")
                    else:
                        st.error(f"Шаг {i + 1}: {result['message']}")
                first_error = step_results.get("first_error")
                if step_results.get("all_correct"):
                    st.success("Все промежуточные шаги верны. Теперь проверь итоговый ответ!")
                elif first_error is not None:
                    st.markdown(f"**Первое место, которое стоит перепроверить: шаг {first_error + 1}.**")
                    st.info(trainer_step_diagnostic(task, first_error))
                    st.caption("Подсказка указывает направление проверки, но не подставляет правильный ответ за тебя.")

        st.text_input(task["answer_label"], key="trainer_answer", disabled=st.session_state.get("trainer_submitted", False), placeholder="Например: 3*x**2 + 2")
        if not st.session_state.get("trainer_submitted", False):
            input_feedback = st.session_state.get("trainer_feedback")
            if input_feedback:
                st.error(input_feedback.get("message", "Проверь запись ответа."))
            st.button("Проверить ответ", type="primary", on_click=check_trainer_answer, use_container_width=True)
        else:
            feedback = st.session_state.get("trainer_feedback") or {}
            if feedback.get("correct"):
                st.success(feedback.get("message", "Верно!"))
            else:
                st.error(feedback.get("message", "Есть ошибка."))
            common_errors = {
                "Пределы": "Частая ошибка — подставлять значение, не проверив неопределённость, или забывать сравнить односторонние пределы.",
                "Производные": "Частая ошибка — забывать внутреннюю производную в сложной функции или неверно применять правило произведения.",
                "Интегралы": "Частая ошибка — терять постоянный множитель, забывать +C для неопределённого интеграла или менять порядок пределов.",
                "Ряды Тейлора": "Частая ошибка — забывать деление на факториал k! или путать точку разложения с переменной x.",
                "Касательная": "Частая ошибка — подставлять x₀ в исходную функцию вместо производной при поиске наклона.",
                "Исследование функции": "Частая ошибка — путать коэффициенты формулы вершины параболы или знак в x₀ = −b/(2a).",
            }
            with st.expander("Разбор решения и правильный ответ", expanded=True):
                st.write(task["solution"])
                st.markdown("**Проверь себя: типичная ошибка**")
                st.info(common_errors[task["topic"]])
                st.markdown("**Правильный ответ:**")
                st.latex(Ls(task["solution_math"]))
            st.button("Следующая задача", type="primary", on_click=start_trainer_task, use_container_width=True)

    wrong = get_latest_wrong_attempt()
    if wrong:
        with st.expander("Повторить задачу, в которой была ошибка"):
            st.write(f"Последняя неверная попытка · {wrong['topic']} · {wrong['difficulty']}")
            st.code(wrong["prompt"], language="text")
            st.button("Повторить эту задачу", key="trainer_replay_wrong", on_click=load_wrong_attempt, use_container_width=True)

    if by_topic:
        with st.expander("Мой прогресс по темам"):
            for row in by_topic:
                n = row["attempts"] or 0
                rate = (row["correct"] or 0) / n if n else 0
                st.write(f"**{row['topic']}** — {row['correct'] or 0}/{n} верно ({rate:.0%})")
                st.progress(rate)
    st.caption("Проверка шагов помогает найти первое затруднение; итоговая проверка отдельно оценивает весь ответ. Сравни разбор и попробуй повторить задачу самостоятельно.")


def render_history():
    st.header("История и статистика")
    st.caption("Здесь собраны проверенные попытки этого сеанса. Данные видны только вам и пропадают, когда вы закрываете или обновляете страницу. Чтобы сохранить прогресс, скачайте историю файлом (внизу страницы).")
    attempts, correct, streak, by_topic, history = get_trainer_stats()
    a, b, c = st.columns(3)
    a.metric("Всего попыток", attempts)
    b.metric("Верных ответов", correct)
    c.metric("Общая точность", f"{correct / attempts:.0%}" if attempts else "—")

    st.subheader("Результаты по темам")
    if not by_topic:
        st.info("Пока нет сохранённых попыток. Реши несколько задач в режиме «Тренажёр», и здесь появится статистика.")
    else:
        weak = []
        for row in by_topic:
            n = row["attempts"] or 0
            good = row["correct"] or 0
            rate = good / n if n else 0
            col1, col2 = st.columns([2, 5])
            col1.write(f"**{row['topic']}**")
            col2.progress(rate, text=f"{good}/{n} верно · {rate:.0%}")
            if n >= 3 and rate < 0.6:
                weak.append(row["topic"])
        if weak:
            st.warning("Стоит повторить: " + ", ".join(weak) + ". Попробуй пройти эти темы на начальном уровне, а затем постепенно повысить сложность.")
        else:
            st.success("Пока нет тем с устойчиво низкой точностью. Продолжай практиковаться и набирай больше попыток по каждой теме.")

    st.subheader("Персональные рекомендации")
    if not by_topic:
        st.info("После нескольких решённых задач здесь появятся рекомендации по темам.")
    else:
        performance = get_recent_topic_performance()
        recommendations = []
        for topic in TRAINER_TOPICS[1:]:
            recent = performance.get(topic, [])
            if not recent:
                recommendations.append((0.45, topic, "Тема ещё не тренировалась — стоит попробовать начальный уровень."))
                continue
            rate = sum(item["is_correct"] for item in recent) / len(recent)
            if len(recent) >= 3 and rate < 0.65:
                recommendations.append((1-rate, topic, f"Последние {len(recent)} попыток: точность {rate:.0%}. Рекомендуется повторить тему."))
            elif len(recent) >= 4 and rate >= 0.80:
                recommendations.append((0.1, topic, f"Уверенный результат: {rate:.0%}. Можно переходить к более сложным заданиям."))
        recommendations.sort(key=lambda item: item[0], reverse=True)
        for _, topic, message in recommendations[:4]:
            st.write(f"**{topic}.** {message}")
        if not recommendations:
            st.success("По последним ответам нет выраженных затруднений. Продолжай закреплять темы и пробуй более высокий уровень.")

    st.subheader("Последние попытки")
    if history:
        rows = []
        for item in history:
            try:
                date_label = datetime.fromisoformat(item["created_at"]).strftime("%d.%m.%Y %H:%M")
            except Exception:
                date_label = item["created_at"]
            rows.append({
                "Дата": date_label, "Тема": item["topic"], "Сложность": item["difficulty"],
                "Задача": item["prompt"], "Твой ответ": item["user_answer"],
                "Правильный ответ": item["expected_answer"], "Результат": "Верно" if item["is_correct"] else "Ошибка",
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.caption("История пока пуста.")

    with st.expander("Сохранить или загрузить историю"):
        st.caption("Файл остаётся у вас на устройстве. Загрузите его в следующий раз, чтобы продолжить с того же места.")
        st.download_button("Скачать историю (JSON)", data=export_history_json(),
                           file_name="math_solver_history.json", mime="application/json",
                           disabled=not attempts, use_container_width=True)
        uploaded = st.file_uploader("Загрузить сохранённую историю", type=["json"], key="history_upload")
        if uploaded is not None and st.button("Добавить загруженные попытки", key="history_import_go"):
            try:
                added = import_history_json(uploaded.getvalue())
                st.success(f"Добавлено попыток: {added}.")
                st.rerun()
            except (ValueError, UnicodeDecodeError) as err:
                st.error(str(err) if isinstance(err, ValueError) and "Math Solver" in str(err)
                         else "Не удалось прочитать файл. Нужен файл, скачанный из этого приложения.")

    with st.expander("Очистка истории"):
        st.warning("Это удалит все сохранённые попытки и статистику. Действие нельзя отменить.")
        confirm = st.checkbox("Я действительно хочу удалить всю историю", key="confirm_clear_history")
        if st.button("Удалить историю", type="secondary", disabled=not confirm):
            clear_trainer_history()
            st.session_state["confirm_clear_history"] = False
            st.success("История очищена.")
            st.rerun()


def inject_styles():
    """Визуальная система «Тетрадь»: тёплая бумага, терракотовый акцент, шрифты Lora и Inter."""
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Lora:ital,wght@0,500;0,600;0,700;1,500&display=swap');
      :root { --ms-bg:#FBF7EF; --ms-card:#FFFDF8; --ms-line:#E4DAC8; --ms-line2:#CFC3AE;
              --ms-ink:#2B2620; --ms-muted:#6B6155; --ms-accent:#B4532A; --ms-accent-soft:#F6E7DD; --ms-ok:#2F6B3A; }
      html, body, .stApp, [data-testid="stAppViewContainer"] { background: var(--ms-bg); color: var(--ms-ink);
        font-family: Inter, system-ui, -apple-system, "Segoe UI", sans-serif; }
      .stApp h1, .stApp h2, .stApp h3, .ms-brand, .ms-serif { font-family: Lora, Georgia, "Times New Roman", serif;
        color: var(--ms-ink); letter-spacing: -.01em; }
      .stApp h2 { font-size: clamp(1.9rem, 3.6vw, 2.5rem); line-height: 1.12; font-weight: 700; padding-top: .4rem; }
      .stApp h3 { font-weight: 600; }
      .block-container { max-width: 1040px; padding-top: 1.2rem; padding-bottom: 3rem; }
      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stSidebar"] { background: var(--ms-card); border-right: 1px solid var(--ms-line); }
      [data-testid="stCaptionContainer"], .stApp small { color: var(--ms-muted); }
      .ms-brand { font-size: 1.7rem; font-weight: 700; line-height: 1; margin: 0; }
      .ms-rule { border-bottom: 1px solid var(--ms-line); margin: .15rem 0 .9rem; }
      .ms-eyebrow { color: var(--ms-accent); font-size: .78rem; font-weight: 700; letter-spacing: .12em;
        text-transform: uppercase; margin-bottom: .35rem; }
      .ms-footer { color: var(--ms-muted); font-size: .78rem; text-align: center; padding-top: 1rem; }

      /* обычные радиокнопки (например, «Что будем исследовать?») */
      div[data-testid="stRadio"] > div { gap: .45rem; }
      div[data-testid="stRadio"] label { background: var(--ms-card); border: 1px solid var(--ms-line);
        border-radius: 8px; padding: .5rem .85rem; transition: all .15s ease; }
      div[data-testid="stRadio"] label:has(input:checked) { background: var(--ms-accent-soft); border-color: var(--ms-accent); }

      /* верхняя навигация: режимы как вкладки с подчёркиванием */
      div.st-key-work_mode div[role="radiogroup"] { gap: 1.7rem; flex-wrap: wrap; }
      div.st-key-work_mode div[role="radiogroup"] label { background: transparent; border: 0; border-radius: 0;
        border-bottom: 2px solid transparent; padding: .45rem 0; }
      div.st-key-work_mode div[role="radiogroup"] label > div:first-child { display: none; }
      div.st-key-work_mode div[role="radiogroup"] label p { color: var(--ms-muted); font-weight: 600; font-size: .98rem; }
      div.st-key-work_mode div[role="radiogroup"] label:has(input:checked) { background: transparent; border-bottom-color: var(--ms-accent); }
      div.st-key-work_mode div[role="radiogroup"] label:has(input:checked) p { color: var(--ms-ink); }

      /* темы как таблетки */
      div.st-key-topic_subtopic div[role="radiogroup"] { gap: .5rem; flex-wrap: wrap; }
      div.st-key-topic_subtopic div[role="radiogroup"] label { background: var(--ms-card); border: 1px solid var(--ms-line);
        border-radius: 999px; padding: .4rem 1rem; white-space: nowrap; }
      div.st-key-topic_subtopic div[role="radiogroup"] label > div:first-child { display: none; }
      div.st-key-topic_subtopic div[role="radiogroup"] label p { font-weight: 500; font-size: .93rem; }
      div.st-key-topic_subtopic div[role="radiogroup"] label:has(input:checked) { background: var(--ms-accent); border-color: var(--ms-accent); }
      div.st-key-topic_subtopic div[role="radiogroup"] label:has(input:checked) p { color: #fff; font-weight: 600; }

      /* карточки */
      div[data-testid="stVerticalBlockBorderWrapper"] { background: var(--ms-card); border-color: var(--ms-line) !important;
        border-radius: 6px !important; }
      div[data-testid="stExpander"] { background: var(--ms-card); border: 1px solid var(--ms-line); border-radius: 6px; }
      div[data-testid="stExpander"] summary p { font-weight: 600; }
      div[data-testid="stAlert"] { border-radius: 6px; }

      /* поля ввода и кнопки */
      div[data-testid="stWidgetLabel"] p { font-size: .84rem; font-weight: 600; color: var(--ms-muted); }
      div[data-testid="stTextInput"] input, div[data-testid="stNumberInput"] input, textarea { background: #fff;
        border-radius: 6px; font-size: 1rem; }
      div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"] { background: #fff;
        border-radius: 6px; }
      div[data-testid="stButton"] button, div[data-testid="stPopover"] button { border-radius: 6px; font-weight: 600;
        border-color: var(--ms-line2); }
      div[data-testid="stButton"] button[kind="primary"] { background: var(--ms-accent); border-color: var(--ms-accent);
        color: #fff; min-height: 3rem; font-weight: 700; box-shadow: none; }
      div[data-testid="stButton"] button[kind="primary"]:hover { background: #9A4423; border-color: #9A4423; }
      .katex-display { margin: .55em 0; }

    html, body, .stApp {
        max-width: 100%;
        overflow-x: hidden !important;
    }

    .block-container {
        box-sizing: border-box;
        width: 100%;
        max-width: 100%;
    }

      @media (max-width: 700px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .ms-brand { font-size: 1.4rem; }
        div.st-key-work_mode div[role="radiogroup"] { gap: 1rem; }
        div.st-key-topic_subtopic div[role="radiogroup"] {
    flex-wrap: wrap !important;
    overflow-x: visible !important;
    padding-bottom: .3rem;
}

div.st-key-topic_subtopic div[role="radiogroup"] label {
    white-space: normal !important;
}
    </style>
    """, unsafe_allow_html=True)


PLOT_COLORS = ["#B4532A", "#2F6B8A", "#4F7A3A", "#8A4F7D", "#C79A2B", "#6B6155"]


def style_figure(fig):
    """Единая палитра графиков в стиле «Тетрадь»."""
    fig.update_layout(colorway=PLOT_COLORS, paper_bgcolor="#FFFDF8", plot_bgcolor="#FFFDF8", dragmode="pan",
                      font={"family": "Inter, system-ui, sans-serif", "color": "#2B2620"})
    fig.update_xaxes(gridcolor="#EFE7D6", linecolor="#CFC3AE")
    fig.update_yaxes(gridcolor="#EFE7D6", linecolor="#CFC3AE")
    return fig


TOPIC_DESCRIPTIONS = {
    "Предел": "Исследуем поведение функции при приближении аргумента к точке или бесконечности.",
    "Производная": "Находим производные и разбираем правила дифференцирования.",
    "Интеграл": "Вычисляем первообразные, определённые и несобственные интегралы.",
    "Ряд Тейлора": "Приближаем функцию многочленом около выбранной точки.",
    "Касательная и нормаль": "Строим касательную и перпендикулярную ей нормаль в точке графика.",
    "Исследование функции": "Изучаем область определения, монотонность, экстремумы, выпуклость и асимптоты.",
}


def page_title(title, topic):
    st.header(title)
    st.caption(TOPIC_DESCRIPTIONS[topic])


def main():
    init_database()
    inject_styles()
    topic_options = ["Предел", "Производная", "Интеграл", "Ряд Тейлора", "Касательная и нормаль", "Исследование функции"]
    nav = st.columns([1, 2.6], vertical_alignment="center")
    with nav[0]:
        st.markdown('<div class="ms-brand">Math Solver</div>', unsafe_allow_html=True)
    with nav[1]:
        work_mode = st.radio(
            "Раздел приложения",
            ["Решить задачу", "Тренажёр", "История и статистика"],
            key="work_mode", horizontal=True, label_visibility="collapsed",
        )
    st.markdown('<div class="ms-rule"></div>', unsafe_allow_html=True)
    mode = None
    if work_mode == "Решить задачу":
        mode = st.radio("Математическая тема", topic_options, key="topic_subtopic",
                        horizontal=True, label_visibility="collapsed")
    elif work_mode == "Тренажёр":
        with st.container(border=True):
            st.markdown("<div class='ms-eyebrow'>Параметры тренажёра</div>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
            c1.selectbox("Тема задач", TRAINER_TOPICS, key="trainer_topic")
            c2.selectbox("Базовая сложность", TRAINER_DIFFICULTIES, key="trainer_difficulty")
            c3.checkbox("Адаптивный подбор задач", key="trainer_adaptive", value=False,
                        help="Приложение будет выбирать тему и сложность по твоим последним результатам. Базовая сложность останется отправной точкой.")

    with st.sidebar:
        st.markdown("### Настройки")
        with st.expander("Вычисления", expanded=False):
            st.slider("Лимит времени на задачу, с", 10, TIME_LIMIT_MAX, TIME_LIMIT_DEFAULT, step=5,
                      key="time_limit", help="Если вычисление дольше этого лимита, оно будет остановлено.")
        with st.expander("Как вводить формулы"):
            st.markdown(
                "- Степень: `x**2` или `x^2`; умножение можно опускать: `2x`, `3sin(x)`.\n"
                "- Функции: `sin`, `cos`, `tg`, `ctg`, `sqrt`, `exp`, `ln`, `log`, `abs`.\n"
                "- Константы: `pi`, `e`. Бесконечность: `oo`, `-oo`.\n"
                "- Русская «х» тоже распознаётся как переменная."
            )
        st.caption("Ответы дополнительно проверяются численно. Для сложных выражений сохраняйте критическое отношение и сверяйте результат вручную.")
        if not engine.is_protected():
            st.caption(":red[Защита от зависания вычислений недоступна на этом сервере: сложные задачи могут выполняться долго.]")


    if not st.session_state.get("engine_warm"):
        engine.warm_up()
        st.session_state["engine_warm"] = True

    if work_mode == "История и статистика":
        render_history()
        st.markdown('<div class="ms-footer">Math Solver 5.3 · Учебный математический помощник</div>', unsafe_allow_html=True)
        return
    if work_mode == "Тренажёр":
        render_trainer()
        st.markdown('<div class="ms-footer">Math Solver 5.3 · Учебный математический помощник</div>', unsafe_allow_html=True)
        return
    if mode == "Предел":
        page_title("Вычисление предела", "Предел")
        limit_kind = st.radio("Что будем исследовать?", ["Предел функции", "Предел последовательности"],
                              horizontal=True, key="limit_kind")
        if limit_kind == "Предел последовательности":
            with st.container(border=True):
                st.caption("Пример: (3*n+1)/(n+2). Найдём, к чему стремится общий член при n → ∞.")
                st.button("Вставить пример", key="example_sequence_limit",
                          on_click=set_example, args=({"seq_f": "(3*n+1)/(n+2)"},))
                raw = st.text_input("Общий член последовательности aₙ", "(3*n+1)/(n+2)", key="seq_f",
                                    placeholder="Например: (3*n+1)/(n+2)")
                try:
                    seq_expr, _ = parse_sequence_expr(raw)
                    st.caption("Предпросмотр последовательности")
                    st.latex(rf"a_n={L(seq_expr)}")
                except ValueError as err:
                    st.caption(f":red[{err}]")
                if st.button("Найти предел последовательности", type="primary", key="seq_go"):
                    remember("job_seq", (raw,))
            if "job_seq" in st.session_state:
                guarded(run_sequence_limit, *st.session_state["job_seq"])
        else:
            with st.container(border=True):
                st.caption("Пример: sin(x)/x при x → 0. Здесь используется первый замечательный предел.")
                st.button("Вставить пример", key="example_limit", on_click=set_example,
                          args=({"lim_f": "sin(x)/x", "lim_p": "0", "lim_d": "Обычный предел"},))
                raw = function_input("Функция f(x)", "sin(x)/x", "lim_f")
                c1, c2 = st.columns([1, 1])
                point_raw = c1.text_input("К чему стремится x", "0", key="lim_p", help="Например: 0, 2, oo или -oo")
                direction = c2.selectbox("Направление", ["Обычный предел", "Справа (+)", "Слева (-)"], key="lim_d")
                if st.button("Вычислить предел", type="primary", key="lim_go"):
                    remember("job_limit", (raw, point_raw, direction))
            if "job_limit" in st.session_state:
                guarded(run_limit, *st.session_state["job_limit"])

    elif mode == "Производная":
        page_title("Производная", "Производная")
        with st.container(border=True):
            st.caption("Пример: x**2*sin(x). В решении встретятся правило произведения и цепное правило.")
            st.button("Вставить пример", key="example_derivative", on_click=set_example,
                      args=({"der_f": "x**2*sin(x)", "der_n": 1},))
            raw = function_input("Функция f(x)", "x**2*sin(x)", "der_f")
            order = st.number_input("Порядок производной", min_value=1, max_value=10, value=1, step=1, key="der_n")
            if st.button("Найти производную", type="primary", key="der_go"):
                remember("job_der", (raw, int(order)))
        if "job_der" in st.session_state:
            guarded(run_derivative, *st.session_state["job_der"])

    elif mode == "Интеграл":
        page_title("Интеграл", "Интеграл")
        with st.container(border=True):
            st.caption("Пример: exp(-x). Для определённого интеграла можно взять границы от 0 до 1.")
            st.button("Вставить пример", key="example_integral", on_click=set_example,
                      args=({"int_f": "exp(-x)", "int_b": True, "int_a": "0", "int_c": "1"},))
            raw = function_input("Подынтегральная функция", "x**2", "int_f")
            bounded = st.checkbox("Определённый интеграл", key="int_b")
            a_raw, b_raw = "0", "1"
            if bounded:
                c1, c2 = st.columns(2)
                a_raw = c1.text_input("Нижний предел", "0", key="int_a")
                b_raw = c2.text_input("Верхний предел (можно oo)", "1", key="int_c")
            if st.button("Вычислить интеграл", type="primary", key="int_go"):
                remember("job_int", (raw, bounded, a_raw, b_raw))
        if "job_int" in st.session_state:
            guarded(run_integral, *st.session_state["job_int"])

    elif mode == "Ряд Тейлора":
        page_title("Разложение в ряд Тейлора", "Ряд Тейлора")
        with st.container(border=True):
            st.caption("Пример: sqrt(1+3*x) около нуля до пятого порядка.")
            st.button("Вставить пример", key="example_taylor", on_click=set_example,
                      args=({"tay_f": "sqrt(1+3*x)", "tay_p": "0", "tay_n": 5},))
            raw = function_input("Функция f(x)", "sqrt(1+3*x)", "tay_f")
            c1, c2 = st.columns(2)
            point_raw = c1.text_input("Точка разложения", "0", key="tay_p")
            degree = c2.number_input("Порядок разложения", min_value=1, max_value=12, value=5, step=1, key="tay_n")
            if st.button("Построить разложение", type="primary", key="tay_go"):
                remember("job_tay", (raw, point_raw, int(degree)))
        if "job_tay" in st.session_state:
            guarded(run_taylor, *st.session_state["job_tay"])

    elif mode == "Касательная и нормаль":
        page_title("Уравнения касательной и нормали", "Касательная и нормаль")
        with st.container(border=True):
            st.caption("Пример: sqrt(x**2+5) в точке x₀ = 2.")
            st.button("Вставить пример", key="example_tangent", on_click=set_example,
                      args=({"tan_f": "sqrt(x**2+5)", "tan_x": "2", "tan_w": 4.0},))
            raw = function_input("Функция f(x)", "sqrt(x**2+5)", "tan_f")
            c1, c2 = st.columns(2)
            x0_raw = c1.text_input("Абсцисса точки касания x₀", "2", key="tan_x")
            half = c2.slider("Ширина окна графика (±)", 1.0, 10.0, 4.0, key="tan_w")
            if st.button("Найти касательную и нормаль", type="primary", key="tan_go"):
                remember("job_tan", (raw, x0_raw, float(half)))
        if "job_tan" in st.session_state:
            guarded(run_tangent, *st.session_state["job_tan"])

    else:
        page_title("Полное исследование функции", "Исследование функции")
        with st.container(border=True):
            st.caption("Пример: x**2/(x**2-4). У функции есть две вертикальные асимптоты.")
            st.button("Вставить пример", key="example_study", on_click=set_example,
                      args=({"stu_f": "x**2/(x**2-4)", "stu_a": -6.0, "stu_b": 6.0},))
            raw = function_input("Функция f(x)", "x**2/(x**2-4)", "stu_f")
            c1, c2 = st.columns(2)
            xmin = c1.number_input("Левая граница графика", value=-6.0, key="stu_a")
            xmax = c2.number_input("Правая граница графика", value=6.0, key="stu_b")
            if st.button("Исследовать функцию", type="primary", key="stu_go"):
                remember("job_stu", (raw, float(xmin), float(xmax)))
        if "job_stu" in st.session_state:
            guarded(run_study, *st.session_state["job_stu"])

    st.markdown('<div class="ms-footer">Math Solver 5.3 · Учебный математический помощник</div>', unsafe_allow_html=True)


def run_derivative(raw, order):
    expr = parse_expr(raw)
    result = sp.diff(expr, x, order)
    with st.container(border=True):
        st.markdown("<div class='ms-eyebrow'>Результат</div>", unsafe_allow_html=True)
        st.subheader(f"Производная {order}-го порядка")
        st.latex(rf"f^{{({order})}}(x)={Ls(result)}")
        show_check(*run_check("check_derivative", expr, result, order, sample_points(get_domain(expr))))
    with st.expander("Показать пошаговое решение", expanded=False):
        show_math("Исходная функция", expr)
        if order == 1:
            data = fetch_methods("derivative_methods", expr)
            if data is not None:
                learning_note("производная", "Производная показывает мгновенную скорость изменения функции; геометрически это наклон касательной к графику.", r"f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}")
                render_methods(data)
            else:
                explain_derivative(expr)
        else:
            st.write(f"Производная {order}-го порядка получается последовательным дифференцированием. На каждом шаге результат предыдущего шага становится новой функцией, которую дифференцируем ещё раз.")
            st.caption("Например, вторая производная описывает изменение самой производной и помогает исследовать выпуклость графика.")
            current = expr
            for i in range(1, order + 1):
                current = sp.diff(current, x)
                show_math(f"Производная {i}-го порядка", current)


if __name__ == "__main__":
    main()
