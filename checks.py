# -*- coding: utf-8 -*-
"""Численная проверка ответов (mpmath). Не зависит от Streamlit.

Каждая проверка возвращает пару (статус, сообщение):
статус "ok" — ответ подтверждён, "bad" — найдено расхождение, "skip" — проверить не удалось.
"""
import mpmath as mp
import sympy as sp

x = sp.Symbol("x", real=True)
SAMPLES = [0.37, 1.31, -0.71, 2.53, 0.83, -1.9, 3.7, -3.3, 0.12, 5.1, -0.4, 1.9]


def _num(expr):
    return sp.lambdify(x, expr, "mpmath")


def _real(v):
    try:
        v = mp.mpmathify(v)
    except Exception:
        return None
    if isinstance(v, mp.mpc):
        if abs(v.imag) > mp.mpf(10) ** -15 * (1 + abs(v.real)):
            return None
        v = v.real
    return v if mp.isfinite(v) else None


def _close(a, b, rel=1e-7):
    return abs(a - b) <= rel * (1 + max(abs(a), abs(b)))


def _mpf(v):
    v = sp.sympify(v)
    if v == sp.oo:
        return mp.inf
    if v == -sp.oo:
        return -mp.inf
    return mp.mpf(str(sp.N(v, 40)))


def _verdict(good, bad, what):
    if bad:
        return ("bad", f"Численная проверка нашла расхождение ({bad} из {good + bad} точек). "
                       "Проверьте результат вручную.")
    if good >= 2:
        return ("ok", f"Численная проверка пройдена: {what} ({good} точек).")
    return ("skip", "Численно проверить не удалось: мало подходящих точек.")


def _compare_derivative(func, target, order, pts, what):
    f, g = _num(func), _num(target)
    good = bad = 0
    with mp.workdps(40):
        for s in pts:
            s = mp.mpf(s)
            try:
                numeric = _real(mp.diff(f, s, order))
                exact = _real(g(s))
            except Exception:
                continue
            if numeric is None or exact is None:
                continue
            if _close(numeric, exact):
                good += 1
            else:
                bad += 1
    return _verdict(good, bad, what)


def check_derivative(expr, result, order, pts):
    return _compare_derivative(expr, result, order, pts, "производная совпала с численным дифференцированием")


def check_antiderivative(F, expr, pts):
    return _compare_derivative(F, expr, 1, pts, "F′(x) совпала с подынтегральной функцией")


def check_definite(expr, lo, hi, sign, interior, result):
    f = _num(expr)
    try:
        target = _real(mp.mpf(str(sp.N(result, 30))))
        if target is None:
            return ("skip", "Численно проверить не удалось.")
        points = [_mpf(lo)] + [_mpf(p) for p in interior] + [_mpf(hi)]
        with mp.workdps(25):
            value = _real(sign * mp.quad(lambda t: f(t), points, maxdegree=8))
    except Exception:
        return ("skip", "Численно проверить не удалось.")
    if value is None:
        return ("skip", "Численно проверить не удалось.")
    if _close(value, target, 1e-6):
        return ("ok", f"Численная проверка пройдена: квадратура даёт {mp.nstr(value, 10)}.")
    return ("bad", f"Численное интегрирование даёт {mp.nstr(value, 10)}, что отличается от ответа. "
                   "Проверьте результат вручную.")


def check_limit(expr, p, side, claimed):
    f = _num(expr)
    claimed = sp.sympify(claimed)
    if isinstance(claimed, sp.AccumBounds) or claimed.has(sp.Limit, sp.nan, sp.zoo):
        return ("skip", "Численно проверить не удалось.")
    try:
        with mp.workdps(80):
            if p in (sp.oo, -sp.oo):
                sgn = 1 if p == sp.oo else -1
                pts = [sgn * mp.mpf(10) ** k for k in (8, 16)]
            else:
                p0 = _mpf(p)
                sg = 1 if side == "+" else -1
                pts = [p0 + sg * mp.mpf(10) ** (-k) for k in (8, 16)]
            vals = [_real(f(t)) for t in pts]
            if any(v is None for v in vals):
                return ("skip", "Численно проверить не удалось.")
            if claimed in (sp.oo, -sp.oo):
                s = 1 if claimed == sp.oo else -1
                ok = all(v * s > 10 ** 4 for v in vals) and abs(vals[1]) >= abs(vals[0])
                return (("ok", "Численная проверка пройдена: значения уходят в бесконечность нужного знака.")
                        if ok else ("bad", "Значения функции рядом с точкой не уходят в бесконечность. "
                                           "Проверьте результат вручную."))
            L = _mpf(claimed)
            e1, e2 = abs(vals[0] - L), abs(vals[1] - L)
            if e2 <= max(e1, mp.mpf(10) ** -30) and e2 < mp.mpf("1e-3") * (1 + abs(L)):
                return ("ok", "Численная проверка пройдена: значения функции рядом с точкой приближаются к ответу.")
            if e2 < e1 * 0.9:
                return ("skip", "Предел сходится медленно, численная проверка неубедительна.")
            return ("bad", "Значения функции рядом с точкой не приближаются к ответу. Проверьте результат вручную.")
    except Exception:
        return ("skip", "Численно проверить не удалось.")


def check_taylor(expr, poly, a, n):
    f, P = _num(expr), _num(poly)
    good = bad = 0
    try:
        with mp.workdps(80):
            a0 = _mpf(a)
            for sg in (1, -1):
                errs = []
                for h in (mp.mpf("0.02"), mp.mpf("0.01")):
                    t = a0 + sg * h
                    fv, pv = _real(f(t)), _real(P(t))
                    if fv is None or pv is None:
                        break
                    errs.append(abs(fv - pv))
                if len(errs) < 2:
                    continue
                if errs[0] < mp.mpf(10) ** -50:
                    good += 1
                    continue
                ratio = errs[0] / errs[1] if errs[1] != 0 else mp.inf
                if ratio >= 2 ** (n + 1) * 0.75:
                    good += 1
                else:
                    bad += 1
    except Exception:
        return ("skip", "Численно проверить не удалось.")
    if bad:
        return ("bad", "Погрешность многочлена убывает медленнее ожидаемого порядка. Проверьте результат вручную.")
    if good:
        return ("ok", f"Численная проверка пройдена: ошибка приближения убывает как (x−a)^{n + 1}.")
    return ("skip", "Численно проверить не удалось.")


def check_tangent(expr, x0, slope):
    f = _num(expr)
    try:
        with mp.workdps(40):
            numeric = _real(mp.diff(f, _mpf(x0)))
            exact = _mpf(slope)
    except Exception:
        return ("skip", "Численно проверить не удалось.")
    if numeric is None:
        return ("skip", "Численно проверить не удалось.")
    if _close(numeric, exact):
        return ("ok", "Численная проверка пройдена: наклон совпал с разностной оценкой производной.")
    return ("bad", "Наклон отличается от численной оценки производной. Проверьте результат вручную.")


def check_points(expr, zeros, maxima, minima):
    f = _num(expr)
    ok_parts, bad_parts = [], []
    try:
        with mp.workdps(40):
            if zeros:
                vals = [_real(f(mp.mpf(z))) for z in zeros]
                vals = [(v, z) for v, z in zip(vals, zeros) if v is not None]
                if vals:
                    if all(abs(v) < 1e-5 * (1 + abs(z)) for v, z in vals):
                        ok_parts.append(f"нули ({len(vals)})")
                    else:
                        bad_parts.append("нули")
            for kind, points in (("максимумы", maxima), ("минимумы", minima)):
                checked = good = 0
                for p in points:
                    p = mp.mpf(p)
                    h = mp.mpf("1e-4") * (1 + abs(p))
                    fp, fl_, fr = _real(f(p)), _real(f(p - h)), _real(f(p + h))
                    if None in (fp, fl_, fr):
                        continue
                    checked += 1
                    eps = mp.mpf("1e-12")
                    if (kind == "максимумы" and fp >= fl_ - eps and fp >= fr - eps) or \
                       (kind == "минимумы" and fp <= fl_ + eps and fp <= fr + eps):
                        good += 1
                if checked:
                    (ok_parts if good == checked else bad_parts).append(f"{kind} ({checked})")
    except Exception:
        return ("skip", "Численно проверить не удалось.")
    if bad_parts:
        return ("bad", "Численная проверка не подтвердила: " + ", ".join(bad_parts) + ".")
    if ok_parts:
        return ("ok", "Численная проверка пройдена: " + ", ".join(ok_parts) + ".")
    return ("skip", "Численно проверять нечего.")


OPS = {
    "check_derivative": check_derivative,
    "check_antiderivative": check_antiderivative,
    "check_definite": check_definite,
    "check_limit": check_limit,
    "check_taylor": check_taylor,
    "check_tangent": check_tangent,
    "check_points": check_points,
}
