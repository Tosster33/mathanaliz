# -*- coding: utf-8 -*-
"""Движок Math Solver: вычисления с жёстким таймаутом и пошаговое интегрирование.

Модуль не зависит от Streamlit. Тяжёлые операции SymPy выполняются в отдельном
рабочем процессе: если вычисление не укладывается в лимит, процесс убивается,
а приложение остаётся живым.
"""
import itertools
import multiprocessing as mp
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeout
from concurrent.futures.process import BrokenProcessPool

import sympy as sp
from sympy.calculus.util import continuous_domain
from sympy.integrals import manualintegrate as mi

x = sp.Symbol("x", real=True)
y = sp.Symbol("y", real=True)


class ComputationTimeout(BaseException):
    """Вычисление не уложилось в лимит. Наследуется от BaseException, чтобы его
    не проглатывали общие `except Exception`."""


# ------------------------------------------------------------
# Пошаговое интегрирование (разбор дерева правил SymPy)
# ------------------------------------------------------------
def tex(e):
    """LaTeX в русской записи: ln вместо log, arctan вместо atan."""
    return sp.latex(e, ln_notation=True, inv_trig_style="full")


NAMES = ["u", "w", "t", "s", "r"]


def _disp(e, dmap):
    """Служебные переменные подстановки (_u) показываем как u, w, t…"""
    try:
        rep = {}
        for s in e.free_symbols:
            if s in dmap:
                rep[s] = dmap[s]
            elif s.name.startswith("_"):
                rep[s] = sp.Symbol("u")
        return e.xreplace(rep) if rep else e
    except Exception:
        return e


def _vn(v, dmap):
    return tex(_disp(v, dmap))


def _I(f, v, dmap):
    return rf"\int {tex(_disp(f, dmap))}\,d{_vn(v, dmap)}"


ATOMIC_TITLES = {
    "ConstantRule": "Интеграл от константы",
    "PowerRule": "Степенная функция: ∫ xⁿ dx = xⁿ⁺¹/(n+1)",
    "ExpRule": "Показательная функция",
    "SinRule": "∫ sin x dx = −cos x",
    "CosRule": "∫ cos x dx = sin x",
    "SinhRule": "∫ sh x dx = ch x",
    "CoshRule": "∫ ch x dx = sh x",
    "ArctanRule": "Табличный интеграл (арктангенс)",
    "ArcsinRule": "Табличный интеграл (арксинус)",
    "Sec2Rule": "∫ dx/cos²x = tg x",
    "Csc2Rule": "∫ dx/sin²x = −ctg x",
    "SecTanRule": "∫ sec x·tg x dx = sec x",
    "CscCotRule": "∫ csc x·ctg x dx = −csc x",
}


def _best_alternative(alternatives, dmap, level, depth):
    """Из равноправных способов решения берём тот, у которого меньше шагов."""
    best = None
    for alt in alternatives:
        try:
            if alt.contains_dont_know():
                continue
            tmp = []
            _walk(alt, tmp, dmap, level, depth)
        except Exception:
            continue
        if best is None or len(tmp) < len(best):
            best = tmp
    return best


def _walk(rule, steps, dmap=None, level=0, depth=0):
    dmap = dmap or {}
    if depth > 9:
        return
    name = type(rule).__name__
    f, v = rule.integrand, rule.variable
    I = lambda g, var=None, m=None: _I(g, var if var is not None else v, dmap if m is None else m)  # noqa: E731
    if name == "ConstantTimesRule":
        steps.append(("Выносим постоянный множитель за знак интеграла",
                      [rf"{I(f)}={tex(_disp(rule.constant, dmap))}\cdot{I(rule.other)}"]))
        _walk(rule.substep, steps, dmap, level, depth + 1)
    elif name == "AddRule":
        parts = " + ".join(I(sub.integrand) for sub in rule.substeps)
        steps.append(("Интеграл суммы равен сумме интегралов", [rf"{I(f)}={parts}"]))
        for sub in rule.substeps:
            _walk(sub, steps, dmap, level, depth + 1)
    elif name == "URule":
        ufunc = rule.u_func
        f0 = f.subs(rule.u_var, ufunc) if f.has(rule.u_var) else f
        new_name = sp.Symbol(NAMES[min(level, len(NAMES) - 1)])
        inner = dict(dmap)
        inner[rule.u_var] = new_name
        du = sp.simplify(sp.diff(_disp(ufunc, dmap), v if v not in dmap else dmap[v]))
        steps.append(("Замена переменной", [
            rf"{tex(new_name)}={tex(_disp(ufunc, dmap))},\qquad d{tex(new_name)}={tex(du)}\,d{_vn(v, dmap)}",
            rf"{I(f0)}={_I(rule.substep.integrand, rule.u_var, inner)}",
        ]))
        _walk(rule.substep, steps, inner, level + 1, depth + 1)
        steps.append(("Возвращаемся к исходной переменной", [
            rf"{tex(new_name)}={tex(_disp(ufunc, dmap))}\ \Rightarrow\ {I(f0)}={tex(_disp(rule.eval(), dmap))}"]))
    elif name == "PartsRule":
        u, dv = rule.u, rule.dv
        du = sp.simplify(sp.diff(u, v))
        try:
            vv = rule.v_step.eval()
        except Exception:
            vv = sp.integrate(dv, v)
        vv = sp.simplify(vv)
        steps.append(("Интегрирование по частям", [
            r"\int U\,dV=UV-\int V\,dU",
            rf"U={tex(_disp(u, dmap))},\quad dV={tex(_disp(dv, dmap))}\,d{_vn(v, dmap)}",
            rf"dU={tex(_disp(du, dmap))}\,d{_vn(v, dmap)},\quad V={tex(_disp(vv, dmap))}",
            rf"{I(f)}={tex(_disp(sp.simplify(u * vv), dmap))}-{I(rule.second_step.integrand)}",
        ]))
        _walk(rule.second_step, steps, dmap, level, depth + 1)
    elif name == "CyclicPartsRule":
        lines = [r"\text{Дважды применяем интегрирование по частям:}"]
        for pr in rule.parts_rules:
            lines.append(rf"U={tex(_disp(pr.u, dmap))},\quad dV={tex(_disp(pr.dv, dmap))}\,d{_vn(v, dmap)}")
        lines.append(r"\text{Исходный интеграл появляется в правой части. Решаем уравнение относительно него:}")
        lines.append(rf"{I(f)}={tex(_disp(rule.eval(), dmap))}")
        steps.append(("Циклическое интегрирование по частям", lines))
    elif name == "RewriteRule":
        steps.append(("Преобразуем подынтегральное выражение", [rf"{I(f)}={I(rule.rewritten)}"]))
        _walk(rule.substep, steps, dmap, level, depth + 1)
    elif name == "AlternativeRule":
        best = _best_alternative(rule.alternatives, dmap, level, depth)
        if best is None:
            _walk(rule.alternatives[0], steps, dmap, level, depth)
        else:
            steps.extend(best)
    elif name == "TrigSubstitutionRule":
        steps.append(("Тригонометрическая подстановка", [
            rf"{_vn(v, dmap)}={tex(_disp(rule.func, dmap))}",
            rf"{I(f)}={I(rule.rewritten, rule.theta)}",
        ]))
        _walk(rule.substep, steps, dmap, level, depth + 1)
        steps.append(("Возвращаемся к исходной переменной", [rf"{I(f)}={tex(_disp(rule.eval(), dmap))}"]))
    elif name == "ReciprocalRule":
        steps.append(("∫ du/u = ln|u|", [rf"{I(f)}=\ln\left|{tex(_disp(rule.base, dmap))}\right|"]))
    elif name == "DontKnowRule":
        steps.append(("Дальше разложить не удалось", [I(f)]))
    elif hasattr(rule, "substep"):
        steps.append(("Преобразование", [I(f)]))
        _walk(rule.substep, steps, dmap, level, depth + 1)
    else:
        try:
            result = tex(_disp(sp.simplify(rule.eval()), dmap))
        except Exception:
            result = r"\ldots"
        steps.append((ATOMIC_TITLES.get(name, "Табличный интеграл"), [rf"{I(f)}={result}"]))


def integration_steps(expr):
    """Возвращает {"ok": bool, "steps": [(заголовок, [latex])], "answer": выражение | None}."""
    rule = mi.integral_steps(expr, x)
    ok = not rule.contains_dont_know()
    steps = []
    _walk(rule, steps)
    answer = None
    if ok:
        try:
            answer = rule.eval()
        except Exception:
            ok = False
    return {"ok": ok, "steps": steps, "answer": answer}


# ------------------------------------------------------------
# Рабочий процесс с таймаутом
# ------------------------------------------------------------
def _sleep(seconds):  # используется только в тестах таймаута
    time.sleep(seconds)
    return "done"


def _ping():
    return "pong"


def _ops():
    import checks
    import limit_steps
    ops = {
        "integrate": sp.integrate, "limit": sp.limit, "series": sp.series,
        "solveset": sp.solveset, "simplify": sp.simplify,
        "continuous_domain": continuous_domain, "integration_steps": integration_steps,
        "_sleep": _sleep, "_ping": _ping,
    }
    ops["limit_solution"] = limit_steps.limit_solution
    ops["limit_methods"] = limit_steps.limit_methods
    import methods_derivative
    ops["derivative_methods"] = methods_derivative.derivative_methods
    import methods_integral
    ops["integral_methods"] = methods_integral.integral_methods
    import methods_taylor
    ops["taylor_methods"] = methods_taylor.taylor_methods
    ops.update(checks.OPS)
    return ops


def _dispatch(op, args, kwargs):
    return _ops()[op](*args, **kwargs)


def _init_worker():
    import sympy  # noqa: F401  (прогрев импортов)
    import checks  # noqa: F401


# Несколько независимых рабочих процессов: зависшая задача одного пользователя
# убивает только свой процесс и не останавливает остальных.
N_WORKERS = max(1, int(os.environ.get("MATHSOLVER_WORKERS", "2")))
_pool_broken = False
_local = threading.local()
_round_robin = itertools.count()


class _Slot:
    def __init__(self):
        self.lock = threading.Lock()
        self.executor = None

    def get(self):
        if self.executor is None:
            extra = {"max_tasks_per_child": 200} if sys.version_info >= (3, 11) else {}
            self.executor = ProcessPoolExecutor(
                max_workers=1, mp_context=mp.get_context("spawn"),
                initializer=_init_worker, **extra)
        return self.executor

    def kill(self):
        ex, self.executor = self.executor, None
        if ex is None:
            return
        try:
            for proc in list(getattr(ex, "_processes", {}).values()):
                proc.terminate()
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


_slots = [_Slot() for _ in range(N_WORKERS)]


def _acquire_slot(limit):
    """Берёт свободный рабочий процесс; ждёт не дольше limit секунд."""
    end = time.monotonic() + limit
    start = next(_round_robin)
    while True:
        for i in range(len(_slots)):
            slot = _slots[(start + i) % len(_slots)]
            if slot.lock.acquire(blocking=False):
                return slot
        if time.monotonic() >= end:
            raise ComputationTimeout()
        time.sleep(0.02)


def start_budget(seconds):
    """Начинает отсчёт времени для текущей задачи (в текущем потоке)."""
    _local.limit = float(seconds)
    _local.deadline = time.monotonic() + float(seconds)


def current_limit():
    return getattr(_local, "limit", 30.0)


def remaining():
    return getattr(_local, "deadline", time.monotonic() + 30.0) - time.monotonic()


def heavy(op, *args, timeout=None, own_budget=False, **kwargs):
    """Выполняет операцию в рабочем процессе. Если время вышло — ComputationTimeout.

    own_budget=True: не учитывать общий бюджет задачи (для необязательных проверок)."""
    global _pool_broken
    limit = timeout if own_budget and timeout else (
        remaining() if timeout is None else min(timeout, remaining()))
    if limit <= 0:
        raise ComputationTimeout()
    if _pool_broken:
        return _dispatch(op, args, kwargs)
    started = time.monotonic()
    slot = _acquire_slot(limit)
    try:
        for attempt in range(2):
            left = limit - (time.monotonic() - started)
            if left <= 0:
                raise ComputationTimeout()
            try:
                future = slot.get().submit(_dispatch, op, args, kwargs)
            except Exception:
                _pool_broken = True
                return _dispatch(op, args, kwargs)
            try:
                return future.result(timeout=left)
            except FuturesTimeout:
                slot.kill()
                raise ComputationTimeout()
            except BrokenProcessPool:
                slot.kill()
                if attempt == 1:
                    _pool_broken = True
                    return _dispatch(op, args, kwargs)
    finally:
        slot.lock.release()


def is_protected():
    """False, если рабочие процессы запустить не удалось и вычисления идут без жёсткого таймаута."""
    return not _pool_broken


def warm_up():
    """Запускает рабочие процессы заранее, чтобы первая задача не ждала."""
    def _go():
        try:
            heavy("_ping", timeout=60, own_budget=True)
        except BaseException:
            pass
    for _ in range(N_WORKERS):
        threading.Thread(target=_go, daemon=True).start()
