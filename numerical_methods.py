"""
numerical_methods.py
Implements Bisection, Newton-Raphson, Secant, and Fixed-Point iterative methods.
Each method returns: root, iterations, error, convergence status, and history.
"""

import numpy as np


def bisection(f, a, b, tol=1e-6, max_iter=100):
    """
    Bisection Method: Guaranteed convergence on [a,b] if f(a)*f(b) < 0.
    Convergence: Linear (slow but robust).
    """
    history = []
    if f(a) * f(b) >= 0:
        return {"root": None, "iterations": 0, "error": None,
                "converged": False, "history": history,
                "method": "Bisection", "fail_reason": "f(a)*f(b) >= 0"}

    for i in range(max_iter):
        c = (a + b) / 2.0
        err = abs(b - a) / 2.0
        history.append({"iter": i + 1, "x": c, "fx": f(c), "error": err})

        if abs(f(c)) < tol or err < tol:
            return {"root": c, "iterations": i + 1, "error": err,
                    "converged": True, "history": history, "method": "Bisection"}

        if f(a) * f(c) < 0:
            b = c
        else:
            a = c

    return {"root": (a + b) / 2, "iterations": max_iter, "error": abs(b - a) / 2,
            "converged": False, "history": history, "method": "Bisection"}


def newton_raphson(f, df, x0, tol=1e-6, max_iter=100):
    """
    Newton-Raphson Method: Requires derivative f'(x).
    Convergence: Quadratic (very fast near root).
    """
    history = []
    x = x0

    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)

        if abs(dfx) < 1e-12:
            return {"root": x, "iterations": i + 1, "error": abs(fx),
                    "converged": False, "history": history, "method": "Newton-Raphson",
                    "fail_reason": "Derivative near zero"}

        x_new = x - fx / dfx
        err = abs(x_new - x)
        history.append({"iter": i + 1, "x": x_new, "fx": f(x_new), "error": err})

        if err < tol:
            return {"root": x_new, "iterations": i + 1, "error": err,
                    "converged": True, "history": history, "method": "Newton-Raphson"}
        x = x_new

    return {"root": x, "iterations": max_iter, "error": abs(f(x)),
            "converged": False, "history": history, "method": "Newton-Raphson"}


def secant(f, x0, x1, tol=1e-6, max_iter=100):
    """
    Secant Method: Approximates derivative using two previous points.
    Convergence: Superlinear (~1.618). No derivative needed.
    """
    history = []

    for i in range(max_iter):
        fx0, fx1 = f(x0), f(x1)

        if abs(fx1 - fx0) < 1e-12:
            return {"root": x1, "iterations": i + 1, "error": abs(fx1),
                    "converged": False, "history": history, "method": "Secant",
                    "fail_reason": "Division by near-zero"}

        x2 = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        err = abs(x2 - x1)
        history.append({"iter": i + 1, "x": x2, "fx": f(x2), "error": err})

        if err < tol:
            return {"root": x2, "iterations": i + 1, "error": err,
                    "converged": True, "history": history, "method": "Secant"}
        x0, x1 = x1, x2

    return {"root": x1, "iterations": max_iter, "error": abs(f(x1)),
            "converged": False, "history": history, "method": "Secant"}


def fixed_point(g, x0, tol=1e-6, max_iter=100):
    """
    Fixed-Point Iteration: Rewrites f(x)=0 as x = g(x).
    Convergence: Linear. Only works if |g'(x)| < 1 near root.
    """
    history = []
    x = x0

    for i in range(max_iter):
        x_new = g(x)
        err = abs(x_new - x)
        history.append({"iter": i + 1, "x": x_new, "fx": x_new - x, "error": err})

        if err < tol:
            return {"root": x_new, "iterations": i + 1, "error": err,
                    "converged": True, "history": history, "method": "Fixed-Point"}

        if abs(x_new) > 1e10:
            return {"root": None, "iterations": i + 1, "error": err,
                    "converged": False, "history": history, "method": "Fixed-Point",
                    "fail_reason": "Diverging"}
        x = x_new

    return {"root": x, "iterations": max_iter, "error": abs(x - x0),
            "converged": False, "history": history, "method": "Fixed-Point"}
