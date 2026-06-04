"""
function_parser.py
Safely parses user-entered function strings into callable Python functions.
Extracts features for ML prediction.
Detects function type via heuristics.
"""

import numpy as np
import re

SAFE_NAMESPACE = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "exp": np.exp, "log": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs, "pi": np.pi, "e": np.e,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "__builtins__": {}
}


def parse_function(expr: str):
    """
    Convert a string expression to a callable f(x).
    Returns (f, error_message).
    Supports: sin, cos, exp, log, sqrt, etc.
    """
    expr = expr.strip()
    # Replace ^ with ** for Python exponentiation
    expr = expr.replace("^", "**")
    # Replace common patterns
    expr = re.sub(r'(\d)(x)', r'\1*\2', expr)   # 2x -> 2*x
    expr = re.sub(r'(x)(\d)', r'\1**\2', expr)   # x2 -> x**2 (catches x2 but not x^2)

    try:
        code = compile(expr, "<string>", "eval")
        # Validate — try a test evaluation
        ns = dict(SAFE_NAMESPACE)
        ns["x"] = 1.0
        eval(code, ns)

        def f(x):
            ns = dict(SAFE_NAMESPACE)
            ns["x"] = float(x)
            return float(eval(code, ns))

        return f, None
    except Exception as e:
        return None, str(e)


def numerical_derivative(f, x, h=1e-7):
    """Central difference approximation of f'(x)."""
    return (f(x + h) - f(x - h)) / (2 * h)


def build_df(f):
    """Build a numerical derivative function."""
    def df(x):
        return numerical_derivative(f, x)
    return df


def build_g(f, x0):
    """
    Build a simple fixed-point iteration g(x) = x - alpha*f(x).
    alpha is chosen to satisfy |g'(x0)| < 1.
    """
    # Pick alpha as a small step to ensure convergence
    dfx0 = numerical_derivative(f, x0)
    alpha = 0.1 / (abs(dfx0) + 1e-10)
    alpha = min(alpha, 1.0)

    def g(x):
        return x - alpha * f(x)
    return g


def detect_func_type(expr: str) -> int:
    """
    Heuristically classify function type.
    0=Polynomial, 1=Exponential, 2=Trigonometric, 3=Mixed
    """
    expr_lower = expr.lower()
    has_trig = any(kw in expr_lower for kw in ["sin", "cos", "tan"])
    has_exp = any(kw in expr_lower for kw in ["exp", "e**", "e^", "2**x", "2^x"])
    has_log = "log" in expr_lower
    has_poly = bool(re.search(r'x\*\*\d|x\^d|\d\*x', expr_lower))

    # Mixed: more than one category
    count = sum([has_trig, has_exp or has_log, has_poly])
    if count > 1:
        return 3
    if has_trig:
        return 2
    if has_exp or has_log:
        return 1
    return 0  # Default: polynomial


def extract_features_from_input(f, x0, a=None, b=None, expr=""):
    """
    Extract the 6 ML features from user input.
    """
    try:
        abs_fx0 = abs(f(x0))
    except Exception:
        abs_fx0 = 999.0

    # Interval validity
    interval_valid = 0
    if a is not None and b is not None:
        try:
            interval_valid = 1 if f(a) * f(b) < 0 else 0
        except Exception:
            interval_valid = 0

    # Secant ratio
    x1 = x0 + 0.5
    try:
        fx0 = f(x0)
        fx1 = f(x1)
        fx0_fx1_ratio = abs(fx0 / (fx1 + 1e-12))
    except Exception:
        fx0_fx1_ratio = 1.0

    log_abs_fx0 = np.log1p(abs_fx0)
    func_type = detect_func_type(expr)

    return {
        "func_type": func_type,
        "has_derivative": 1,  # We always provide numerical derivative
        "abs_fx0": abs_fx0,
        "interval_valid": interval_valid,
        "fx0_fx1_ratio": fx0_fx1_ratio,
        "log_abs_fx0": log_abs_fx0,
    }
