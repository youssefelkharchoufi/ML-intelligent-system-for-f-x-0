"""
dataset_generator.py
Generates a synthetic dataset of diverse nonlinear functions,
applies all iterative methods, and labels each case with the best method.
"""

import numpy as np
import pandas as pd
from numerical_methods import bisection, newton_raphson, secant, fixed_point


# ─────────────────────────────────────────────
# FUNCTION LIBRARY
# Each entry: (f, df, g, a, b, x0, x1, type_code, name)
# type_code: 0=Polynomial, 1=Exponential, 2=Trigonometric, 3=Mixed
# ─────────────────────────────────────────────
FUNCTION_LIBRARY = [
    # POLYNOMIAL
    {
        "name": "x^3 - x - 2",
        "f": lambda x: x**3 - x - 2,
        "df": lambda x: 3*x**2 - 1,
        "g": lambda x: (x + 2)**(1/3),
        "a": 1.0, "b": 2.0, "x0": 1.5, "x1": 1.8,
        "type_code": 0, "has_derivative": 1
    },
    {
        "name": "x^2 - 4",
        "f": lambda x: x**2 - 4,
        "df": lambda x: 2*x,
        "g": lambda x: 4/x,
        "a": 1.0, "b": 3.0, "x0": 2.5, "x1": 3.0,
        "type_code": 0, "has_derivative": 1
    },
    {
        "name": "x^4 - 3x + 1",
        "f": lambda x: x**4 - 3*x + 1,
        "df": lambda x: 4*x**3 - 3,
        "g": lambda x: (3*x - 1)**(1/4) if (3*x - 1) >= 0 else x,
        "a": 1.0, "b": 2.0, "x0": 1.2, "x1": 1.5,
        "type_code": 0, "has_derivative": 1
    },
    {
        "name": "x^3 - 2x^2 - 5",
        "f": lambda x: x**3 - 2*x**2 - 5,
        "df": lambda x: 3*x**2 - 4*x,
        "g": lambda x: (2*x**2 + 5)**(1/3),
        "a": 2.0, "b": 4.0, "x0": 3.0, "x1": 3.5,
        "type_code": 0, "has_derivative": 1
    },
    {
        "name": "2x^3 - x - 5",
        "f": lambda x: 2*x**3 - x - 5,
        "df": lambda x: 6*x**2 - 1,
        "g": lambda x: ((x + 5)/2)**(1/3),
        "a": 1.0, "b": 2.0, "x0": 1.5, "x1": 1.8,
        "type_code": 0, "has_derivative": 1
    },

    # EXPONENTIAL
    {
        "name": "e^x - 3",
        "f": lambda x: np.exp(x) - 3,
        "df": lambda x: np.exp(x),
        "g": lambda x: np.log(3),
        "a": 0.5, "b": 2.0, "x0": 1.0, "x1": 1.5,
        "type_code": 1, "has_derivative": 1
    },
    {
        "name": "e^x - x^2 - 1",
        "f": lambda x: np.exp(x) - x**2 - 1,
        "df": lambda x: np.exp(x) - 2*x,
        "g": lambda x: np.log(x**2 + 1),
        "a": -1.0, "b": 1.0, "x0": 0.5, "x1": 0.8,
        "type_code": 1, "has_derivative": 1
    },
    {
        "name": "x*e^x - 1",
        "f": lambda x: x * np.exp(x) - 1,
        "df": lambda x: np.exp(x) * (x + 1),
        "g": lambda x: np.exp(-x),
        "a": 0.0, "b": 1.0, "x0": 0.5, "x1": 0.7,
        "type_code": 1, "has_derivative": 1
    },
    {
        "name": "e^(-x) - x",
        "f": lambda x: np.exp(-x) - x,
        "df": lambda x: -np.exp(-x) - 1,
        "g": lambda x: np.exp(-x),
        "a": 0.0, "b": 1.0, "x0": 0.5, "x1": 0.7,
        "type_code": 1, "has_derivative": 1
    },
    {
        "name": "2^x - 3x + 1",
        "f": lambda x: 2**x - 3*x + 1,
        "df": lambda x: 2**x * np.log(2) - 3,
        "g": lambda x: (2**x + 1)/3,
        "a": 1.0, "b": 3.0, "x0": 2.0, "x1": 2.5,
        "type_code": 1, "has_derivative": 1
    },

    # TRIGONOMETRIC
    {
        "name": "cos(x) - x",
        "f": lambda x: np.cos(x) - x,
        "df": lambda x: -np.sin(x) - 1,
        "g": lambda x: np.cos(x),
        "a": 0.0, "b": 1.5, "x0": 0.5, "x1": 0.8,
        "type_code": 2, "has_derivative": 1
    },
    {
        "name": "sin(x) - x/2",
        "f": lambda x: np.sin(x) - x/2,
        "df": lambda x: np.cos(x) - 0.5,
        "g": lambda x: 2*np.sin(x),
        "a": 1.0, "b": 2.0, "x0": 1.5, "x1": 1.8,
        "type_code": 2, "has_derivative": 1
    },
    {
        "name": "tan(x) - x",
        "f": lambda x: np.tan(x) - x,
        "df": lambda x: 1/np.cos(x)**2 - 1,
        "g": lambda x: np.arctan(x),
        "a": -1.0, "b": 1.0, "x0": 0.1, "x1": 0.5,
        "type_code": 2, "has_derivative": 1
    },
    {
        "name": "x - sin(x) - 0.5",
        "f": lambda x: x - np.sin(x) - 0.5,
        "df": lambda x: 1 - np.cos(x),
        "g": lambda x: np.sin(x) + 0.5,
        "a": 1.0, "b": 2.5, "x0": 1.5, "x1": 2.0,
        "type_code": 2, "has_derivative": 1
    },
    {
        "name": "cos(x) - x^2 + 0.5",
        "f": lambda x: np.cos(x) - x**2 + 0.5,
        "df": lambda x: -np.sin(x) - 2*x,
        "g": lambda x: np.sqrt(np.cos(x) + 0.5) if np.cos(x) + 0.5 >= 0 else x,
        "a": 0.5, "b": 1.5, "x0": 1.0, "x1": 1.2,
        "type_code": 2, "has_derivative": 1
    },

    # MIXED
    {
        "name": "x*ln(x) - 1",
        "f": lambda x: x * np.log(x) - 1,
        "df": lambda x: np.log(x) + 1,
        "g": lambda x: np.exp(1/x),
        "a": 1.0, "b": 3.0, "x0": 1.8, "x1": 2.0,
        "type_code": 3, "has_derivative": 1
    },
    {
        "name": "sqrt(x) - cos(x)",
        "f": lambda x: np.sqrt(x) - np.cos(x),
        "df": lambda x: 0.5/np.sqrt(x) + np.sin(x),
        "g": lambda x: np.cos(x)**2,
        "a": 0.5, "b": 1.0, "x0": 0.6, "x1": 0.8,
        "type_code": 3, "has_derivative": 1
    },
    {
        "name": "x^2 - e^x/4",
        "f": lambda x: x**2 - np.exp(x)/4,
        "df": lambda x: 2*x - np.exp(x)/4,
        "g": lambda x: np.sqrt(np.exp(x)/4),
        "a": 0.5, "b": 2.0, "x0": 1.5, "x1": 1.8,
        "type_code": 3, "has_derivative": 1
    },
    {
        "name": "sin(x)*ln(x) - 0.5",
        "f": lambda x: np.sin(x) * np.log(x) - 0.5,
        "df": lambda x: np.cos(x)*np.log(x) + np.sin(x)/x,
        "g": lambda x: np.exp(0.5/np.sin(x)) if abs(np.sin(x)) > 0.01 else x,
        "a": 1.0, "b": 3.0, "x0": 2.0, "x1": 2.5,
        "type_code": 3, "has_derivative": 1
    },
    {
        "name": "e^x - 2*cos(x)",
        "f": lambda x: np.exp(x) - 2*np.cos(x),
        "df": lambda x: np.exp(x) + 2*np.sin(x),
        "g": lambda x: np.log(2*np.cos(x)) if np.cos(x) > 0 else x,
        "a": -1.0, "b": 0.5, "x0": -0.5, "x1": 0.0,
        "type_code": 3, "has_derivative": 1
    },
]


def run_all_methods(func_data):
    """Run all 4 methods on a function and return results."""
    f = func_data["f"]
    df = func_data["df"]
    g = func_data["g"]
    a, b = func_data["a"], func_data["b"]
    x0, x1 = func_data["x0"], func_data["x1"]

    results = {}

    # Bisection
    try:
        results["Bisection"] = bisection(f, a, b)
    except Exception:
        results["Bisection"] = {"converged": False, "iterations": 999, "error": 999}

    # Newton-Raphson
    try:
        results["Newton-Raphson"] = newton_raphson(f, df, x0)
    except Exception:
        results["Newton-Raphson"] = {"converged": False, "iterations": 999, "error": 999}

    # Secant
    try:
        results["Secant"] = secant(f, x0, x1)
    except Exception:
        results["Secant"] = {"converged": False, "iterations": 999, "error": 999}

    # Fixed-Point
    try:
        results["Fixed-Point"] = fixed_point(g, x0)
    except Exception:
        results["Fixed-Point"] = {"converged": False, "iterations": 999, "error": 999}

    return results


def determine_best_method(results):
    """
    Best method = converged method with fewest iterations.
    Tie-breaker: smallest error.
    """
    best = None
    best_iters = float("inf")
    best_err = float("inf")

    for method, res in results.items():
        if res.get("converged", False):
            iters = res.get("iterations", 999)
            err = res.get("error", 999) or 999
            if iters < best_iters or (iters == best_iters and err < best_err):
                best = method
                best_iters = iters
                best_err = err

    return best or "Bisection"  # fallback


def extract_features(func_data, results):
    """
    Extract ML features from a function and its method results.
    Features:
    - func_type: 0=Poly, 1=Exp, 2=Trig, 3=Mixed
    - has_derivative: 1 if f' is available
    - abs_fx0: |f(x0)| – how far initial guess is from root
    - interval_valid: 1 if f(a)*f(b) < 0 (bisection viable)
    - fx0_fx1_ratio: |f(x0)/f(x1)| – secant denominator stability
    - log_abs_fx0: log scale of |f(x0)| – magnitude indicator
    """
    f = func_data["f"]
    a, b = func_data["a"], func_data["b"]
    x0, x1 = func_data["x0"], func_data["x1"]

    try:
        abs_fx0 = abs(f(x0))
    except Exception:
        abs_fx0 = 999

    try:
        interval_valid = 1 if f(a) * f(b) < 0 else 0
    except Exception:
        interval_valid = 0

    try:
        ratio = abs(f(x0) / (f(x1) + 1e-12))
    except Exception:
        ratio = 1.0

    log_abs_fx0 = np.log1p(abs_fx0)

    return {
        "func_type": func_data["type_code"],
        "has_derivative": func_data["has_derivative"],
        "abs_fx0": abs_fx0,
        "interval_valid": interval_valid,
        "fx0_fx1_ratio": ratio,
        "log_abs_fx0": log_abs_fx0,
    }


def generate_dataset(n_variations=5):
    """
    Main dataset builder.
    For each function, vary initial guesses to create multiple samples.
    """
    rows = []

    for func_data in FUNCTION_LIBRARY:
        a, b = func_data["a"], func_data["b"]

        # Create variations by shifting initial guesses
        x0_candidates = np.linspace(a + 0.01, b - 0.01, n_variations)

        for x0_var in x0_candidates:
            x1_var = x0_var + 0.3

            varied = dict(func_data)
            varied["x0"] = x0_var
            varied["x1"] = min(x1_var, b)

            try:
                results = run_all_methods(varied)
                best_method = determine_best_method(results)
                features = extract_features(varied, results)
                features["best_method"] = best_method
                features["func_name"] = func_data["name"]
                rows.append(features)
            except Exception:
                continue

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    print("Generating dataset...")
    df = generate_dataset(n_variations=8)
    print(f"Dataset shape: {df.shape}")
    print(df["best_method"].value_counts())
    df.to_csv("solver_dataset.csv", index=False)
    print("Saved to solver_dataset.csv")
