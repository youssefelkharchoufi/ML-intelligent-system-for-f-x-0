"""
app.py — Intelligent Solver System GUI
Tkinter-based interface for live demonstration.

Architecture:
  Input → Feature Extraction → ML Prediction → Numerical Method → Output + Plot
"""

import tkinter as tk
from tkinter import ttk, messagebox, font
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import os
import sys

# ─── Path setup ───
DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)

from numerical_methods import bisection, newton_raphson, secant, fixed_point
from function_parser import (
    parse_function, build_df, build_g,
    extract_features_from_input
)
from ml_model import load_model, predict_best_method, FEATURE_EXPLANATIONS, train_model

# ─── Colors ───
BG = "#0f172a"          # Dark navy
PANEL = "#1e293b"       # Slightly lighter
ACCENT = "#3b82f6"      # Blue
GREEN = "#22c55e"
RED = "#ef4444"
YELLOW = "#f59e0b"
TEXT = "#f1f5f9"
SUBTEXT = "#94a3b8"
BORDER = "#334155"
WHITE = "#ffffff"


class IntelligentSolverApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Intelligent Solver System — PFA GMAM")
        self.configure(bg=BG)
        self.geometry("1200x820")
        self.minsize(1100, 750)
        self.resizable(True, True)

        self.clf = None
        self.le = None
        self.model_trained = False
        self.result_data = {}

        self._setup_fonts()
        self._build_layout()
        self._load_or_train_model()

    def _setup_fonts(self):
        self.f_title = ("Helvetica", 15, "bold")
        self.f_header = ("Helvetica", 12, "bold")
        self.f_body = ("Helvetica", 10)
        self.f_mono = ("Courier", 10)
        self.f_big = ("Helvetica", 22, "bold")
        self.f_label = ("Helvetica", 10)

    def _build_layout(self):
        # ── Top header bar ──
        header = tk.Frame(self, bg="#1e40af", height=52)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(header, text="⚡  Intelligent Nonlinear Equation Solver",
                 bg="#1e40af", fg=WHITE, font=("Helvetica", 14, "bold"),
                 padx=20).pack(side="left", pady=12)

        self.status_lbl = tk.Label(header, text="● Loading model...",
                                   bg="#1e40af", fg=YELLOW, font=self.f_body)
        self.status_lbl.pack(side="right", padx=20)

        # ── Main body: left panel + right panel ──
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=8)

        # Left: inputs + ML results
        left = tk.Frame(body, bg=BG, width=370)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)

        # Right: plots + comparison table
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        self._build_left(left)
        self._build_right(right)

    # ───────────────────────────────────────────
    # LEFT PANEL
    # ───────────────────────────────────────────
    def _build_left(self, parent):
        # Section: Input
        self._section(parent, "📐 INPUT PARAMETERS")

        # Function entry
        self._field_label(parent, "f(x) — Function Expression")
        self.entry_fx = self._entry(parent,
            placeholder="e.g.  x**3 - x - 2  or  cos(x) - x")
        self._hint(parent, "Use: sin, cos, exp, log, sqrt, pi, **  (^ also works)")

        # x0
        self._field_label(parent, "x₀ — Initial Guess")
        self.entry_x0 = self._entry(parent, placeholder="e.g.  1.5")

        # Interval
        self._field_label(parent, "[a, b] — Interval  (optional, for bisection)")
        row_ab = tk.Frame(parent, bg=BG)
        row_ab.pack(fill="x", pady=(2, 6))
        self.entry_a = self._entry(row_ab, placeholder="a", width=12, pack=False)
        self.entry_a.pack(side="left", padx=(0, 6))
        self.entry_b = self._entry(row_ab, placeholder="b", width=12, pack=False)
        self.entry_b.pack(side="left")

        # Tolerance
        self._field_label(parent, "Tolerance (ε)")
        self.entry_tol = self._entry(parent, placeholder="1e-6")

        # Solve button
        tk.Frame(parent, bg=BG, height=8).pack()
        self.btn_solve = tk.Button(
            parent, text="  🔍  SOLVE  ", bg=ACCENT, fg=WHITE,
            font=("Helvetica", 12, "bold"), relief="flat",
            cursor="hand2", activebackground="#2563eb", activeforeground=WHITE,
            command=self._on_solve, padx=10, pady=8
        )
        self.btn_solve.pack(fill="x", pady=(0, 6))

        # Example buttons
        ex_row = tk.Frame(parent, bg=BG)
        ex_row.pack(fill="x", pady=(0, 8))
        tk.Label(ex_row, text="Examples:", bg=BG, fg=SUBTEXT,
                 font=self.f_body).pack(side="left")
        examples = [
            ("x³-x-2", "x**3 - x - 2", "1.5", "1", "2"),
            ("cos(x)-x", "cos(x) - x", "0.5", "0", "1.5"),
            ("eˣ-3", "exp(x) - 3", "1.0", "0.5", "2"),
        ]
        for label, fx, x0, a, b in examples:
            btn = tk.Button(ex_row, text=label, bg=BORDER, fg=TEXT,
                            font=("Helvetica", 8), relief="flat", cursor="hand2",
                            command=lambda fx=fx, x0=x0, a=a, b=b: self._fill_example(fx, x0, a, b),
                            padx=4, pady=2)
            btn.pack(side="left", padx=2)

        # Divider
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", pady=8)

        # ML Result
        self._section(parent, "🤖 ML PREDICTION")

        pred_box = tk.Frame(parent, bg=PANEL, relief="flat")
        pred_box.pack(fill="x", pady=4)

        tk.Label(pred_box, text="Predicted Best Method:",
                 bg=PANEL, fg=SUBTEXT, font=self.f_body).pack(anchor="w", padx=10, pady=(8, 2))
        self.lbl_method = tk.Label(pred_box, text="—",
                                   bg=PANEL, fg=GREEN, font=("Helvetica", 16, "bold"))
        self.lbl_method.pack(anchor="w", padx=10, pady=(0, 8))

        # Result cards
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", pady=8)
        self._section(parent, "📊 SOLUTION RESULT")

        cards_frame = tk.Frame(parent, bg=BG)
        cards_frame.pack(fill="x")

        self.card_root = self._card(cards_frame, "Root x*", "—", ACCENT)
        self.card_iters = self._card(cards_frame, "Iterations", "—", YELLOW)
        self.card_err = self._card(cards_frame, "Error", "—", "#a855f7")
        self.card_conv = self._card(cards_frame, "Converged", "—", GREEN)

    # ───────────────────────────────────────────
    # RIGHT PANEL
    # ───────────────────────────────────────────
    def _build_right(self, parent):
        # Notebook tabs
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Custom.TNotebook", background=BG, borderwidth=0)
        style.configure("Custom.TNotebook.Tab",
                        background=PANEL, foreground=TEXT,
                        padding=(12, 6), font=("Helvetica", 10, "bold"))
        style.map("Custom.TNotebook.Tab",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", WHITE)])

        nb = ttk.Notebook(parent, style="Custom.TNotebook")
        nb.pack(fill="both", expand=True)

        # Tab 1: Convergence plot
        self.tab_conv = tk.Frame(nb, bg=BG)
        nb.add(self.tab_conv, text="  📈 Convergence Curve  ")
        self._build_convergence_tab(self.tab_conv)

        # Tab 2: Function plot
        self.tab_func = tk.Frame(nb, bg=BG)
        nb.add(self.tab_func, text="  📉 Function Graph  ")
        self._build_function_tab(self.tab_func)

        # Tab 3: Comparison table
        self.tab_cmp = tk.Frame(nb, bg=BG)
        nb.add(self.tab_cmp, text="  🔄 Method Comparison  ")
        self._build_comparison_tab(self.tab_cmp)

        # Tab 4: ML Info
        self.tab_ml = tk.Frame(nb, bg=BG)
        nb.add(self.tab_ml, text="  🧠 ML Details  ")
        self._build_ml_tab(self.tab_ml)

    def _build_convergence_tab(self, parent):
        self.fig_conv, self.ax_conv = plt.subplots(figsize=(7, 4.5),
                                                    facecolor="#1e293b")
        self.ax_conv.set_facecolor("#0f172a")
        self.canvas_conv = FigureCanvasTkAgg(self.fig_conv, master=parent)
        self.canvas_conv.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        self._reset_conv_plot()

    def _build_function_tab(self, parent):
        self.fig_func, self.ax_func = plt.subplots(figsize=(7, 4.5),
                                                    facecolor="#1e293b")
        self.ax_func.set_facecolor("#0f172a")
        self.canvas_func = FigureCanvasTkAgg(self.fig_func, master=parent)
        self.canvas_func.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        self._draw_placeholder(self.ax_func, self.canvas_func, "Function Graph")

    def _build_comparison_tab(self, parent):
        tk.Label(parent, text="All Methods — Performance Comparison",
                 bg=BG, fg=TEXT, font=self.f_header).pack(pady=(12, 6))

        cols = ("Method", "Converged", "Root", "Iterations", "Final Error")
        self.tree = ttk.Treeview(parent, columns=cols, show="headings", height=8)
        style = ttk.Style()
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, font=self.f_body, rowheight=28)
        style.configure("Treeview.Heading", background=BORDER, foreground=TEXT,
                        font=("Helvetica", 10, "bold"))
        style.map("Treeview", background=[("selected", ACCENT)])

        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, anchor="center", width=150)

        self.tree.pack(fill="both", expand=True, padx=12, pady=8)

    def _build_ml_tab(self, parent):
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="both", expand=True, padx=16, pady=12)

        tk.Label(frame, text="Machine Learning — Feature Engineering",
                 bg=BG, fg=TEXT, font=self.f_header).pack(anchor="w", pady=(0, 8))

        self.lbl_features_text = tk.Text(frame, bg=PANEL, fg=TEXT,
                                          font=self.f_mono, height=8, relief="flat",
                                          wrap="word", state="disabled")
        self.lbl_features_text.pack(fill="x", pady=(0, 10))

        tk.Label(frame, text="Feature Descriptions:",
                 bg=BG, fg=SUBTEXT, font=self.f_body).pack(anchor="w")
        for feat, desc in FEATURE_EXPLANATIONS.items():
            row = tk.Frame(frame, bg=PANEL, pady=3)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=f"  {feat}", bg=PANEL, fg=ACCENT,
                     font=("Courier", 9, "bold"), width=18, anchor="w").pack(side="left")
            tk.Label(row, text=desc, bg=PANEL, fg=TEXT,
                     font=("Helvetica", 9), anchor="w", wraplength=500).pack(side="left")

    # ───────────────────────────────────────────
    # SOLVE LOGIC
    # ───────────────────────────────────────────
    def _on_solve(self):
        if not self.model_trained:
            messagebox.showwarning("Model", "Model is still loading. Please wait.")
            return

        expr = self.entry_fx.get().strip()
        x0_str = self.entry_x0.get().strip()
        a_str = self.entry_a.get().strip()
        b_str = self.entry_b.get().strip()
        tol_str = self.entry_tol.get().strip() or "1e-6"

        if not expr or not x0_str:
            messagebox.showerror("Input Error", "Please enter f(x) and x₀.")
            return

        # Parse
        f, err = parse_function(expr)
        if err:
            messagebox.showerror("Parse Error", f"Cannot parse f(x):\n{err}\n\nTip: use ** for power, e.g. x**2")
            return

        try:
            x0 = float(x0_str)
            tol = float(tol_str)
        except ValueError:
            messagebox.showerror("Input Error", "x₀ and tolerance must be numbers.")
            return

        a = float(a_str) if a_str else x0 - 2.0
        b = float(b_str) if b_str else x0 + 2.0

        # Feature extraction
        features = extract_features_from_input(f, x0, a, b, expr)

        # ML prediction
        predicted_method = predict_best_method(self.clf, self.le, features)
        self.lbl_method.config(text=predicted_method, fg=GREEN)

        # Build derivative & g
        df_func = build_df(f)
        g_func = build_g(f, x0)

        # Run predicted method
        result = self._run_method(predicted_method, f, df_func, g_func, x0, a, b, tol)

        # Update UI
        self._update_cards(result)
        self._update_features_display(features)

        # Run ALL methods for comparison
        all_results = self._run_all(f, df_func, g_func, x0, a, b, tol)
        self._update_comparison_table(all_results, predicted_method)

        # Plots
        self._plot_convergence(all_results, predicted_method)
        self._plot_function(f, x0, a, b, result)

        self.result_data = {
            "result": result,
            "features": features,
            "predicted": predicted_method,
            "all_results": all_results
        }

    def _run_method(self, method, f, df, g, x0, a, b, tol):
        try:
            if method == "Bisection":
                return bisection(f, a, b, tol=tol)
            elif method == "Newton-Raphson":
                return newton_raphson(f, df, x0, tol=tol)
            elif method == "Secant":
                return secant(f, x0, x0 + 0.5, tol=tol)
            elif method == "Fixed-Point":
                return fixed_point(g, x0, tol=tol)
        except Exception as e:
            return {"root": None, "iterations": 0, "error": 999,
                    "converged": False, "history": [], "method": method,
                    "fail_reason": str(e)}

    def _run_all(self, f, df, g, x0, a, b, tol):
        results = {}
        methods = ["Bisection", "Newton-Raphson", "Secant", "Fixed-Point"]
        for m in methods:
            results[m] = self._run_method(m, f, df, g, x0, a, b, tol)
        return results

    # ───────────────────────────────────────────
    # UI UPDATES
    # ───────────────────────────────────────────
    def _update_cards(self, result):
        root = result.get("root")
        iters = result.get("iterations", "—")
        err = result.get("error")
        conv = result.get("converged", False)

        self.card_root[1].config(
            text=f"{root:.8f}" if root is not None else "N/A")
        self.card_iters[1].config(text=str(iters))
        self.card_err[1].config(
            text=f"{err:.2e}" if err is not None else "N/A")
        self.card_conv[1].config(
            text="✓ Yes" if conv else "✗ No",
            fg=GREEN if conv else RED)

    def _update_features_display(self, features):
        lines = "Extracted Features (input to ML model):\n" + "-" * 44 + "\n"
        for k, v in features.items():
            lines += f"  {k:<22} = {v:.4f}\n"
        self.lbl_features_text.config(state="normal")
        self.lbl_features_text.delete("1.0", "end")
        self.lbl_features_text.insert("1.0", lines)
        self.lbl_features_text.config(state="disabled")

    def _update_comparison_table(self, all_results, predicted):
        for row in self.tree.get_children():
            self.tree.delete(row)

        for method, res in all_results.items():
            conv = "✓" if res.get("converged") else "✗"
            root = res.get("root")
            root_str = f"{root:.6f}" if root is not None else "—"
            iters = res.get("iterations", "—")
            err = res.get("error")
            err_str = f"{err:.2e}" if err is not None else "—"

            tag = "predicted" if method == predicted else ""
            self.tree.insert("", "end",
                             values=(method, conv, root_str, iters, err_str),
                             tags=(tag,))

        self.tree.tag_configure("predicted", background="#1d4ed8", foreground=WHITE)

    def _plot_convergence(self, all_results, predicted):
        self.ax_conv.clear()
        self.ax_conv.set_facecolor("#0f172a")
        self.fig_conv.patch.set_facecolor("#1e293b")

        colors = {
            "Bisection": "#ef4444",
            "Newton-Raphson": "#22c55e",
            "Secant": "#f59e0b",
            "Fixed-Point": "#a855f7"
        }

        plotted = False
        for method, res in all_results.items():
            history = res.get("history", [])
            if not history:
                continue
            errors = [h["error"] for h in history if h.get("error") is not None and h["error"] > 0]
            if not errors:
                continue

            lw = 2.5 if method == predicted else 1.2
            ls = "-" if method == predicted else "--"
            label = f"★ {method}" if method == predicted else method

            self.ax_conv.semilogy(
                range(1, len(errors) + 1), errors,
                color=colors.get(method, "white"),
                linewidth=lw, linestyle=ls, label=label, marker="o",
                markersize=4 if method == predicted else 2,
                markevery=max(1, len(errors) // 8)
            )
            plotted = True

        if plotted:
            self.ax_conv.set_xlabel("Iteration", color=TEXT, fontsize=10)
            self.ax_conv.set_ylabel("Error (log scale)", color=TEXT, fontsize=10)
            self.ax_conv.set_title("Convergence Comparison", color=TEXT, fontsize=12, fontweight="bold")
            self.ax_conv.tick_params(colors=TEXT)
            self.ax_conv.spines[:].set_color(BORDER)
            legend = self.ax_conv.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=9)
            self.ax_conv.grid(True, color=BORDER, alpha=0.5, linestyle="--")
        else:
            self._draw_placeholder(self.ax_conv, self.canvas_conv, "No convergence data")

        self.canvas_conv.draw()

    def _plot_function(self, f, x0, a, b, result):
        self.ax_func.clear()
        self.ax_func.set_facecolor("#0f172a")
        self.fig_func.patch.set_facecolor("#1e293b")

        # Plot range
        margin = max(abs(b - a) * 0.5, 1.0)
        xs = np.linspace(a - margin, b + margin, 400)
        ys = []
        for xv in xs:
            try:
                y = f(xv)
                ys.append(y if abs(y) < 1e6 else np.nan)
            except Exception:
                ys.append(np.nan)
        ys = np.array(ys)

        self.ax_func.plot(xs, ys, color=ACCENT, linewidth=2.2, label="f(x)")
        self.ax_func.axhline(0, color=BORDER, linewidth=1.0, linestyle="--")
        self.ax_func.axvline(x0, color=YELLOW, linewidth=1.0,
                             linestyle=":", label=f"x₀={x0:.3f}", alpha=0.8)

        root = result.get("root")
        if root is not None and result.get("converged"):
            self.ax_func.plot(root, 0, "o", color=GREEN, markersize=10,
                              label=f"Root ≈ {root:.5f}", zorder=5)
            self.ax_func.axvline(root, color=GREEN, linewidth=0.8, linestyle="--", alpha=0.5)

        self.ax_func.set_xlabel("x", color=TEXT, fontsize=10)
        self.ax_func.set_ylabel("f(x)", color=TEXT, fontsize=10)
        self.ax_func.set_title("Function Graph", color=TEXT, fontsize=12, fontweight="bold")
        self.ax_func.tick_params(colors=TEXT)
        self.ax_func.spines[:].set_color(BORDER)
        legend = self.ax_func.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=9)
        self.ax_func.grid(True, color=BORDER, alpha=0.4, linestyle="--")
        self.canvas_func.draw()

    # ───────────────────────────────────────────
    # MODEL LOADING
    # ───────────────────────────────────────────
    def _load_or_train_model(self):
        def worker():
            model_path = os.path.join(DIR, "solver_model.joblib")
            if os.path.exists(model_path):
                self.clf, self.le = load_model(DIR)
                self.after(0, lambda: self._set_status("● Model ready", GREEN))
            else:
                self.after(0, lambda: self._set_status("● Training model...", YELLOW))
                self.clf, self.le, acc = train_model(save_dir=DIR)
                self.after(0, lambda: self._set_status(
                    f"● Model trained  (acc={acc*100:.0f}%)", GREEN))
            self.model_trained = True

        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def _set_status(self, text, color):
        self.status_lbl.config(text=text, fg=color)

    # ───────────────────────────────────────────
    # WIDGET HELPERS
    # ───────────────────────────────────────────
    def _section(self, parent, title):
        tk.Label(parent, text=title, bg=BG, fg=SUBTEXT,
                 font=("Helvetica", 9, "bold")).pack(anchor="w", pady=(8, 2))

    def _field_label(self, parent, text):
        tk.Label(parent, text=text, bg=BG, fg=TEXT,
                 font=self.f_label).pack(anchor="w", pady=(4, 1))

    def _hint(self, parent, text):
        tk.Label(parent, text=text, bg=BG, fg=SUBTEXT,
                 font=("Helvetica", 8)).pack(anchor="w", pady=(0, 4))

    def _entry(self, parent, placeholder="", width=32, pack=True):
        e = tk.Entry(parent, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                     font=self.f_mono, relief="flat", width=width,
                     highlightthickness=1, highlightcolor=ACCENT,
                     highlightbackground=BORDER)
        e.insert(0, placeholder)
        e.bind("<FocusIn>", lambda ev, w=e, p=placeholder: self._clear_placeholder(ev, w, p))
        if pack:
            e.pack(fill="x" if width == 32 else None, pady=(2, 4), ipady=5)
        return e

    def _clear_placeholder(self, event, widget, placeholder):
        if widget.get() == placeholder:
            widget.delete(0, "end")

    def _fill_example(self, fx, x0, a, b):
        for w, val in [(self.entry_fx, fx), (self.entry_x0, x0),
                       (self.entry_a, a), (self.entry_b, b)]:
            w.delete(0, "end")
            w.insert(0, val)

    def _card(self, parent, title, value, color):
        frame = tk.Frame(parent, bg=PANEL, pady=6, padx=8)
        frame.pack(fill="x", pady=3)
        tk.Label(frame, text=title, bg=PANEL, fg=SUBTEXT,
                 font=("Helvetica", 8)).pack(anchor="w")
        val_lbl = tk.Label(frame, text=value, bg=PANEL, fg=color,
                           font=("Helvetica", 13, "bold"))
        val_lbl.pack(anchor="w")
        return (frame, val_lbl)

    def _draw_placeholder(self, ax, canvas, label):
        ax.clear()
        ax.set_facecolor("#0f172a")
        ax.text(0.5, 0.5, label, transform=ax.transAxes,
                ha="center", va="center", color=SUBTEXT, fontsize=12)
        ax.axis("off")
        canvas.draw()

    def _reset_conv_plot(self):
        self._draw_placeholder(self.ax_conv, self.canvas_conv,
                               "Enter a function and click SOLVE")


if __name__ == "__main__":
    app = IntelligentSolverApp()
    app.mainloop()
