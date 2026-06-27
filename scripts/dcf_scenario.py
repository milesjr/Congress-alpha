"""Flexible DCF scenario analysis engine.

Inputs (you set these once at the top of the file or via CLI):
  - Last actual revenue, current net cash, shares outstanding, base year
  - Per-year revenue growth path (5y)
  - Per-year EBITDA margin path (5y)
  - D&A%, CapEx%, NWC%, tax rate
  - WACC and terminal growth rate (perpetuity) OR exit multiple (alt method)

Outputs:
  1. Single-scenario DCF (one fair-value-per-share number)
  2. Bear / Base / Bull comparison table
  3. 2D sensitivity tables (5x5 grids):
       - WACC × Terminal growth
       - Revenue CAGR × Steady-state EBITDA margin
       - WACC × Exit multiple
  4. Monte Carlo (1000 trials sampling input distributions) → P5/P50/P95 fair value

Run:
  python dcf_scenario.py                    # uses the GRAB defaults baked in
  python dcf_scenario.py --mc 5000          # 5000 MC trials
  python dcf_scenario.py --out report.txt   # also write to a file
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from random import gauss, seed

import numpy as np


# ─────────────────────────────────────────────────────────────────────────
# Inputs (defaults: GRAB as of 2026-05-15 — replace to model any other stock)
# ─────────────────────────────────────────────────────────────────────────
@dataclass
class DCFInputs:
    ticker:           str   = "GRAB"
    last_revenue_M:   float = 3370.0          # 2025 reported
    shares_diluted_M: float = 4475.0          # basic + dilutive securities
    net_cash_M:       float = 5260.0          # net cash position (subtract from EV math)
    current_price:    float = 3.62

    # 5-year forward revenue growth (decimal). Year 1 = the next reported full year.
    # GRAB 2026 guidance midpoint = +21%, then a typical SE Asia tech decel curve.
    rev_growth: list = field(default_factory=lambda: [0.21, 0.18, 0.15, 0.12, 0.10])

    # EBITDA margin path (decimal). 2025 was 14.8%, 2026 guide = 17.4%, ramp to mature.
    ebitda_margin: list = field(default_factory=lambda: [0.174, 0.19, 0.21, 0.22, 0.23])

    # As % of revenue
    da_pct:    float = 0.03      # D&A
    capex_pct: float = 0.035     # CapEx — low because Grab is asset-light
    nwc_pct:   float = 0.01      # NWC change as % of revenue *change*
    tax_rate:  float = 0.22

    # Discount + terminal
    wacc:           float = 0.11
    terminal_g:     float = 0.03
    exit_ebitda_mx: float = 15.0    # alternative terminal method


# ─────────────────────────────────────────────────────────────────────────
# Core DCF — single scenario, returns one per-share fair value
# ─────────────────────────────────────────────────────────────────────────
def run_dcf(i: DCFInputs, terminal_method: str = "perpetuity") -> dict:
    """terminal_method: 'perpetuity' (uses terminal_g) or 'exit_multiple'."""
    years = len(i.rev_growth)
    rev = [i.last_revenue_M]
    for g in i.rev_growth:
        rev.append(rev[-1] * (1 + g))
    rev = rev[1:]  # drop the base year — rev[0] is now Year 1

    ebitda = [rev[t] * i.ebitda_margin[t] for t in range(years)]
    da     = [rev[t] * i.da_pct          for t in range(years)]
    ebit   = [ebitda[t] - da[t]          for t in range(years)]
    nopat  = [ebit[t] * (1 - i.tax_rate) for t in range(years)]
    capex  = [rev[t] * i.capex_pct       for t in range(years)]
    nwc_change = [(rev[t] - (i.last_revenue_M if t == 0 else rev[t-1])) * i.nwc_pct
                   for t in range(years)]

    ufcf = [nopat[t] + da[t] - capex[t] - nwc_change[t] for t in range(years)]

    # Mid-year discounting
    discount_periods = [t + 0.5 for t in range(years)]
    pv_ufcf = [ufcf[t] / ((1 + i.wacc) ** discount_periods[t]) for t in range(years)]

    # Terminal value
    if terminal_method == "perpetuity":
        if i.terminal_g >= i.wacc:
            raise ValueError("Terminal growth must be < WACC for perpetuity formula.")
        terminal_fcf = ufcf[-1] * (1 + i.terminal_g)
        tv = terminal_fcf / (i.wacc - i.terminal_g)
    else:  # exit_multiple on year-5 EBITDA
        tv = ebitda[-1] * i.exit_ebitda_mx
    pv_tv = tv / ((1 + i.wacc) ** discount_periods[-1])

    ev = sum(pv_ufcf) + pv_tv
    equity = ev + i.net_cash_M           # add net cash (it's a positive contribution)
    price = equity / i.shares_diluted_M
    upside = (price / i.current_price - 1) if i.current_price else None

    return {
        "ufcf":          ufcf,
        "pv_ufcf":       pv_ufcf,
        "pv_ufcf_sum":   sum(pv_ufcf),
        "tv":            tv,
        "pv_tv":         pv_tv,
        "ev":            ev,
        "equity":        equity,
        "price":         price,
        "upside":        upside,
        "terminal_method": terminal_method,
    }


# ─────────────────────────────────────────────────────────────────────────
# Scenario comparison — Bear / Base / Bull
# ─────────────────────────────────────────────────────────────────────────
def make_scenario_inputs(base: DCFInputs, kind: str) -> DCFInputs:
    """Variant of the base inputs for bear/base/bull narrative scenarios."""
    out = DCFInputs(**base.__dict__)
    if kind == "bear":
        out.rev_growth     = [0.15, 0.10, 0.08, 0.07, 0.07]
        out.ebitda_margin  = [0.16, 0.17, 0.17, 0.18, 0.18]
        out.wacc           = 0.115
        out.terminal_g     = 0.025
        out.exit_ebitda_mx = 11.0
    elif kind == "bull":
        out.rev_growth     = [0.22, 0.20, 0.17, 0.14, 0.12]
        out.ebitda_margin  = [0.175, 0.20, 0.23, 0.26, 0.28]
        out.wacc           = 0.105
        out.terminal_g     = 0.035
        out.exit_ebitda_mx = 18.0
    return out


def print_scenarios(base: DCFInputs):
    print("\n" + "=" * 78)
    print(f"  SCENARIO COMPARISON — {base.ticker}   (spot ${base.current_price:.2f})")
    print("=" * 78)
    print(f"\n{'Scenario':<10}{'Method':<14}{'Fair $':>10}{'EV $M':>12}"
           f"{'Equity $M':>14}{'Upside':>10}")
    print("-" * 70)
    for kind in ("bear", "base", "bull"):
        inp = make_scenario_inputs(base, kind)
        for method in ("perpetuity", "exit_multiple"):
            r = run_dcf(inp, terminal_method=method)
            print(f"{kind:<10}{method:<14}{r['price']:>10.2f}{r['ev']:>12.0f}"
                   f"{r['equity']:>14.0f}{r['upside']*100:>+9.1f}%")
    print()


# ─────────────────────────────────────────────────────────────────────────
# 2D sensitivity tables — 5x5 grids around base case
# ─────────────────────────────────────────────────────────────────────────
def sensitivity_table(base: DCFInputs, x_attr: str, x_values: list,
                       y_attr: str, y_values: list,
                       terminal_method: str = "perpetuity",
                       label: str = "") -> None:
    """Holds base case constant except varying x_attr and y_attr.
    For attrs like 'rev_growth' / 'ebitda_margin' (lists), x_values scale the
    Y5 endpoint and we linearly ramp the path."""
    def make(x, y):
        inp = DCFInputs(**base.__dict__)
        _apply(inp, x_attr, x)
        _apply(inp, y_attr, y)
        return inp

    rows = [[run_dcf(make(x, y), terminal_method=terminal_method)["price"]
              for x in x_values] for y in y_values]

    print(f"\n--- SENSITIVITY: {label or (y_attr+' vs '+x_attr)}  ({terminal_method}) ---")
    header = f"{'':>14}" + "".join(f"{f'{x:.3f}' if isinstance(x,float) else x:>10}" for x in x_values)
    print(header)
    for yi, y in enumerate(y_values):
        y_str = f"{y:.3f}" if isinstance(y, float) else str(y)
        row = "".join(f"{rows[yi][xi]:>10.2f}" for xi in range(len(x_values)))
        print(f"{y_str:>14}{row}")


def _apply(inp: DCFInputs, attr: str, val):
    """Apply a varied parameter, handling list attrs (rev_growth, ebitda_margin)."""
    if attr == "terminal_year_margin":
        # Ramp current margin to new Y5 margin
        n = len(inp.ebitda_margin)
        start = inp.ebitda_margin[0]
        inp.ebitda_margin = [start + (val - start) * (t / (n - 1)) for t in range(n)]
    elif attr == "rev_cagr":
        # Apply uniform CAGR
        inp.rev_growth = [val] * len(inp.rev_growth)
    else:
        setattr(inp, attr, val)


# ─────────────────────────────────────────────────────────────────────────
# Monte Carlo — sample inputs from distributions, get fair-value distribution
# ─────────────────────────────────────────────────────────────────────────
def monte_carlo(base: DCFInputs, n: int = 1000, seed_val: int = 42) -> dict:
    """Sample each key input from a normal around the base; collect prices."""
    seed(seed_val)
    np.random.seed(seed_val)
    prices_p = []  # perpetuity method
    prices_x = []  # exit-multiple method

    # Per-trial input distributions (std as 1-sigma)
    for _ in range(n):
        inp = DCFInputs(**base.__dict__)
        # Revenue growth path — apply a single CAGR sampled around base
        rev_cagr = np.clip(np.random.normal(0.15, 0.04), 0.05, 0.28)
        inp.rev_growth = [rev_cagr] * 5
        # EBITDA Y5 margin sampled
        end_margin = np.clip(np.random.normal(0.23, 0.04), 0.12, 0.32)
        n_y = len(inp.ebitda_margin)
        start = 0.174  # locked: 2026 guidance midpoint
        inp.ebitda_margin = [start + (end_margin - start) * (t / (n_y - 1))
                               for t in range(n_y)]
        # WACC
        inp.wacc = np.clip(np.random.normal(0.11, 0.01), 0.075, 0.15)
        # Terminal growth
        inp.terminal_g = np.clip(np.random.normal(0.03, 0.005), 0.01, min(0.045, inp.wacc - 0.005))
        # Exit multiple
        inp.exit_ebitda_mx = np.clip(np.random.normal(15.0, 3.0), 6.0, 25.0)

        try:
            prices_p.append(run_dcf(inp, "perpetuity")["price"])
        except Exception:
            pass
        prices_x.append(run_dcf(inp, "exit_multiple")["price"])

    def summary(arr, label):
        a = np.array(arr)
        return {
            "label": label, "n": len(a),
            "p5":  float(np.percentile(a, 5)),
            "p25": float(np.percentile(a, 25)),
            "p50": float(np.percentile(a, 50)),
            "p75": float(np.percentile(a, 75)),
            "p95": float(np.percentile(a, 95)),
            "mean": float(a.mean()),
            "above_spot": float((a > base.current_price).mean()),
        }

    return {"perpetuity": summary(prices_p, "perpetuity"),
             "exit_multiple": summary(prices_x, "exit_multiple")}


def print_monte_carlo(base: DCFInputs, n: int = 1000):
    print("\n" + "=" * 78)
    print(f"  MONTE CARLO — {n} trials, sampling inputs from distributions")
    print("=" * 78)
    result = monte_carlo(base, n=n)
    print(f"\n  Inputs sampled (1-sigma std):")
    print(f"     revenue CAGR:        N(0.15, 0.04)  clipped [5%, 28%]")
    print(f"     Y5 EBITDA margin:    N(0.23, 0.04)  clipped [12%, 32%]")
    print(f"     WACC:                N(0.11, 0.01)  clipped [7.5%, 15%]")
    print(f"     terminal g:          N(0.03, 0.005) clipped [1%, 4.5% or WACC-0.5%]")
    print(f"     exit multiple:       N(15x, 3x)     clipped [6x, 25x]")
    print()
    print(f"  {'Method':<14}{'P5 $':>8}{'P25 $':>8}{'P50 $':>8}{'P75 $':>8}"
           f"{'P95 $':>8}{'Mean':>8}{'P(>spot)':>10}")
    print("-" * 75)
    for s in (result["perpetuity"], result["exit_multiple"]):
        print(f"  {s['label']:<14}"
               f"{s['p5']:>8.2f}{s['p25']:>8.2f}{s['p50']:>8.2f}"
               f"{s['p75']:>8.2f}{s['p95']:>8.2f}{s['mean']:>8.2f}"
               f"{s['above_spot']*100:>9.1f}%")


# ─────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=2000, help="Monte Carlo trials")
    ap.add_argument("--ticker", default="GRAB")
    ap.add_argument("--out", help="Optional output file path (also tee to console)")
    args = ap.parse_args()

    base = DCFInputs(ticker=args.ticker)

    # Tee output to file if requested
    out_file = None
    orig_stdout = sys.stdout
    if args.out:
        out_file = open(args.out, "w", encoding="utf-8")
        class _Tee:
            def write(self, m):
                orig_stdout.write(m); out_file.write(m)
            def flush(self):
                orig_stdout.flush(); out_file.flush()
        sys.stdout = _Tee()

    print(f"\n{'=' * 78}\n  DCF SCENARIO ENGINE — {base.ticker}\n{'=' * 78}")
    print(f"  Current spot: ${base.current_price:.2f}")
    print(f"  Net cash: ${base.net_cash_M:,.0f}M  ·  Shares (diluted): {base.shares_diluted_M:,.0f}M")
    print(f"  Last revenue: ${base.last_revenue_M:,.0f}M (2025A)")

    # ── 1. Single base-case run ──
    print("\n" + "=" * 78)
    print("  BASE CASE — single-shot DCF")
    print("=" * 78)
    for method in ("perpetuity", "exit_multiple"):
        r = run_dcf(base, terminal_method=method)
        print(f"\n  Method: {method}")
        print(f"    Sum PV of FCFs:     ${r['pv_ufcf_sum']:>9,.0f}M")
        print(f"    PV of terminal:     ${r['pv_tv']:>9,.0f}M")
        print(f"    Enterprise value:   ${r['ev']:>9,.0f}M")
        print(f"    + Net cash:         ${base.net_cash_M:>9,.0f}M")
        print(f"    = Equity value:     ${r['equity']:>9,.0f}M")
        print(f"    / Shares:           {base.shares_diluted_M:>9,.0f}M")
        print(f"    = Fair value/share:  ${r['price']:>8.2f}")
        print(f"    Upside vs spot:     {r['upside']*100:>+8.1f}%")

    # ── 2. Bear / Base / Bull ──
    print_scenarios(base)

    # ── 3. Sensitivity tables ──
    print("\n" + "=" * 78)
    print("  SENSITIVITY TABLES — perpetuity method")
    print("=" * 78)
    sensitivity_table(base,
        x_attr="terminal_g",  x_values=[0.020, 0.025, 0.030, 0.035, 0.040],
        y_attr="wacc",        y_values=[0.090, 0.100, 0.110, 0.120, 0.130],
        terminal_method="perpetuity",
        label="WACC (rows) vs Terminal growth (cols)")

    sensitivity_table(base,
        x_attr="terminal_year_margin", x_values=[0.18, 0.21, 0.23, 0.26, 0.29],
        y_attr="rev_cagr",             y_values=[0.10, 0.12, 0.15, 0.18, 0.21],
        terminal_method="perpetuity",
        label="Revenue CAGR (rows) vs Y5 EBITDA margin (cols)")

    print("\n" + "=" * 78)
    print("  SENSITIVITY TABLES — exit-multiple method (15x base)")
    print("=" * 78)
    sensitivity_table(base,
        x_attr="exit_ebitda_mx", x_values=[9, 12, 15, 18, 21],
        y_attr="wacc",           y_values=[0.090, 0.100, 0.110, 0.120, 0.130],
        terminal_method="exit_multiple",
        label="WACC (rows) vs Exit EV/EBITDA multiple (cols)")

    # ── 4. Monte Carlo ──
    print_monte_carlo(base, n=args.mc)

    # Restore stdout
    if out_file:
        sys.stdout = orig_stdout
        out_file.close()
        print(f"\nReport also written to {args.out}")


if __name__ == "__main__":
    main()
