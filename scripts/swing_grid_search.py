"""Comprehensive swing-trading grid search with train/test split.

Methodology — designed to surface real edge, not curve-fit noise:
  1. Build a wide feature matrix per ticker per week (15+ features):
       trend:        dist_50ma, dist_200ma, ma50_above_ma200
       momentum:     mom_1m, mom_3m, mom_6m, mom_accel (1m/3m ratio)
       oscillator:   rsi14, range_pos
       drawdown:     dd_52w_high
       volatility:   vol_20d, vol_60d
       volume:       vol_ratio (today's $vol / 20d avg)
       relative:     rs_vs_spy_3m  (ticker 3m return - SPY 3m return)

  2. SPLIT the data at 2025-01-01:
       TRAIN = 2021-05 → 2024-12  (most of bear + recovery)
       TEST  = 2025-01 → 2026-05  (~17 months of out-of-sample)

  3. Run a grid search over feature-threshold COMBINATIONS:
       - 2-feature and 3-feature combos
       - For each, scan threshold values
       - Compute forward returns at 4w / 8w / 12w horizons in TRAIN
       - Keep only patterns: N>=200, mean > 2x baseline, win_rate > 57%

  4. For each surviving train pattern, evaluate on TEST:
       - Patterns that work in TEST = real (or at least more likely to be)
       - Patterns that fail in TEST = curve-fit
       - Report top N by TEST-set net Sharpe

  5. Apply round-trip cost (default 30 bps).

Usage:
    python swing_grid_search.py
    python swing_grid_search.py --horizons 4w 8w     # subset of horizons
    python swing_grid_search.py --cost-bps 50
    python swing_grid_search.py --max-combos 4       # 4-feature combos (slow!)
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn  # noqa: E402

HORIZON_DAYS = {"2w": 10, "4w": 20, "6w": 30, "8w": 42, "12w": 60}
TRAIN_TEST_SPLIT = "2025-01-01"

# ─────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────
def compute_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    delta = closes.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame, horizons: dict) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    c = df["close"]
    df["ma50"]   = c.rolling(50).mean()
    df["ma200"]  = c.rolling(200).mean()
    df["rsi14"]  = compute_rsi(c, 14)
    df["high_52w"] = c.rolling(252).max()
    df["low_52w"]  = c.rolling(252).min()
    df["range_pos"]   = (c - df["low_52w"]) / (df["high_52w"] - df["low_52w"])
    df["dist_50ma"]   = c / df["ma50"] - 1
    df["dist_200ma"]  = c / df["ma200"] - 1
    df["dd_52w_high"] = c / df["high_52w"] - 1
    df["ma50_above_ma200"] = (df["ma50"] > df["ma200"]).astype(int)
    df["mom_1m"] = c.pct_change(21)
    df["mom_3m"] = c.pct_change(63)
    df["mom_6m"] = c.pct_change(126)
    # Acceleration: positive when 1m return outpaces 3m on a per-day basis
    df["mom_accel"] = df["mom_1m"]*3 - df["mom_3m"]
    df["vol_20d"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    df["vol_60d"] = c.pct_change().rolling(60).std() * np.sqrt(252)
    # Volume relative: today's $-vol vs 20d avg
    dvol = df["close"] * df["volume"]
    df["vol_ratio"] = dvol / dvol.rolling(20).mean()
    # Forward returns
    for h, n in horizons.items():
        df[f"fwd_{h}"] = c.shift(-n) / c - 1
    return df


def build_universe_table(conn, horizons: dict) -> pd.DataFrame:
    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM prices").fetchall()]

    # Pull SPY for relative-strength feature
    spy = pd.read_sql("""SELECT date, close FROM prices WHERE ticker='SPY'
                          ORDER BY date""", conn)
    if not spy.empty:
        spy["date"] = pd.to_datetime(spy["date"])
        spy = spy.sort_values("date").reset_index(drop=True)
        spy["spy_mom_3m"] = spy["close"].pct_change(63)
        spy_lookup = spy.set_index("date")["spy_mom_3m"]
    else:
        spy_lookup = pd.Series(dtype=float)

    print(f"  building features for {len(tickers)} tickers...")
    frames = []
    for i, t in enumerate(tickers, 1):
        df = pd.read_sql("""SELECT date, close, volume FROM prices WHERE ticker=?
                              ORDER BY date""", conn, params=(t,))
        if df.empty or len(df) < 260:
            continue
        df["date"] = pd.to_datetime(df["date"])
        df = build_features(df, horizons)
        df["ticker"] = t
        # relative strength vs SPY (3m)
        if not spy_lookup.empty:
            df["rs_vs_spy_3m"] = df["mom_3m"] - df["date"].map(spy_lookup)
        else:
            df["rs_vs_spy_3m"] = np.nan
        # Sample weekly
        df["week"] = df["date"].dt.to_period("W")
        weekly = df.groupby("week", as_index=False).tail(1)
        frames.append(weekly)
        if i % 100 == 0:
            print(f"    [{i}/{len(tickers)}]")
    if not frames:
        sys.exit("No price data found. Run `backtest.py` first to populate prices.")
    out = pd.concat(frames, ignore_index=True)
    print(f"  total weekly entries: {len(out):,}")
    print(f"  date range: {out['date'].min().date()} -> {out['date'].max().date()}")
    return out


# ─────────────────────────────────────────────────────────────────
# Grid search
# ─────────────────────────────────────────────────────────────────
# Each feature: list of (label, comparator, threshold) candidates
FEATURE_GRID = {
    "rsi14":          [("RSI<25", "<", 25), ("RSI<30", "<", 30), ("RSI<35", "<", 35),
                        ("RSI<45", "<", 45), ("RSI 30-50", "between", (30, 50)),
                        ("RSI>70", ">", 70), ("RSI 50-70", "between", (50, 70))],
    "range_pos":      [("low10", "<", 0.10), ("low25", "<", 0.25),
                        ("mid", "between", (0.40, 0.70)),
                        ("high80", ">", 0.80), ("high93", ">", 0.93), ("high97", ">", 0.97)],
    "dist_200ma":     [("below -10%", "<", -0.10), ("below 0%", "<", 0.0),
                        ("near 0%", "between", (-0.05, 0.05)),
                        ("above 0%", ">", 0.0), ("above 5%", ">", 0.05),
                        ("above 15%", ">", 0.15)],
    "dist_50ma":      [("below -5%", "<", -0.05), ("near 0%", "between", (-0.03, 0.03)),
                        ("above 5%", ">", 0.05)],
    "dd_52w_high":    [("near hi (>-3%)", ">", -0.03),
                        ("mild dip", "between", (-0.15, -0.05)),
                        ("deep dip", "between", (-0.30, -0.15)),
                        ("crash", "<", -0.30)],
    "mom_1m":         [("1m<-5%", "<", -0.05), ("1m>5%", ">", 0.05),
                        ("1m>10%", ">", 0.10)],
    "mom_3m":         [("3m<-10%", "<", -0.10), ("3m>5%", ">", 0.05),
                        ("3m>15%", ">", 0.15)],
    "mom_6m":         [("6m<-15%", "<", -0.15), ("6m>5%", ">", 0.05),
                        ("6m>20%", ">", 0.20), ("6m>40%", ">", 0.40)],
    "mom_accel":      [("accelerating", ">", 0.02), ("decelerating", "<", -0.02)],
    "vol_20d":        [("low vol (<25%)", "<", 0.25),
                        ("high vol (>45%)", ">", 0.45)],
    "vol_ratio":      [("vol surge >1.5x", ">", 1.5), ("vol surge >2x", ">", 2.0),
                        ("vol quiet <0.7x", "<", 0.70)],
    "rs_vs_spy_3m":   [("RS>+10%", ">", 0.10), ("RS<-10%", "<", -0.10)],
    "ma50_above_ma200":[("above 200d", "==", 1), ("below 200d", "==", 0)],
}


def apply_filter(df: pd.DataFrame, feature: str, comp: str, thr) -> pd.Series:
    s = df[feature]
    if comp == "<":
        return s < thr
    elif comp == ">":
        return s > thr
    elif comp == "==":
        return s == thr
    elif comp == "between":
        lo, hi = thr
        return s.between(lo, hi)
    return pd.Series(False, index=df.index)


def evaluate(df: pd.DataFrame, masks: list[pd.Series], horizon: str,
              cost_bps: float) -> dict:
    combined = masks[0]
    for m in masks[1:]:
        combined &= m
    sub = df[combined].dropna(subset=[f"fwd_{horizon}"])
    n = len(sub)
    if n < 30:
        return {"n": n, "mean": np.nan, "median": np.nan, "win": np.nan,
                "std": np.nan, "sharpe": np.nan, "net": np.nan}
    r = sub[f"fwd_{horizon}"]
    mean = r.mean()
    cost = cost_bps / 10000.0
    return {
        "n": n,
        "mean": mean,
        "median": r.median(),
        "win": (r > 0).mean(),
        "std": r.std(),
        "sharpe": mean / r.std() if r.std() > 0 else 0,
        "net": mean - cost,
    }


def search(train: pd.DataFrame, test: pd.DataFrame, horizon: str,
            max_combos: int, cost_bps: float, baseline_train: float,
            min_n_train: int = 200, min_n_test: int = 30,
            verbose: bool = True) -> list[dict]:
    """Try all 2- and 3-feature combinations from the grid. Keep patterns that:
       - have N>=min_n_train in TRAIN
       - mean > 1.5x baseline in TRAIN
       - win_rate > 0.55 in TRAIN
       Then evaluate on TEST and report.
    """
    features = list(FEATURE_GRID.keys())
    candidates_per_feature = {f: FEATURE_GRID[f] for f in features}

    survivors = []
    n_tested = 0
    for n_feats in range(2, max_combos + 1):
        for combo in itertools.combinations(features, n_feats):
            # Cartesian product of threshold choices across selected features
            choices = [candidates_per_feature[f] for f in combo]
            for thresholds in itertools.product(*choices):
                n_tested += 1
                masks = []
                desc = []
                for f, (label, comp, thr) in zip(combo, thresholds):
                    masks.append(apply_filter(train, f, comp, thr))
                    desc.append(f"{f} {label}")
                tr = evaluate(train, masks, horizon, cost_bps)
                if tr["n"] < min_n_train: continue
                if tr["mean"] < max(0.015, baseline_train * 1.5): continue
                if tr["win"] < 0.57: continue

                # Survived train filter — evaluate on test
                test_masks = []
                for f, (label, comp, thr) in zip(combo, thresholds):
                    test_masks.append(apply_filter(test, f, comp, thr))
                te = evaluate(test, test_masks, horizon, cost_bps)
                if te["n"] < min_n_test: continue
                survivors.append({
                    "desc": " AND ".join(desc),
                    "horizon": horizon,
                    "train_n": tr["n"], "train_mean": tr["mean"],
                    "train_win": tr["win"], "train_sharpe": tr["sharpe"],
                    "train_net": tr["net"],
                    "test_n": te["n"], "test_mean": te["mean"],
                    "test_win": te["win"], "test_sharpe": te["sharpe"],
                    "test_net": te["net"],
                })
    if verbose:
        print(f"    tested {n_tested:,} threshold combos at {horizon} horizon, "
              f"{len(survivors)} survived train filter")
    return survivors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", default=["4w", "8w", "12w"],
                    choices=list(HORIZON_DAYS.keys()))
    ap.add_argument("--cost-bps", type=float, default=30)
    ap.add_argument("--max-combos", type=int, default=3,
                    help="Max # features per combination (2=fast, 3=slower, 4=very slow)")
    ap.add_argument("--top", type=int, default=15,
                    help="Top patterns to display per horizon")
    args = ap.parse_args()

    horizons = {h: HORIZON_DAYS[h] for h in args.horizons}

    conn = get_conn()
    print("Building feature matrix...")
    entries = build_universe_table(conn, horizons)

    # train/test split
    entries["date"] = pd.to_datetime(entries["date"])
    train = entries[entries["date"] < TRAIN_TEST_SPLIT].copy()
    test  = entries[entries["date"] >= TRAIN_TEST_SPLIT].copy()
    print(f"\n  TRAIN: {len(train):,} rows  ({train['date'].min().date()} → {train['date'].max().date()})")
    print(f"  TEST : {len(test):,} rows  ({test['date'].min().date()} → {test['date'].max().date()})")

    print(f"\n  Cost assumption: {args.cost_bps} bps round-trip")
    print(f"  Max features per combo: {args.max_combos}")

    for h in horizons:
        # baseline on train
        s = train.dropna(subset=[f"fwd_{h}"])[f"fwd_{h}"]
        baseline = s.mean()
        print()
        print("=" * 90)
        print(f"  HORIZON: {h}  |  TRAIN baseline mean = {baseline:+.2%},  win = {(s>0).mean():.1%}")
        print("=" * 90)
        survivors = search(train, test, h, args.max_combos, args.cost_bps, baseline)
        if not survivors:
            print("  No patterns survived. Try widening filters or different horizon.")
            continue
        # Sort by TEST net return (out-of-sample!)
        survivors.sort(key=lambda r: r["test_net"], reverse=True)
        # Show top patterns
        print(f"\n  {'#':<3} {'PATTERN':<70} {'TR-N':>6} {'TR-MEAN':>8} {'TR-WIN':>7}"
              f" {'TE-N':>5} {'TE-MEAN':>8} {'TE-WIN':>7} {'TE-NET':>8}")
        for i, r in enumerate(survivors[:args.top], 1):
            print(f"  {i:<3} {r['desc'][:70]:<70} "
                  f"{r['train_n']:>6} {r['train_mean']:>+7.2%} {r['train_win']:>6.1%} "
                  f"{r['test_n']:>5} {r['test_mean']:>+7.2%} {r['test_win']:>6.1%} "
                  f"{r['test_net']:>+7.2%}")
        # Honesty check: how many show negative test return despite passing train filter?
        n_neg_test = sum(1 for r in survivors if r["test_net"] < 0)
        print(f"\n  {n_neg_test}/{len(survivors)} train-survivors had NEGATIVE test net return "
              f"(curve-fit rate: {n_neg_test/len(survivors):.1%})")

    conn.close()
    print("\nDone. Patterns ranked by OUT-OF-SAMPLE (test) net return.")
    print("Treat survivors with skepticism: even with train/test split, multiple")
    print("testing can produce false positives. Cross-check any pattern you deploy.")


if __name__ == "__main__":
    main()
