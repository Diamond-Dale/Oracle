import argparse, sys, json
import pandas as pd
from .config import Config
from .forecast_engine import ForecastEngine

def load_tickers_from_file(path: str):
    syms = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            for tok in line.replace(",", " ").split():
                tok = tok.strip().upper()
                if tok:
                    syms.append(tok)
    return sorted(set(syms))

def cmd_forecast(args):
    tickers = []
    if args.tickers_file:
        tickers = load_tickers_from_file(args.tickers_file)
    if args.tickers:
        tickers.extend([t.strip().upper() for t in args.tickers])
    tickers = sorted(set(tickers)) or ["AAPL","MSFT","GOOG"]

    cfg = Config(horizon_days=args.horizon, buy_threshold=args.buy_threshold, min_confidence_for_buy=args.min_conf)
    eng = ForecastEngine(cfg)

    rows = []
    for t in tickers:
        try:
            fc = eng.forecast_ticker(t)
            rows.append({
                "ticker": fc.ticker,
                "last_close": fc.last_close,
                "predicted_price": fc.predicted_price,
                "predicted_change": fc.predicted_change,
                "confidence": fc.confidence,
                "signal": fc.signal,
            })
        except Exception:
            pass
    df = pd.DataFrame(rows)
    if df.empty:
        print("No forecasts produced.")
        return 1

    # Top filtering
    if args.top is not None:
        buys = df[(df["signal"]=="BUY") & (df["predicted_change"] >= cfg.buy_threshold)]
        df = buys.sort_values(["confidence","predicted_change"], ascending=[False, False]).head(args.top)

    # Export
    if args.export_csv:
        df.to_csv(args.export_csv, index=False)
    if args.export_json:
        df.to_json(args.export_json, orient="records")

    # Print
    if not df.empty:
        # Pretty print
        dfp = df.copy()
        dfp["predicted_change_%"] = (100*dfp["predicted_change"]).round(2)
        dfp = dfp.drop(columns=["predicted_change"])
        print(dfp.to_string(index=False))
    else:
        print("No BUY signals meet the thresholds.")
    return 0

def cmd_backtest(args):
    # Lightweight placeholder route using forecast output only
    cfg = Config(horizon_days=args.horizon, buy_threshold=args.buy_threshold, min_confidence_for_buy=args.min_conf)
    eng = ForecastEngine(cfg)

    tickers = []
    if args.tickers_file:
        tickers = load_tickers_from_file(args.tickers_file)
    if args.tickers:
        tickers.extend([t.strip().upper() for t in args.tickers])
    tickers = sorted(set(tickers)) or ["AAPL","MSFT","GOOG"]

    # Simple stats based on current predictions (no forward labels here)
    rows = []
    for t in tickers:
        try:
            fc = eng.forecast_ticker(t)
            rows.append(fc.predicted_change)
        except Exception:
            pass
    if not rows:
        print("No data for backtest placeholder.")
        return 0
    import numpy as np
    arr = np.array(rows)
    print(f"avg_sign: {np.sign(arr).mean():.4f}")  # crude
    print(f"avg_predicted_change: {arr.mean():.4f}")
    return 0

def run_cli(argv=None):
    p = argparse.ArgumentParser(description="ORACLE v2 forecasting CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("forecast", help="Generate forecasts")
    f.add_argument("--tickers", nargs="*", default=None)
    f.add_argument("--tickers-file", default=None)
    f.add_argument("--top", type=int, default=10)
    f.add_argument("--horizon", type=int, default=3)
    f.add_argument("--buy-threshold", type=float, default=0.005)
    f.add_argument("--min-conf", type=float, default=0.55)
    f.add_argument("--export-csv", default=None)
    f.add_argument("--export-json", default=None)
    f.set_defaults(func=cmd_forecast)

    b = sub.add_parser("backtest", help="Run backtest (placeholder)")
    b.add_argument("--tickers", nargs="*", default=None)
    b.add_argument("--tickers-file", default=None)
    b.add_argument("--horizon", type=int, default=3)
    b.add_argument("--buy-threshold", type=float, default=0.005)
    b.add_argument("--min-conf", type=float, default=0.55)
    b.set_defaults(func=cmd_backtest)

    args = p.parse_args(argv)
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(run_cli())
