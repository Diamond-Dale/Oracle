"""Download current S&P 500 symbols to a text file (one per line)."""
import sys, io, requests, pandas as pd

def main(out_path: str):
    url = "https://datahub.io/core/s-and-p-500-companies/r/constituents.csv"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    syms = sorted(df["Symbol"].dropna().astype(str).str.upper().unique().tolist())
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(syms))
    print(f"Wrote {len(syms)} symbols to {out_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/generate_sp500_list.py out.txt")
        raise SystemExit(2)
    main(sys.argv[1])
