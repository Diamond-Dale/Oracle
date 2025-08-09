"""Download US-listed (NYSE/NASDAQ/other) symbols into a text file."""
import sys, io, requests, pandas as pd

def main(out_path: str):
    n = requests.get("https://datahub.io/core/nyse-other-listings/r/nyse-listed.csv", timeout=45)
    o = requests.get("https://datahub.io/core/nyse-other-listings/r/other-listed.csv", timeout=45)
    n.raise_for_status(); o.raise_for_status()

    df1 = pd.read_csv(io.StringIO(n.text))
    df2 = pd.read_csv(io.StringIO(o.text))

    s1 = df1.rename(columns={"ACT Symbol": "Symbol"})["Symbol"].dropna().astype(str)
    s2 = df2.rename(columns={"ACT Symbol": "Symbol", "Test Issue": "Test"})[["Symbol", "Test"]]
    s2 = s2.loc[s2["Test"].astype(str).str.upper() != "Y", "Symbol"]

    all_syms = pd.concat([s1, s2], ignore_index=True).astype(str).str.upper().str.strip().unique().tolist()
    all_syms = sorted(all_syms)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_syms))
    print(f"Wrote {len(all_syms)} symbols to {out_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/generate_us_listed_tickers.py out.txt")
        raise SystemExit(2)
    main(sys.argv[1])
