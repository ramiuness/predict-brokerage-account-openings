"""
Build data/brokerage.csv: weekly (Mon-anchored) account-opening series with per-region and
per-age-group counts, promotional-event step dummies, marketing-campaign theme features,
and 1-week-lagged market/macro signals (sentiment, fed funds, vix, and weekly-mean daily
returns for sp500/tsx/btc/ndx/xeg/sox). reg_*/age_* each sum to n_openings per week.
"""
import re
import warnings
from pathlib import Path
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parent.parent / "data"
OUT  = DATA / "brokerage.csv"

# ------------------------------------------------------------------ #
# 1. WEEKLY ACCOUNT OPENINGS  (one opening event per client)
# ------------------------------------------------------------------ #
eq = pd.read_excel(DATA / "Ouverture_info.xlsx", sheet_name="Equity",
                   usecols=["CLIENT_ID", "ouverture_date"], parse_dates=["ouverture_date"])
eq = eq.sort_values("ouverture_date").drop_duplicates("CLIENT_ID", keep="first")

week_of = eq["ouverture_date"].dt.to_period("W-SUN").dt.start_time   # Monday of each ISO week
counts  = week_of.value_counts().sort_index()

spine = pd.date_range(counts.index.min(), counts.index.max(), freq="W-MON")  # gap-free spine
wk = pd.DataFrame({"week_start": spine})
wk["n_openings"] = wk["week_start"].map(counts).fillna(0).astype(int)
wk["week_end"]   = wk["week_start"] + pd.Timedelta(days=6)
iso = wk["week_start"].dt.isocalendar()
wk["iso_year"], wk["iso_week"] = iso["year"].values, iso["week"].values
wk = wk[["week_start", "week_end", "iso_year", "iso_week", "n_openings"]]
series_end = wk["week_end"].max()

# ------------------------------------------------------------------ #
# 1b. DEMOGRAPHIC BREAKDOWN  (region & age-group counts per week)
#     Date comes from 'Equity'; region/groupe_age from 'Opening', joined on client id.
#     Unknowns get their own column so each block sums to n_openings.
# ------------------------------------------------------------------ #
op = pd.read_excel(DATA / "Ouverture_info.xlsx", sheet_name="Opening",
                   usecols=["Client_ID", "groupe_age", "region"])
op = op.drop_duplicates("Client_ID", keep="first")

demo = eq.merge(op, left_on="CLIENT_ID", right_on="Client_ID", how="left")
demo["week_start"] = demo["ouverture_date"].dt.to_period("W-SUN").dt.start_time
demo["region"]     = demo["region"].fillna("unknown")
demo["groupe_age"] = demo["groupe_age"].fillna("unknown")

region_map = {"QC": "reg_qc", "ON": "reg_on", "Reste du Canada": "reg_rest", "unknown": "reg_unknown"}
age_map    = {"18-34": "age_18_34", "35-49": "age_35_49", "50-64": "age_50_64",
              "65+": "age_65p", "unknown": "age_unknown"}
reg_cols = ["reg_qc", "reg_on", "reg_rest", "reg_unknown"]
age_cols = ["age_18_34", "age_35_49", "age_50_64", "age_65p", "age_unknown"]

reg_ct = (pd.crosstab(demo["week_start"], demo["region"].map(region_map))
            .reindex(columns=reg_cols, fill_value=0))
age_ct = (pd.crosstab(demo["week_start"], demo["groupe_age"].map(age_map))
            .reindex(columns=age_cols, fill_value=0))

for c in reg_cols:
    wk[c] = wk["week_start"].map(reg_ct[c]).fillna(0).astype(int)
for c in age_cols:
    wk[c] = wk["week_start"].map(age_ct[c]).fillna(0).astype(int)

assert (wk[reg_cols].sum(axis=1) == wk["n_openings"]).all(), "region breakdown != n_openings"
assert (wk[age_cols].sum(axis=1) == wk["n_openings"]).all(), "age breakdown != n_openings"

# ------------------------------------------------------------------ #
# 2. PROMOTIONAL EVENTS  (step dummies: on from the launch week onward)
# ------------------------------------------------------------------ #
# NB: real launch dates have been replaced with neutral anonymized placeholders
# (see README "Data"). The committed brokerage.csv/design_matrix.csv retain the
# original step locations; a rerun from these placeholders will differ.
events = {
    "promo_evt_1": "2021-01-01",
    "promo_evt_2": "2019-01-01",
    "promo_evt_3": "2021-07-01",
    "promo_evt_4": "2023-07-01",
}
for col, d in events.items():
    wk[col] = (wk["week_end"] >= pd.Timestamp(d)).astype(int)

# ------------------------------------------------------------------ #
# 3. MARKETING CAMPAIGNS -> THEME FEATURES
#    Reconstruct windows (year from the label, month/day from the date cells, end rolled
#    into next year if it precedes the start), map to fixed theme attrs, propagate to weeks.
# ------------------------------------------------------------------ #
mk = pd.read_excel(DATA / "file-marketing.xlsx", sheet_name="marketing")
label2col = {"2026": "camp_2026", "2025 (Main Campaign)": "camp_2025_main",
             "2025 (Ongoing Strategy)": "camp_2025_ongoing", "2024": "camp_2024",
             "2023": "camp_2023", "2022": "camp_2022"}

windows = {}
for _, r in mk.iterrows():
    y = int(re.search(r"(20\d{2})", str(r["Campaign"])).group(1))
    s = pd.Timestamp(r["Start Date"])
    start = pd.Timestamp(year=y, month=s.month, day=s.day)
    if isinstance(r["End Date"], str):              # "Ongoing"
        end = series_end
    else:
        e  = pd.Timestamp(r["End Date"])
        ey = y if (e.month, e.day) >= (s.month, s.day) else y + 1
        end = pd.Timestamp(year=ey, month=e.month, day=e.day)
    windows[label2col[str(r["Campaign"])]] = (start, end)

# weekly active-matrix (a week is active for a campaign if it overlaps the window)
camp_cols = list(windows)
active = pd.DataFrame(
    {c: ((wk["week_start"] <= end) & (wk["week_end"] >= start)).astype(int)
     for c, (start, end) in windows.items()}
)

# fixed theme attributes per campaign (parsed from the Key Target / Positioning text)
attr = pd.DataFrame({
    "tgt_affluent":      {"camp_2022":0,"camp_2023":0,"camp_2024":0,"camp_2025_ongoing":0,"camp_2025_main":0,"camp_2026":1},
    "tgt_self_directed": {"camp_2022":0,"camp_2023":0,"camp_2024":1,"camp_2025_ongoing":0,"camp_2025_main":0,"camp_2026":0},
    "tgt_general":       {"camp_2022":1,"camp_2023":1,"camp_2024":0,"camp_2025_ongoing":1,"camp_2025_main":1,"camp_2026":0},
    "geo_outside_qc":    {"camp_2022":0,"camp_2023":0,"camp_2024":1,"camp_2025_ongoing":0,"camp_2025_main":0,"camp_2026":1},
    "channel_digital":   {"camp_2022":0,"camp_2023":0,"camp_2024":0,"camp_2025_ongoing":1,"camp_2025_main":0,"camp_2026":1},
    "scale":             {"camp_2022":2,"camp_2023":2,"camp_2024":3,"camp_2025_ongoing":1,"camp_2025_main":1,"camp_2026":2},  # Low1/Med2/Large3
}).reindex(camp_cols)

C = active[camp_cols].values
for theme in attr.columns:
    wk["mkt_" + theme] = (C * attr[theme].values).max(axis=1)   # max/OR across active campaigns

# ------------------------------------------------------------------ #
# 4. NEWS SENTIMENT  (week-ending = last daily value in the Mon-Sun week)
# ------------------------------------------------------------------ #
sent = pd.read_excel(DATA / "news_sentiment_data.xlsx", sheet_name="Data").sort_values("date")
sent["date"] = pd.to_datetime(sent["date"])
sent_eow = sent.groupby(sent["date"].dt.to_period("W-SUN").dt.start_time)["News Sentiment"].last()
wk["news_sentiment_eow"] = wk["week_start"].map(sent_eow)

# ------------------------------------------------------------------ #
# 5. FED FUNDS  (monthly rate in effect as of each week end; as-of backward join from FRED)
# ------------------------------------------------------------------ #
FRED_FEDFUNDS = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS"
fed = pd.read_csv(FRED_FEDFUNDS, parse_dates=["observation_date"]).sort_values("observation_date")
wk = pd.merge_asof(wk.sort_values("week_end"),
                   fed.rename(columns={"FEDFUNDS": "fed_funds_eow"}),
                   left_on="week_end", right_on="observation_date", direction="backward")
wk = wk.drop(columns=["observation_date"]).sort_values("week_start").reset_index(drop=True)

# ------------------------------------------------------------------ #
# 6. MARKET DATA  (daily series collapsed to the Mon-Sun week, mapped by week_start)
# ------------------------------------------------------------------ #
# VIX: weekly mean of daily closes
vix = pd.read_csv(DATA / "VIX_History.csv")
vix["DATE"] = pd.to_datetime(vix["DATE"], format="%m/%d/%Y")
vix_wk = vix.groupby(vix["DATE"].dt.to_period("W-SUN").dt.start_time)["CLOSE"].mean()
wk["vix_avg"] = wk["week_start"].map(vix_wk)

# indices/ETFs: weekly mean of daily simple returns (yfinance, started early for a prior close)
ret_tickers = {
    "sp500_ret_avg": "^GSPC",      # S&P 500
    "tsx_ret_avg":   "^GSPTSE",    # S&P/TSX Composite
    "btc_ret_avg":   "BTC-USD",    # Bitcoin
    "ndx_ret_avg":   "^NDX",       # Nasdaq-100
    "xeg_ret_avg":   "XEG.TO",     # S&P/TSX Capped Energy (ETF proxy)
    "sox_ret_avg":   "^SOX",       # Philadelphia Semiconductor index
}
for col, tk in ret_tickers.items():
    px = yf.download(tk, start="2014-12-01", auto_adjust=False,
                     progress=False)["Close"].squeeze("columns").sort_index()
    r  = px.pct_change()
    r_wk = r.groupby(r.index.to_period("W-SUN").start_time).mean()
    wk[col] = wk["week_start"].map(r_wk)

# ------------------------------------------------------------------ #
# 6b. LAG MARKET/MACRO SIGNALS BY 1 WEEK  (past predicts future; first week -> NaN)
# ------------------------------------------------------------------ #
lag_cols = ["news_sentiment_eow", "fed_funds_eow", "vix_avg",
            "sp500_ret_avg", "tsx_ret_avg", "btc_ret_avg",
            "ndx_ret_avg", "xeg_ret_avg", "sox_ret_avg"]
for c in lag_cols:
    wk[c + "_lag1"] = wk[c].shift(1)
wk = wk.drop(columns=lag_cols)

# ------------------------------------------------------------------ #
# 7. WRITE
# ------------------------------------------------------------------ #
wk.to_csv(OUT, index=False)
print(f"wrote {OUT}: {wk.shape[0]} weeks x {wk.shape[1]} cols")
print(list(wk.columns))
