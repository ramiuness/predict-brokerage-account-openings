"""
Build data/design_matrix.csv (model-ready features) from data/brokerage.csv + the daily
commodity-macro panel: Fourier seasonality, calendar dummies, z-scored macro lags,
one-hot marketing intensity, and z-scored lagged commodity macros.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent.parent / "data"
BROKERAGE   = DATA / "brokerage.csv"
MACRO_PANEL = DATA / "macro_panel_daily.csv"
OUT         = DATA / "design_matrix.csv"

# macro/market signals already lagged 1 week in brokerage.csv
MACRO_COLS = ["news_sentiment_eow_lag1", "fed_funds_eow_lag1", "vix_avg_lag1",
              "sp500_ret_avg_lag1", "tsx_ret_avg_lag1", "btc_ret_avg_lag1",
              "ndx_ret_avg_lag1", "xeg_ret_avg_lag1", "sox_ret_avg_lag1"]

# drop VIXCLS (≈ vix_avg_lag1), DGS10 (≈ fed_funds_eow_lag1), BAMLH0A0HYM2 (starts 2023-05)
DROP_MACRO_PREFIXES = ("VIXCLS", "DGS10", "BAMLH0A0HYM2")

OUT_COLS = (
    ["week_end", "n_openings",
     "sin_1", "cos_1", "sin_2", "cos_2", "sin_3", "cos_3",
     "seas_year_end", "jan_effect", "feb_effect"]
    + MACRO_COLS
    + ["promo_evt_4", "mkt_scale_1_lag1", "mkt_scale_2_lag1", "mkt_scale_3_lag1"]
    + ["DCOILWTICO_level_lag1", "DHHNGSP_level_lag1", "T5YIFR_level_lag1",
       "DCOILWTICO_innov_lag1", "DHHNGSP_innov_lag1", "T5YIFR_innov_lag1"]
)


def add_fourier(data, K=3):
    """Annual Fourier harmonics (period 52) plus a year-end dummy."""
    w = data["iso_week"].to_numpy()
    for k in range(1, K + 1):
        data[f"sin_{k}"] = np.sin(2 * np.pi * k * w / 52.0)
        data[f"cos_{k}"] = np.cos(2 * np.pi * k * w / 52.0)
    data["seas_year_end"] = (data["iso_week"] >= 52).astype(int)
    return data


def build_calendar_dummies(dates):
    """tfsa_jan (January) and rrsp_crunch (Feb 1 -> RRSP deadline, day 60 rolled off weekends)."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    yr = dates.dt.year
    deadline = pd.to_datetime(yr.astype(str) + "-01-01") + pd.Timedelta(days=59)
    wd = deadline.dt.weekday
    deadline = deadline + pd.to_timedelta(
        wd.map({5: 2, 6: 1}).fillna(0).astype(int), unit="D")
    feb1 = pd.to_datetime(yr.astype(str) + "-02-01")
    return pd.DataFrame({
        "tfsa_jan":    (dates.dt.month == 1).astype(int),
        "rrsp_crunch": ((dates >= feb1) & (dates <= deadline)).astype(int),
    })


def weekly_commodity_macro(panel_path=MACRO_PANEL):
    """Daily commodity-macro panel -> lagged Mon-Sun weekly features (level=last+ffill, innov=mean)."""
    macro_daily = pd.read_csv(panel_path, parse_dates=["date"]).sort_values("date")
    macro_daily = macro_daily.drop(
        columns=[c for c in macro_daily.columns if c.startswith(DROP_MACRO_PREFIXES)])

    wk = macro_daily["date"].dt.to_period("W-SUN")
    level_cols = [c for c in macro_daily.columns if c.endswith("_level")]
    innov_cols = [c for c in macro_daily.columns if c.endswith("_innov")]
    macro_wk = pd.concat([
        macro_daily.groupby(wk)[level_cols].last(),
        macro_daily.groupby(wk)[innov_cols].mean(),
    ], axis=1)
    macro_wk[level_cols] = macro_wk[level_cols].ffill()

    macro_wk = macro_wk.shift(1).add_suffix("_lag1")
    macro_wk["week_end"] = (
        macro_wk.index.start_time + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    return macro_wk


def build(brokerage_path=BROKERAGE, panel_path=MACRO_PANEL):
    data = pd.read_csv(brokerage_path)
    data.dropna(inplace=True)

    data = add_fourier(data, K=3)
    _cal = build_calendar_dummies(data["week_end"].values)
    data["tfsa_jan"]    = _cal["tfsa_jan"].values
    data["rrsp_crunch"] = _cal["rrsp_crunch"].values

    scaler = StandardScaler().set_output(transform="pandas")
    macro_scaled = scaler.fit_transform(data[MACRO_COLS])
    encoder = OneHotEncoder(sparse_output=False)
    mkt_scale_dummies = pd.DataFrame(
        encoder.fit_transform(data[["mkt_scale"]]),
        columns=encoder.get_feature_names_out(["mkt_scale"]))

    # NB: the reset-index join offsets mkt_scale_* by a row and drops the last week;
    # reproduced verbatim (BIC drops every mkt_scale covariate anyway).
    model_input = (
        data.loc[:, ["week_end", "n_openings", "promo_evt_4",
                     "sin_1", "cos_1", "sin_2", "cos_2", "sin_3", "cos_3",
                     "seas_year_end", "tfsa_jan", "rrsp_crunch"]]
            .join(mkt_scale_dummies)
            .join(macro_scaled)
            .rename(columns={"tfsa_jan": "jan_effect", "rrsp_crunch": "feb_effect",
                             "mkt_scale_1": "mkt_scale_1_lag1",
                             "mkt_scale_2": "mkt_scale_2_lag1",
                             "mkt_scale_3": "mkt_scale_3_lag1"})
            .dropna()
            .loc[:, [c for c in OUT_COLS if not c.startswith(("DCOILWTICO", "DHHNGSP", "T5YIFR"))]]
    )

    macro_wk = weekly_commodity_macro(panel_path)
    new_cols = [c for c in macro_wk.columns if c != "week_end"]
    model_input = model_input.drop(columns=[c for c in new_cols if c in model_input.columns],
                                   errors="ignore")
    model_input = model_input.merge(macro_wk, on="week_end", how="left")
    sc = StandardScaler().set_output(transform="pandas")
    model_input[new_cols] = sc.fit_transform(model_input[new_cols])

    return model_input.loc[:, OUT_COLS]


def main():
    design = build()
    design.to_csv(OUT)
    print(f"wrote {OUT}: {design.shape[0]} weeks x {design.shape[1]} cols")
    print(list(design.columns))


if __name__ == "__main__":
    main()
