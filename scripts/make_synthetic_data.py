"""
Regenerate the sensitive raw inputs with SYNTHETIC, seeded stand-ins:
  - data/Ouverture_info.xlsx  (individual-level per-client records)
  - data/file-marketing.xlsx  (confidential commercial campaign info)

The real Ouverture_info.xlsx held per-client records (CLIENT_ID + opening dates +
region/age + equity brackets) and was committed by mistake. This script replaces it
with synthetic data that preserves the schema and category structure the pipeline
relies on, but contains NO real client records:

  - file name, sheet names ("Equity", "Opening"), column names, column order, dtypes
  - the ouverture_date span and the equity/deposit date sub-spans
  - the categorical domains: region {QC, ON, Reste du Canada},
    groupe_age {18-34, 35-49, 50-64, 65+}, and the equity brackets
  - the per-sheet row counts, the join keys (CLIENT_ID <-> Client_ID), the fact that
    a handful of Equity clients have no Opening row (-> reg_unknown / age_unknown),
    and the null patterns
  - the pipeline invariant that, per week, the region block and the age block each
    sum to n_openings (this holds by construction: every client maps to exactly one
    region and one age category, with "unknown" filling any gap -- see
    src/build_weekly_dataset.py)

For file-marketing.xlsx the schema the pipeline relies on is preserved -- the two sheets
("marketing", "event"), the column names/dtypes, the six exact Campaign labels and the
"Ongoing" End-Date sentinel that src/build_weekly_dataset.py and src/model.R match on, and
the Scale domain {Low, Medium, Large}. The real campaign dates, scale assignments,
positioning text, and event descriptions are replaced with synthetic stand-ins.

Output is fully determined by SEED. Synthetic openings/campaigns are drawn independently of
the real data, so the resulting counts differ from the committed aggregates -- that is
intended; the committed data/brokerage.csv and data/design_matrix.csv are the real
artifacts and are left untouched.

Run:  python scripts/make_synthetic_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20260618
DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "Ouverture_info.xlsx"
OUT_MK = DATA / "file-marketing.xlsx"

# ---- structural metadata mirrored from the real file (counts/ranges/domains only) ----
ID_MAX = 202598                 # client ids drawn from 1..ID_MAX
N_EQ_UNIQUE = 190598            # distinct clients in Equity
N_EQ_ROWS = 190599              # Equity rows (1 duplicated CLIENT_ID, dropped downstream)
N_OP_UNIQUE = 190517            # distinct clients in Opening (all also in Equity)
N_OP_ROWS = 190518              # Opening rows (1 duplicated Client_ID)

OUV_START, OUV_END = "2015-01-02", "2026-05-27"   # ouverture_date span
EQ_START, EQ_END = "2023-08-15", "2026-05-27"     # equite_latest / first_deposit span
DAYS_MAX = 4106                                    # days_before_first_deposit max

N_EQUITE_NULL = 64294           # rows with NaT equite_latest_date  (== bracket nulls)
N_DEPOSIT_NULL = 67163          # rows with NaT first_deposit_date  (== days nulls)
N_AGE_NULL = 8343               # Opening rows with missing groupe_age

EQUITE_BRACKETS = ["50K-99.9K", "0", "1K-4.9K", "100K-249.9K", "25K-49.9K",
                   "250K-499.9K", "5K-9.9K", "1-999", "10K-24.9K", "500K-999.9K", "1M+"]
GROUPE_AGE = ["18-34", "35-49", "50-64", "65+"]
REGION = ["QC", "ON", "Reste du Canada"]
NB_OUV_MAX = 18

# ---- file-marketing.xlsx structure (labels/sentinels kept; values synthesized) ----
# Campaign labels are kept verbatim: build_weekly_dataset.py and model.R match on the
# embedded 20xx year and the exact label, and on the "Ongoing" End-Date sentinel.
CAMPAIGNS = ["2026", "2025 (Main Campaign)", "2025 (Ongoing Strategy)", "2024", "2023", "2022"]
ONGOING_LABEL = "2025 (Ongoing Strategy)"   # the one row whose End Date is the "Ongoing" sentinel
SCALE_DOMAIN = ["Low", "Medium", "Large"]
EVENT_CATEGORIES = ["Pricing", "Produit/Pricing", "Produit", "Partenariat / entente"]


def _rand_dates(rng, start, end, n):
    """n uniform random datetimes in [start, end] (day resolution)."""
    lo = pd.Timestamp(start).value // 10**9 // 86400
    hi = pd.Timestamp(end).value // 10**9 // 86400
    days = rng.integers(lo, hi + 1, size=n)
    return pd.to_datetime(days * 86400 * 10**9)


def build_equity(rng, equity_ids):
    n = N_EQ_ROWS
    # one duplicated id, then shuffle row order
    ids = np.append(equity_ids, rng.choice(equity_ids))
    rng.shuffle(ids)

    ouverture = _rand_dates(rng, OUV_START, OUV_END, n)

    equite_date = _rand_dates(rng, EQ_START, EQ_END, n)
    eq_null = rng.permutation(n)[:N_EQUITE_NULL]          # equite_latest_date / bracket missing together
    equite_date = pd.Series(equite_date); equite_date[eq_null] = pd.NaT
    bracket = pd.Series(rng.choice(EQUITE_BRACKETS, size=n), dtype=object)
    bracket[eq_null] = np.nan

    deposit_date = _rand_dates(rng, EQ_START, EQ_END, n)
    days_before = rng.integers(0, DAYS_MAX + 1, size=n).astype(float)
    dep_null = rng.permutation(n)[:N_DEPOSIT_NULL]        # first_deposit_date / days missing together
    deposit_date = pd.Series(deposit_date); deposit_date[dep_null] = pd.NaT
    days_before = pd.Series(days_before); days_before[dep_null] = np.nan

    return pd.DataFrame({
        "ouverture_date": ouverture,
        "equite_latest_date": equite_date.values,
        "first_deposit_date": deposit_date.values,
        "days_before_first_deposit": days_before.values,
        "CLIENT_ID": ids.astype("int64"),
        "equite_latest_bracket": bracket.values,
    })


def build_opening(rng, opening_ids):
    n = N_OP_ROWS
    ids = np.append(opening_ids, rng.choice(opening_ids))   # one duplicated id
    rng.shuffle(ids)

    # nb_ouvertures_de_comptes: integer counts in 1..NB_OUV_MAX, skewed toward 1
    nb = rng.geometric(p=0.6, size=n)
    nb = np.clip(nb, 1, NB_OUV_MAX).astype("int64")

    age = pd.Series(rng.choice(GROUPE_AGE, size=n), dtype=object)
    age[rng.permutation(n)[:N_AGE_NULL]] = np.nan

    region = pd.Series(rng.choice(REGION, size=n), dtype=object)

    return pd.DataFrame({
        "nb_ouvertures_de_comptes": nb,
        "groupe_age": age.values,
        "region": region.values,
        "Client_ID": ids.astype("int64"),
    })


def build_marketing(rng):
    """Synthetic 'marketing' sheet: real labels/sentinels kept, dates/scale/text synthesized."""
    rows = []
    for camp in CAMPAIGNS:
        # month/day are all the pipeline uses (year is rebuilt from the label); avoid Feb 29
        start = pd.Timestamp(year=2024, month=int(rng.integers(1, 13)), day=int(rng.integers(1, 29)))
        if camp == ONGOING_LABEL:
            end = "Ongoing"
        else:
            end = pd.Timestamp(year=2024, month=int(rng.integers(1, 13)), day=int(rng.integers(1, 29)))
        rows.append({
            "Campaign": camp,
            "Start Date": start,
            "End Date": end,
            "Scale": SCALE_DOMAIN[int(rng.integers(0, len(SCALE_DOMAIN)))],
            "Key Target / Positioning": "Synthetic placeholder - real positioning text removed",
        })
    return pd.DataFrame(rows, columns=["Campaign", "Start Date", "End Date", "Scale",
                                       "Key Target / Positioning"])


def build_event(rng):
    """Synthetic 'event' sheet: schema preserved, descriptions synthesized (not read by the
    Python build; used only as visual vlines in a committed-real figure)."""
    n = len(EVENT_CATEGORIES)
    dates = pd.Series(_rand_dates(rng, "2019-01-01", "2024-12-31", n)).sort_values().reset_index(drop=True)
    return pd.DataFrame({
        "Date": dates,
        "Catégorie": EVENT_CATEGORIES,
        "Evénement": [f"Synthetic event {i + 1}" for i in range(n)],
        "Description": ["Synthetic placeholder - real event description removed"] * n,
    })


def main():
    rng = np.random.default_rng(SEED)

    equity_ids = rng.choice(ID_MAX, size=N_EQ_UNIQUE, replace=False).astype("int64") + 1
    # Opening clients are a subset of Equity clients (the rest -> reg_unknown / age_unknown)
    opening_ids = rng.choice(equity_ids, size=N_OP_UNIQUE, replace=False)

    equity = build_equity(rng, equity_ids)
    opening = build_opening(rng, opening_ids)

    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        equity.to_excel(xw, sheet_name="Equity", index=False)
        opening.to_excel(xw, sheet_name="Opening", index=False)

    print(f"wrote {OUT}")
    print(f"  Equity : {len(equity)} rows, {equity['CLIENT_ID'].nunique()} unique CLIENT_ID")
    print(f"  Opening: {len(opening)} rows, {opening['Client_ID'].nunique()} unique Client_ID")

    marketing = build_marketing(rng)
    event = build_event(rng)
    with pd.ExcelWriter(OUT_MK, engine="openpyxl") as xw:
        event.to_excel(xw, sheet_name="event", index=False)
        marketing.to_excel(xw, sheet_name="marketing", index=False)

    print(f"wrote {OUT_MK}")
    print(f"  marketing: {len(marketing)} rows, event: {len(event)} rows")


if __name__ == "__main__":
    main()
