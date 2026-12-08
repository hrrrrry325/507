"""Estimate first-observed headphone buying in cohorts defined before each quarter.

Run with python acquisition.py from any directory. Only aggregate tables are saved.
"""

import argparse
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
STATES = sorted(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS "
    "MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
)
FIRST_COHORT = pd.Period("2019Q1", freq="Q")
TEST_START = pd.Period("2020Q3", freq="Q")
FINAL = pd.Period("2022Q4", freq="Q")
MIN_PROSPECTS = 30
ORDER_COLUMNS = {
    "Order Date": "date",
    "Survey ResponseID": "buyer",
    "Shipping Address State": "state",
    "Category": "category",
    "Quantity": "quantity",
}
# In an exact tie on the nine-quarter mean, prefer the earlier method listed here.
RULE_COLUMNS = {"volume": "trailing_units", "raw": "raw_rate", "median": "median_rate"}


def read_history(path):
    """Read orders strictly before the unscored forecast quarter."""
    orders = pd.read_csv(path, usecols=list(ORDER_COLUMNS)).rename(columns=ORDER_COLUMNS)
    orders["date"] = pd.to_datetime(orders["date"], errors="raise")
    if orders["date"].isna().any():
        raise ValueError("An order is missing its date.")
    audit = {
        "source_orders": len(orders),
        "source_min_date": orders["date"].min().date().isoformat(),
        "orders_before_2018": int((orders["date"] < "2018-01-01").sum()),
    }
    orders = orders.loc[orders["buyer"].notna() & orders["date"].lt(FINAL.start_time)].copy()
    orders["state"] = orders["state"].str.strip().str.upper()
    orders["quarter"] = orders["date"].dt.to_period("Q")
    headphones = orders.loc[orders["category"].eq("HEADPHONES")].copy()
    quantities = pd.to_numeric(headphones["quantity"], errors="raise")
    if (quantities.isna() | (quantities <= 0) | (quantities % 1 != 0)).any():
        raise ValueError("Headphone quantities should be positive whole numbers.")
    headphones["quantity"] = quantities.astype("int64")
    # Include every identifiable headphone order, even if its shipping state is missing.
    first_purchase = headphones.groupby("buyer")["quarter"].min()
    valid_state = orders["state"].isin(STATES)
    us_orders = orders.loc[valid_state, ["buyer", "quarter", "date", "state"]]
    # Once sorted, taking the first buyer record in any window resolves same-date
    # address ties by state code without consulting future address information.
    locations = (
        us_orders.sort_values(["date", "state"], ascending=[False, True])
        .drop_duplicates(["buyer", "quarter"])
    )
    us_headphones = headphones.loc[headphones["state"].isin(STATES)]
    volume = us_headphones.groupby(["quarter", "state"])["quantity"].sum()
    audit.update({
        "identifiable_orders_before_cutoff_any_address": len(orders),
        "valid_state_orders_before_cutoff": int(valid_state.sum()),
        "distinct_buyers_valid_state_orders": int(us_orders["buyer"].nunique()),
        "valid_state_orders_missing_category": int(orders.loc[valid_state, "category"].isna().sum()),
        "headphone_orders_any_address": len(headphones),
        "distinct_headphone_buyers_any_address": int(first_purchase.size),
        "headphone_orders_valid_states": len(us_headphones),
        "headphone_units_valid_states": int(us_headphones["quantity"].sum()),
        "headphone_orders_outside_valid_states": len(headphones) - len(us_headphones),
    })
    # Reconstruct the sales-based example by shipping destination, separately
    # from the prospect cohort whose home state was fixed at the earlier cutoff.
    case_quarter = pd.Period("2021Q3", freq="Q")
    nh = us_headphones.loc[us_headphones["quarter"].eq(case_quarter) & us_headphones["state"].eq("NH")]
    nh_buyers = pd.Index(nh["buyer"].unique())
    audit.update({
        "nh_2021q3_shipping_active_buyers": int(us_orders.loc[us_orders["quarter"].eq(case_quarter) & us_orders["state"].eq("NH"), "buyer"].nunique()),
        "nh_2021q3_shipped_headphone_units": int(nh["quantity"].sum()),
        "nh_2021q3_shipping_headphone_buyers": len(nh_buyers),
        "nh_2021q3_shipping_first_buyers": int(first_purchase.loc[nh_buyers].eq(case_quarter).sum()),
    })
    return locations, first_purchase, volume, audit


def cohort_panel(locations, first_purchase):
    """Build each risk set from lagged addresses and earlier purchase status."""
    quarters = []
    for quarter in pd.period_range(FIRST_COHORT, FINAL, freq="Q"):
        recent = locations.loc[locations["quarter"].between(quarter - 4, quarter - 1)]
        home = recent.drop_duplicates("buyer").set_index("buyer")["state"]
        first = first_purchase.reindex(home.index)
        at_risk = first.isna() | first.ge(quarter)
        prospects = home.loc[at_risk]
        frame = prospects.value_counts().reindex(STATES, fill_value=0).rename("prospects").to_frame()
        frame.index.name = "state"
        if quarter < FINAL:
            # Count an ID once, regardless of units, reorders, or shipping state.
            converted = prospects.loc[first.reindex(prospects.index).eq(quarter)]
            frame["first_buyers"] = converted.value_counts().reindex(STATES, fill_value=0)
        else:
            frame["first_buyers"] = pd.NA
        frame["quarter"] = quarter
        quarters.append(frame.reset_index())
    panel = pd.concat(quarters, ignore_index=True)
    panel["first_buyers"] = panel["first_buyers"].astype("Int64")
    panel["actual_rate"] = 100 * panel["first_buyers"] / panel["prospects"].where(panel["prospects"].gt(0))
    assert not panel["first_buyers"].gt(panel["prospects"]).any()
    return panel[["quarter", "state", "prospects", "first_buyers", "actual_rate"]]


def score_states(panel, volume):
    """Construct four completed historical cohorts before scoring each target."""
    frames = []
    for quarter in pd.period_range(TEST_START, FINAL, freq="Q"):
        prior = panel.loc[panel["quarter"].between(quarter - 4, quarter - 1)]
        history = prior.groupby("state").agg(
            history_first_buyers=("first_buyers", "sum"),
            history_exposures=("prospects", "sum"),
            history_quarters=("actual_rate", "count"),
            median_rate=("actual_rate", "median"),
        )
        history["history_first_buyers"] = history["history_first_buyers"].astype("int64")
        exposure = history["history_exposures"]
        history["raw_rate"] = 100 * history["history_first_buyers"] / exposure.where(exposure.gt(0))
        # A zero-size historical cohort has no rate. The four-quarter median
        # requires all four rates, so use the same complete history for every rule.
        history["median_rate"] = history["median_rate"].where(history["history_quarters"].eq(4))
        recent_volume = volume.loc[quarter - 4 : quarter - 1].groupby("state").sum()
        history["trailing_units"] = recent_volume.reindex(STATES, fill_value=0)
        current = panel.loc[panel["quarter"].eq(quarter)].set_index("state")
        frame = current.join(history)
        frame["eligible"] = eligible_states(frame, MIN_PROSPECTS)
        frames.append(frame.reset_index())
    return pd.concat(frames, ignore_index=True)


def eligible_states(frame, minimum):
    return frame["prospects"].ge(minimum) & frame["history_quarters"].eq(4)


def rank_states(candidates, score):
    return candidates.sort_values([score, "state"], ascending=[False, True]).head(3)


def backtest(scores, minimum=MIN_PROSPECTS):
    """Give each of the three visits and each test quarter equal weight."""
    rows = []
    historical = scores.loc[scores["quarter"].lt(FINAL)]
    for quarter, frame in historical.groupby("quarter", sort=True):
        candidates = frame.loc[eligible_states(frame, minimum)]
        if len(candidates) < 3:
            raise ValueError(f"Fewer than three eligible states at {quarter}.")
        for rule, score in RULE_COLUMNS.items():
            chosen = rank_states(candidates, score)
            rows.append((quarter, rule, " ".join(chosen["state"]), len(candidates), chosen["actual_rate"].mean()))
        # Expected score from drawing three eligible states uniformly without replacement.
        rows.append((quarter, "all", "", len(candidates), candidates["actual_rate"].mean()))
    return pd.DataFrame(rows, columns=["quarter", "rule", "states", "eligible_states", "actual_rate"])


def summarize(backtest_rows):
    return backtest_rows.groupby("rule", sort=False, as_index=False).agg(
        mean_actual_rate=("actual_rate", "mean"), quarters=("quarter", "size")
    )


def build_analysis(path):
    """Calculate all aggregate tables from the raw CSV, without writing files."""
    locations, first_purchase, volume, audit = read_history(path)
    panel = cohort_panel(locations, first_purchase)
    scores = score_states(panel, volume)
    quarterly = backtest(scores)
    comparison = summarize(quarterly)
    # The all-state mean describes a reference policy and cannot win the shortlist.
    method_means = comparison.set_index("rule")["mean_actual_rate"].loc[list(RULE_COLUMNS)]
    winner = method_means.idxmax()
    comparison["selected"] = comparison["rule"].eq(winner)
    final = scores.loc[scores["quarter"].eq(FINAL) & scores["eligible"]]
    shortlist = rank_states(final, RULE_COLUMNS[winner])[[
        "state", "prospects", "trailing_units", "history_first_buyers",
        "history_exposures", "raw_rate", "median_rate",
    ]].reset_index(drop=True)
    shortlist.insert(0, "backtest_mean_actual_rate", method_means[winner])
    shortlist.insert(0, "rule", winner)
    shortlist.insert(0, "rank", range(1, len(shortlist) + 1))
    checks = []
    for minimum in (15, MIN_PROSPECTS, 50):
        result = summarize(backtest(scores, minimum))
        result.insert(0, "min_prospects", minimum)
        checks.append(result)
    tables = {
        "cohort_panel": panel,
        "state_scores": scores,
        "quarterly_backtest": quarterly,
        "rule_comparison": comparison,
        "shortlist_2022Q4": shortlist,
        "sensitivity": pd.concat(checks, ignore_index=True),
        "data_audit": pd.DataFrame(audit.items(), columns=["metric", "value"]),
    }
    for frame in tables.values():
        if "quarter" in frame:
            frame["quarter"] = frame["quarter"].astype(str)
    return tables


def write_results(tables, output_dir):
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "amazon-purchases.csv")
    parser.add_argument("--output", type=Path, default=HERE / "first_purchase_results")
    args = parser.parse_args()
    analysis = build_analysis(args.input)
    write_results(analysis, args.output)
    print(analysis["rule_comparison"].to_string(index=False))
    print(analysis["shortlist_2022Q4"].to_string(index=False))
