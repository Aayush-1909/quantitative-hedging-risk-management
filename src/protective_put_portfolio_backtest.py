
from pathlib import Path
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

OPTIONS_FILE = ROOT / "data/processed/protective_put_monthly_trades.csv"
FUTURES_FILE = ROOT / "data/processed/rolling_hedged_backtest.csv"
SPOT_FILE = ROOT / "data/raw/reliance_nifty50_raw.csv"

TRADES_OUT = ROOT / "data/processed/protective_put_portfolio_positions.csv"
DAILY_OUT = ROOT / "data/processed/protective_put_portfolio_daily.csv"
SUMMARY_OUT = ROOT / "outputs/tables/protective_put_portfolio_summary.csv"
EXCLUSIONS_OUT = ROOT / "outputs/tables/protective_put_portfolio_exclusions.csv"

RATE = 0.06
DIVIDEND = 0.01
HEDGE_TARGET = 0.50
TRADING_DAYS = 252

STRATEGIES = ["ATM", "2% OTM", "5% OTM"]

PORTFOLIOS = {
    "Reliance": {
        "return": "Reliance",
        "value": "Reliance Prior-Day Value (₹)",
        "beta": "Reliance Rolling Hedge Ratio"
    },
    "Diversified Portfolio": {
        "return": "Diversified Portfolio",
        "value": "Diversified Portfolio Prior-Day Value (₹)",
        "beta": "Portfolio Rolling Hedge Ratio"
    }
}


def cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def put_price(s, k, t, sigma):

    if t <= 0:
        return max(k - s, 0.0)

    if sigma <= 0:
        return max(
            k * math.exp(-RATE * t)
            - s * math.exp(-DIVIDEND * t), 0
        )

    d1 = (
        math.log(s / k)
        + (RATE - DIVIDEND + 0.5 * sigma**2) * t
    ) / (sigma * math.sqrt(t))

    d2 = d1 - sigma * math.sqrt(t)

    return (
        k * math.exp(-RATE * t) * cdf(-d2)
        - s * math.exp(-DIVIDEND * t) * cdf(-d1)
    )


def put_delta(s, k, t, sigma):

    if t <= 0:
        return -1.0 if s < k else 0.0

    d1 = (
        math.log(s / k)
        + (RATE - DIVIDEND + 0.5 * sigma**2) * t
    ) / (sigma * math.sqrt(t))

    return math.exp(-DIVIDEND * t) * (cdf(d1) - 1)


def implied_volatility(premium, s, k, days):

    t = days / 365.0

    if t <= 0:
        return np.nan

    lower = max(
        k * math.exp(-RATE * t)
        - s * math.exp(-DIVIDEND * t), 0
    )

    if premium < lower:
        return np.nan

    lo, hi = 0.000001, 5.0

    if put_price(s, k, t, hi) < premium:
        return np.nan

    for _ in range(120):

        mid = (lo + hi) / 2

        if put_price(s, k, t, mid) > premium:
            hi = mid
        else:
            lo = mid

    return (lo + hi) / 2


def load_spot():

    raw = pd.read_csv(SPOT_FILE, header=None)

    x = raw.iloc[3:, [0, 10]].copy()
    x.columns = ["Date", "Spot"]

    x["Date"] = pd.to_datetime(
        x["Date"], errors="coerce"
    ).dt.normalize()

    x["Spot"] = pd.to_numeric(
        x["Spot"], errors="coerce"
    )

    x = x.dropna()
    x = x.drop_duplicates("Date", keep="last")

    return x.set_index("Date")["Spot"]


def risk_metrics(r):

    r = pd.Series(r).dropna()

    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1

    q95 = r.quantile(0.05)
    q99 = r.quantile(0.01)

    return {
        "Cumulative_Return_Percent": (
            (wealth.iloc[-1] - 1) * 100
        ),
        "Annualised_Volatility_Percent": (
            r.std() * np.sqrt(TRADING_DAYS) * 100
        ),
        "Maximum_Drawdown_Percent": (
            drawdown.min() * 100
        ),
        "VaR_95_Percent": -q95 * 100,
        "ES_95_Percent": -r[r <= q95].mean() * 100,
        "VaR_99_Percent": -q99 * 100,
        "ES_99_Percent": -r[r <= q99].mean() * 100
    }


def main():

    print("\nLOADING DATA...")

    options = pd.read_csv(OPTIONS_FILE)
    backtest = pd.read_csv(FUTURES_FILE)
    spot = load_spot()

    options["Trade_Date"] = pd.to_datetime(
        options["Trade_Date"]
    ).dt.normalize()

    options["Expiry"] = pd.to_datetime(
        options["Expiry"]
    ).dt.normalize()

    backtest["Date"] = pd.to_datetime(
        backtest["Date"]
    ).dt.normalize()

    backtest = backtest.dropna(
        subset=[
            "Reliance Rolling Hedge Ratio",
            "Portfolio Rolling Hedge Ratio"
        ]
    ).sort_values("Date").reset_index(drop=True)

    date_sets = [
        set(options.loc[
            options["Strategy"] == strategy, "Trade_Date"
        ])
        for strategy in STRATEGIES
    ]

    common_dates = set.intersection(*date_sets)
    common_dates &= set(backtest["Date"])

    options = options[
        options["Trade_Date"].isin(common_dates)
    ].copy()

    print("Common entry dates:", len(common_dates))
    print("Backtest observations:", len(backtest))

    dates = list(backtest["Date"])
    spot_map = spot.to_dict()
    backtest_map = backtest.set_index("Date")

    all_trades = []
    all_daily = []
    all_exclusions = []

    for portfolio, config in PORTFOLIOS.items():

        for strategy in STRATEGIES:

            print("\nProcessing:", portfolio, "-", strategy)

            selected = (
                options[options["Strategy"] == strategy]
                .sort_values("Trade_Date")
            )

            positions = []

            option_daily_pnl = pd.Series(
                0.0, index=dates
            )

            for date in dates:

                if date not in spot_map:
                    continue

                current_spot = float(spot_map[date])

                positions = [
                    p for p in positions
                    if p["expiry"] >= date
                ]

                new_rows = selected[
                    selected["Trade_Date"] == date
                ]

                # -----------------------------------------
                # OPEN NEW POSITIONS
                # -----------------------------------------

                for _, trade in new_rows.iterrows():

                    expiry = trade["Expiry"]
                    strike = float(trade["Strike"])
                    premium = float(trade["Premium_Per_Unit"])
                    lot = int(trade["Lot_Size"])
                    entry_spot = float(trade["Entry_Spot"])
                    dte = int(trade["Days_To_Expiry"])

                    iv = implied_volatility(
                        premium, entry_spot, strike, dte
                    )

                    if not np.isfinite(iv):
                        all_exclusions.append({
                            "Portfolio": portfolio,
                            "Strategy": strategy,
                            "Trade_Date": date,
                            "Reason": "Implied volatility unavailable"
                        })
                        continue

                    entry_delta = put_delta(
                        entry_spot,
                        strike,
                        dte / 365,
                        iv
                    )

                    if (
                        not np.isfinite(entry_delta)
                        or abs(entry_delta) < 0.001
                    ):
                        all_exclusions.append({
                            "Portfolio": portfolio,
                            "Strategy": strategy,
                            "Trade_Date": date,
                            "Reason": "Invalid entry delta"
                        })
                        continue

                    row = backtest_map.loc[date]

                    prior_value = float(
                        row[config["value"]]
                    )

                    beta = float(
                        row[config["beta"]]
                    )

                    target_exposure = (
                        prior_value * beta * HEDGE_TARGET
                    )

                    existing_exposure = 0.0

                    for p in positions:

                        remaining = (
                            p["expiry"] - date
                        ).days

                        delta = put_delta(
                            current_spot,
                            p["strike"],
                            max(remaining, 0) / 365,
                            p["iv"]
                        )

                        existing_exposure += (
                            abs(delta)
                            * current_spot
                            * p["lot"]
                            * p["contracts"]
                        )

                    exposure_per_contract = (
                        abs(entry_delta) * entry_spot * lot
                    )

                    remaining_target = max(
                        target_exposure - existing_exposure,
                        0
                    )

                    contracts = int(np.floor(
                        remaining_target / exposure_per_contract
                    ))

                    premium_cost = (
                        premium * lot * contracts
                    )

                    expiry_spot = spot_map.get(
                        expiry, np.nan
                    )

                    expiry_payoff = (
                        max(strike - expiry_spot, 0)
                        * lot * contracts
                        if np.isfinite(expiry_spot)
                        else np.nan
                    )

                    # Deduct premium once on purchase date.
                    option_daily_pnl.loc[date] -= premium_cost

                    # CRITICAL FIX:
                    # Start the subsequent valuation from ZERO.
                    # The first model value is added on the next
                    # available trading date, not measured against
                    # the premium a second time.
                    position = {
                        "entry": date,
                        "expiry": expiry,
                        "strike": strike,
                        "premium": premium,
                        "lot": lot,
                        "contracts": contracts,
                        "iv": iv,
                        "last_value": 0.0
                    }

                    if contracts > 0:
                        positions.append(position)

                    all_trades.append({

                        "Portfolio": portfolio,
                        "Strategy": strategy,
                        "Trade_Date": date,
                        "Expiry": expiry,
                        "Strike": strike,
                        "Entry_Spot": entry_spot,
                        "Entry_Premium": premium,
                        "Days_To_Expiry": dte,
                        "Lot_Size": lot,
                        "Implied_Volatility": iv,
                        "Estimated_Put_Delta": entry_delta,
                        "Rolling_Hedge_Ratio": beta,
                        "Prior_Day_Portfolio_Value": prior_value,
                        "Target_Hedge_Exposure": target_exposure,
                        "Existing_Put_Exposure": existing_exposure,
                        "Remaining_Target_Exposure": remaining_target,
                        "Contracts": contracts,
                        "Premium_Cost": premium_cost,
                        "Expiry_Spot": expiry_spot,
                        "Expiry_Payoff": expiry_payoff,
                        "Net_Trade_PnL": (
                            expiry_payoff - premium_cost
                            if contracts > 0
                            and np.isfinite(expiry_payoff)
                            else np.nan
                        )
                    })

                # -----------------------------------------
                # DAILY OPTION VALUATION
                # -----------------------------------------

                for p in positions:

                    if date <= p["entry"] or date > p["expiry"]:
                        continue

                    remaining = (
                        p["expiry"] - date
                    ).days

                    if remaining == 0:
                        current_value = max(
                            p["strike"] - current_spot, 0
                        )
                    else:
                        current_value = put_price(
                            current_spot,
                            p["strike"],
                            remaining / 365,
                            p["iv"]
                        )

                    value_change = (
                        current_value - p["last_value"]
                    )

                    option_daily_pnl.loc[date] += (
                        value_change
                        * p["lot"]
                        * p["contracts"]
                    )

                    p["last_value"] = current_value

            # ---------------------------------------------
            # DAILY PORTFOLIO RETURNS
            # ---------------------------------------------

            base = backtest.set_index("Date")

            underlying_pnl = (
                base[config["value"]]
                * base[config["return"]]
            )

            option_pnl = option_daily_pnl.reindex(
                base.index
            ).fillna(0)

            hedged_returns = (
                underlying_pnl + option_pnl
            ) / base[config["value"]]

            unhedged_returns = base[config["return"]]

            for date in base.index:

                all_daily.append({
                    "Date": date,
                    "Portfolio": portfolio,
                    "Strategy": strategy,
                    "Unhedged_Return": unhedged_returns.loc[date],
                    "Option_PnL": option_pnl.loc[date],
                    "Hedged_Return": hedged_returns.loc[date]
                })

    # ---------------------------------------------
    # CREATE OUTPUT TABLES
    # ---------------------------------------------

    trades = pd.DataFrame(all_trades)
    daily = pd.DataFrame(all_daily)
    exclusions = pd.DataFrame(all_exclusions)

    if trades.empty or daily.empty:
        raise ValueError("No valid backtest results were generated.")

    # ---------------------------------------------
    # RECONCILIATION CHECK
    # ---------------------------------------------

    print("\nDAILY P&L RECONCILIATION:")

    for portfolio in PORTFOLIOS:

        for strategy in STRATEGIES:

            daily_total = daily.loc[
                (daily["Portfolio"] == portfolio)
                & (daily["Strategy"] == strategy),
                "Option_PnL"
            ].sum()

            trade_total = trades.loc[
                (trades["Portfolio"] == portfolio)
                & (trades["Strategy"] == strategy),
                "Net_Trade_PnL"
            ].sum()

            difference = daily_total - trade_total

            print(
                portfolio,
                "|",
                strategy,
                "| Daily:", round(daily_total, 2),
                "| Trade:", round(trade_total, 2),
                "| Difference:", round(difference, 2)
            )

            if abs(difference) > 1.0:
                raise ValueError(
                    "Daily P&L does not reconcile for "
                    + portfolio + " / " + strategy
                )

    # ---------------------------------------------
    # RISK SUMMARY
    # ---------------------------------------------

    summary_rows = []

    for portfolio in PORTFOLIOS:

        for strategy in STRATEGIES:

            group = daily[
                (daily["Portfolio"] == portfolio)
                & (daily["Strategy"] == strategy)
            ].sort_values("Date")

            unhedged = risk_metrics(
                group["Unhedged_Return"]
            )

            hedged = risk_metrics(
                group["Hedged_Return"]
            )

            tg = trades[
                (trades["Portfolio"] == portfolio)
                & (trades["Strategy"] == strategy)
            ]

            summary_rows.append({

                "Portfolio": portfolio,
                "Strategy": strategy,
                "Scheduled_Entries": len(tg),
                "Entries_With_Contracts": int(
                    (tg["Contracts"] > 0).sum()
                ),
                "Total_Contracts_Purchased": tg["Contracts"].sum(),
                "Total_Premium_Cost": tg["Premium_Cost"].sum(),
                "Total_Expiry_Payoff": tg["Expiry_Payoff"].sum(),
                "Total_Trade_Net_PnL": tg["Net_Trade_PnL"].sum(),

                "Unhedged_Volatility_Percent": (
                    unhedged["Annualised_Volatility_Percent"]
                ),
                "Hedged_Volatility_Percent": (
                    hedged["Annualised_Volatility_Percent"]
                ),
                "Volatility_Reduction_Percent": (
                    (
                        unhedged["Annualised_Volatility_Percent"]
                        - hedged["Annualised_Volatility_Percent"]
                    )
                    / unhedged["Annualised_Volatility_Percent"]
                    * 100
                ),

                "Unhedged_Max_Drawdown_Percent": (
                    unhedged["Maximum_Drawdown_Percent"]
                ),
                "Hedged_Max_Drawdown_Percent": (
                    hedged["Maximum_Drawdown_Percent"]
                ),

                "Unhedged_VaR95_Percent": unhedged["VaR_95_Percent"],
                "Hedged_VaR95_Percent": hedged["VaR_95_Percent"],
                "Unhedged_ES95_Percent": unhedged["ES_95_Percent"],
                "Hedged_ES95_Percent": hedged["ES_95_Percent"],
                "Unhedged_VaR99_Percent": unhedged["VaR_99_Percent"],
                "Hedged_VaR99_Percent": hedged["VaR_99_Percent"],
                "Unhedged_ES99_Percent": unhedged["ES_99_Percent"],
                "Hedged_ES99_Percent": hedged["ES_99_Percent"]
            })

    summary = pd.DataFrame(summary_rows)

    # ---------------------------------------------
    # SAVE OUTPUTS
    # ---------------------------------------------

    TRADES_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)

    trades.to_csv(TRADES_OUT, index=False)
    daily.to_csv(DAILY_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    exclusions.to_csv(EXCLUSIONS_OUT, index=False)

    print("\n" + "=" * 70)
    print("PROTECTIVE PUT BACKTEST - RECONCILED")
    print("=" * 70)

    print("\nRISK COMPARISON:")
    print(summary.round(3).to_string(index=False))

    print("\nVALID POSITIONS:", len(trades))
    print("EXCLUDED MODEL ENTRIES:", len(exclusions))

    print("\nOUTPUT FILES SAVED:")
    print(TRADES_OUT)
    print(DAILY_OUT)
    print(SUMMARY_OUT)
    print(EXCLUSIONS_OUT)

    print("\nBACKTEST COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
