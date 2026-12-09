
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

FUTURES_FILE = (
    ROOT / "data/processed/net_hedged_daily_returns.csv"
)

OPTIONS_FILE = (
    ROOT / "data/processed/protective_put_net_daily_returns.csv"
)

DAILY_OUTPUT = (
    ROOT / "data/processed/final_futures_options_daily_comparison.csv"
)

SUMMARY_OUTPUT = (
    ROOT / "outputs/tables/final_futures_options_comparison.csv"
)

TRADING_DAYS = 252


def calculate_metrics(returns):

    r = pd.Series(returns).dropna()

    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1

    q95 = r.quantile(0.05)
    q99 = r.quantile(0.01)

    return {
        "Observations": len(r),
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

    print("\nLOADING FUTURES AND OPTIONS DATA...")

    futures = pd.read_csv(FUTURES_FILE)
    options = pd.read_csv(OPTIONS_FILE)

    futures["Date"] = pd.to_datetime(
        futures["Date"]
    ).dt.normalize()

    options["Date"] = pd.to_datetime(
        options["Date"]
    ).dt.normalize()

    # ------------------------------------------------
    # 1. CHECK DATE ALIGNMENT
    # ------------------------------------------------

    print("\nCHECKING DATE ALIGNMENT...")

    futures_dates = set(futures["Date"].unique())
    options_dates = set(options["Date"].unique())

    if futures_dates != options_dates:
        raise ValueError(
            "Futures and options dates do not match."
        )

    print("Common dates:", len(futures_dates))
    print("First date:", min(futures_dates).date())
    print("Last date:", max(futures_dates).date())

    # ------------------------------------------------
    # 2. PREPARE UNHEDGED BASELINES
    # ------------------------------------------------

    futures = futures.rename(columns={
        "Asset": "Portfolio",
        "Unhedged Return": "Unhedged_Return",
        "Scenario": "Cost_Scenario",
        "Net Hedged Return": "Net_Return"
    })

    options = options.rename(columns={
        "Base_Net_Return": "Base_Net_Return",
        "Conservative_Net_Return": "Conservative_Net_Return"
    })

    # Verify each portfolio's unhedged returns agree.
    for portfolio in [
        "Reliance",
        "Diversified Portfolio"
    ]:

        f = (
            futures[futures["Portfolio"] == portfolio]
            [["Date", "Unhedged_Return"]]
            .drop_duplicates()
            .sort_values("Date")
        )

        o = (
            options[options["Portfolio"] == portfolio]
            [["Date", "Unhedged_Return"]]
            .drop_duplicates()
            .sort_values("Date")
        )

        merged = f.merge(
            o,
            on="Date",
            suffixes=("_Futures", "_Options"),
            validate="one_to_one"
        )

        difference = (
            merged["Unhedged_Return_Futures"]
            - merged["Unhedged_Return_Options"]
        ).abs().max()

        print(
            portfolio,
            "maximum unhedged return difference:",
            difference
        )

        if difference > 1e-10:
            raise ValueError(
                "Unhedged returns differ between datasets."
            )

    # ------------------------------------------------
    # 3. CREATE COMPARISON SERIES
    # ------------------------------------------------

    comparison_rows = []

    for portfolio in [
        "Reliance",
        "Diversified Portfolio"
    ]:

        f = futures[
            futures["Portfolio"] == portfolio
        ].copy()

        o = options[
            options["Portfolio"] == portfolio
        ].copy()

        # Unhedged baseline
        baseline = (
            f[["Date", "Unhedged_Return"]]
            .drop_duplicates("Date")
            .sort_values("Date")
        )

        comparison_rows.append(
            baseline.assign(
                Portfolio=portfolio,
                Strategy="Unhedged",
                Method="Unhedged",
                Cost_Scenario="No hedge"
            ).rename(columns={
                "Unhedged_Return": "Daily_Return"
            })[
                [
                    "Date", "Portfolio", "Strategy",
                    "Method", "Cost_Scenario", "Daily_Return"
                ]
            ]
        )

        # Futures scenarios
        for scenario in [
            "Low (0.5 bps)",
            "Moderate (1 bp)",
            "High (2 bps)"
        ]:

            x = f[
                f["Cost_Scenario"] == scenario
            ][["Date", "Net_Return"]].copy()

            if len(x) != 980:
                raise ValueError(
                    "Unexpected futures observations for "
                    + portfolio + " / " + scenario
                )

            comparison_rows.append(
                x.assign(
                    Portfolio=portfolio,
                    Strategy="Rolling Futures Hedge",
                    Method="Futures",
                    Cost_Scenario=scenario
                ).rename(columns={
                    "Net_Return": "Daily_Return"
                })[
                    [
                        "Date", "Portfolio", "Strategy",
                        "Method", "Cost_Scenario", "Daily_Return"
                    ]
                ]
            )

        # Protective-put scenarios
        for strategy in ["ATM", "2% OTM", "5% OTM"]:

            x = o[
                o["Strategy"] == strategy
            ].copy()

            if len(x) != 980:
                raise ValueError(
                    "Unexpected options observations for "
                    + portfolio + " / " + strategy
                )

            comparison_rows.append(
                x[["Date", "Base_Net_Return"]].rename(
                    columns={
                        "Base_Net_Return": "Daily_Return"
                    }
                ).assign(
                    Portfolio=portfolio,
                    Strategy=strategy + " Protective Put",
                    Method="Options",
                    Cost_Scenario="Base"
                )[
                    [
                        "Date", "Portfolio", "Strategy",
                        "Method", "Cost_Scenario", "Daily_Return"
                    ]
                ]
            )

            comparison_rows.append(
                x[["Date", "Conservative_Net_Return"]].rename(
                    columns={
                        "Conservative_Net_Return": "Daily_Return"
                    }
                ).assign(
                    Portfolio=portfolio,
                    Strategy=strategy + " Protective Put",
                    Method="Options",
                    Cost_Scenario="Conservative"
                )[
                    [
                        "Date", "Portfolio", "Strategy",
                        "Method", "Cost_Scenario", "Daily_Return"
                    ]
                ]
            )

    daily = pd.concat(
        comparison_rows,
        ignore_index=True
    )

    # ------------------------------------------------
    # 4. CALCULATE RISK METRICS
    # ------------------------------------------------

    print("\nCALCULATING COMPARATIVE RISK METRICS...")

    summary_rows = []

    for (portfolio, strategy, method, scenario), group in (
        daily.groupby(
            ["Portfolio", "Strategy", "Method", "Cost_Scenario"]
        )
    ):

        group = group.sort_values("Date")

        metrics = calculate_metrics(
            group["Daily_Return"]
        )

        summary_rows.append({

            "Portfolio": portfolio,
            "Strategy": strategy,
            "Method": method,
            "Cost_Scenario": scenario,
            **metrics
        })

    summary = pd.DataFrame(summary_rows)

    # ------------------------------------------------
    # 5. CALCULATE RISK REDUCTIONS
    # ------------------------------------------------

    baseline = summary[
        summary["Strategy"] == "Unhedged"
    ][
        [
            "Portfolio",
            "Annualised_Volatility_Percent",
            "Maximum_Drawdown_Percent",
            "VaR_95_Percent",
            "ES_95_Percent",
            "VaR_99_Percent",
            "ES_99_Percent"
        ]
    ].rename(columns={
        "Annualised_Volatility_Percent": "Baseline_Volatility",
        "Maximum_Drawdown_Percent": "Baseline_Drawdown",
        "VaR_95_Percent": "Baseline_VaR95",
        "ES_95_Percent": "Baseline_ES95",
        "VaR_99_Percent": "Baseline_VaR99",
        "ES_99_Percent": "Baseline_ES99"
    })

    summary = summary.merge(
        baseline,
        on="Portfolio",
        how="left",
        validate="many_to_one"
    )

    for metric, base in [
        ("Annualised_Volatility_Percent", "Baseline_Volatility"),
        ("VaR_95_Percent", "Baseline_VaR95"),
        ("ES_95_Percent", "Baseline_ES95"),
        ("VaR_99_Percent", "Baseline_VaR99"),
        ("ES_99_Percent", "Baseline_ES99")
    ]:

        summary[metric.replace(
            "_Percent", "_Reduction_Percent"
        )] = (
            (summary[base] - summary[metric])
            / summary[base] * 100
        )

    summary["Drawdown_Reduction_Percentage_Points"] = (
        summary["Baseline_Drawdown"]
        - summary["Maximum_Drawdown_Percent"]
    )

    summary = summary.drop(columns=[
        "Baseline_Volatility",
        "Baseline_Drawdown",
        "Baseline_VaR95",
        "Baseline_ES95",
        "Baseline_VaR99",
        "Baseline_ES99"
    ])

    # ------------------------------------------------
    # 6. CHECK OUTPUT COVERAGE
    # ------------------------------------------------

    expected_rows = 980 * 2 * 10

    if len(daily) != expected_rows:
        raise ValueError(
            "Unexpected comparison row count. Expected "
            + str(expected_rows)
            + ", got "
            + str(len(daily))
        )

    if daily["Daily_Return"].isna().any():
        raise ValueError(
            "Missing daily returns in comparison dataset."
        )

    # ------------------------------------------------
    # 7. SAVE RESULTS
    # ------------------------------------------------

    DAILY_OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    SUMMARY_OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    daily.to_csv(DAILY_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    # ------------------------------------------------
    # 8. DISPLAY MAIN COMPARISON
    # ------------------------------------------------

    print("\n" + "=" * 100)
    print("FINAL FUTURES VS PROTECTIVE PUT COMPARISON")
    print("=" * 100)

    main_results = summary[
        (
            (summary["Method"] == "Futures")
            & (summary["Cost_Scenario"] == "Moderate (1 bp)")
        )
        |
        (
            (summary["Method"] == "Options")
            & (summary["Cost_Scenario"] == "Base")
        )
        |
        (summary["Strategy"] == "Unhedged")
    ]

    display_columns = [
        "Portfolio",
        "Strategy",
        "Cost_Scenario",
        "Cumulative_Return_Percent",
        "Annualised_Volatility_Percent",
        "Maximum_Drawdown_Percent",
        "VaR_95_Percent",
        "ES_95_Percent",
        "VaR_99_Percent",
        "ES_99_Percent",
        "Annualised_Volatility_Reduction_Percent"
    ]

    print(
        main_results[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\nSENSITIVITY RESULTS:")
    print(
        summary[
            [
                "Portfolio",
                "Strategy",
                "Cost_Scenario",
                "Annualised_Volatility_Percent",
                "Annualised_Volatility_Reduction_Percent"
            ]
        ].round(3).to_string(index=False)
    )

    print("\nOBSERVATIONS PER STRATEGY:", 980)
    print("TOTAL DAILY COMPARISON ROWS:", len(daily))

    print("\nSAVED:")
    print(DAILY_OUTPUT)
    print(SUMMARY_OUTPUT)

    print("\nFINAL COMPARISON COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
