
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
CHARTS = ROOT / "outputs" / "charts"

TABLES.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)

SIMULATIONS = 10_000
TRADING_DAYS = 252
BLOCK_LENGTHS = [10, 20, 40]
INITIAL_CAPITAL = 10_000_000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 2. LOAD AND ALIGN RETURNS
# ============================================================

rolling = pd.read_csv(
    PROCESSED / "rolling_hedged_backtest.csv",
    parse_dates=["Date"]
)

net = pd.read_csv(
    PROCESSED / "net_hedged_daily_returns.csv",
    parse_dates=["Date"]
)

rolling = rolling.sort_values("Date").reset_index(drop=True)

returns = rolling[[
    "Date",
    "Reliance",
    "Reliance Rolling Hedged Return",
    "Diversified Portfolio",
    "Portfolio Rolling Hedged Return"
]].copy()

returns = returns.rename(columns={
    "Reliance": "Reliance Unhedged",
    "Reliance Rolling Hedged Return": "Reliance Hedged Gross",
    "Diversified Portfolio": "Portfolio Unhedged",
    "Portfolio Rolling Hedged Return": "Portfolio Hedged Gross"
})


# ============================================================
# 3. ADD NET FUTURES RETURNS
# ============================================================

net_moderate = net[
    net["Scenario"] == "Moderate (1 bp)"
].copy()

reliance_net = net_moderate[
    net_moderate["Asset"] == "Reliance"
][["Date", "Net Hedged Return"]].rename(
    columns={"Net Hedged Return": "Reliance Hedged Net"}
)

portfolio_net = net_moderate[
    net_moderate["Asset"] == "Diversified Portfolio"
][["Date", "Net Hedged Return"]].rename(
    columns={"Net Hedged Return": "Portfolio Hedged Net"}
)

if reliance_net["Date"].duplicated().any():
    raise ValueError("Duplicate Reliance net-return dates found.")

if portfolio_net["Date"].duplicated().any():
    raise ValueError("Duplicate portfolio net-return dates found.")

returns = returns.merge(
    reliance_net,
    on="Date",
    how="inner",
    validate="one_to_one"
)

returns = returns.merge(
    portfolio_net,
    on="Date",
    how="inner",
    validate="one_to_one"
)

returns = returns.sort_values("Date").reset_index(drop=True)

strategy_columns = [
    "Reliance Unhedged",
    "Reliance Hedged Gross",
    "Reliance Hedged Net",
    "Portfolio Unhedged",
    "Portfolio Hedged Gross",
    "Portfolio Hedged Net"
]

returns[strategy_columns] = returns[strategy_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

returns = returns.dropna(
    subset=strategy_columns
).reset_index(drop=True)

historical_returns = returns[strategy_columns].to_numpy()

if not np.isfinite(historical_returns).all():
    raise ValueError("Non-finite returns found.")

if len(returns) < TRADING_DAYS:
    raise ValueError("Insufficient historical observations.")

print("Aligned observations:", len(returns))
print(
    "Date range:",
    returns["Date"].min().date(),
    "to",
    returns["Date"].max().date()
)


# ============================================================
# 4. RUN BLOCK-LENGTH SENSITIVITY
# ============================================================

all_results = []

for block_length in BLOCK_LENGTHS:

    print(f"\nRunning block length: {block_length} days")

    if block_length > len(historical_returns):
        raise ValueError("Block length exceeds historical data.")

    blocks_needed = int(np.ceil(
        TRADING_DAYS / block_length
    ))

    maximum_start = len(historical_returns) - block_length

    final_values = np.zeros((
        SIMULATIONS,
        len(strategy_columns)
    ))

    maximum_drawdowns = np.zeros((
        SIMULATIONS,
        len(strategy_columns)
    ))

    block_offsets = np.arange(block_length)

    for simulation in range(SIMULATIONS):

        block_starts = rng.integers(
            0,
            maximum_start + 1,
            size=blocks_needed
        )

        sampled_indices = (
            block_starts[:, None] + block_offsets[None, :]
        ).reshape(-1)[:TRADING_DAYS]

        simulated_returns = historical_returns[sampled_indices]

        simulated_returns = np.maximum(
            simulated_returns,
            -0.999999
        )

        wealth = INITIAL_CAPITAL * np.cumprod(
            1 + simulated_returns,
            axis=0
        )

        final_values[simulation] = wealth[-1]

        paths = np.vstack([
            np.full(len(strategy_columns), INITIAL_CAPITAL),
            wealth
        ])

        running_maximum = np.maximum.accumulate(
            paths,
            axis=0
        )

        drawdowns = paths / running_maximum - 1

        maximum_drawdowns[simulation] = drawdowns.min(axis=0)

    annual_returns = (
        final_values / INITIAL_CAPITAL
    ) - 1

    # --------------------------------------------------------
    # 5. CALCULATE RISK METRICS
    # --------------------------------------------------------

    for i, strategy in enumerate(strategy_columns):

        strategy_returns = annual_returns[:, i]
        losses = -strategy_returns

        var_95 = np.quantile(
            losses,
            CONFIDENCE_LEVEL
        )

        es_95 = losses[losses >= var_95].mean()

        all_results.append({
            "Block Length": block_length,
            "Strategy": strategy,
            "Mean Annual Return": strategy_returns.mean(),
            "Median Annual Return": np.median(strategy_returns),
            "Annual Return Volatility": strategy_returns.std(ddof=1),
            "VaR 95%": var_95,
            "Expected Shortfall 95%": es_95,
            "Probability of Loss": (strategy_returns < 0).mean(),
            "Probability of 10% Loss": (
                strategy_returns <= -0.10
            ).mean(),
            "Average Maximum Drawdown": (
                maximum_drawdowns[:, i].mean()
            ),
            "Median Maximum Drawdown": (
                np.median(maximum_drawdowns[:, i])
            ),
            "Worst Simulated Drawdown": (
                maximum_drawdowns[:, i].min()
            )
        })

    print(f"Completed {SIMULATIONS:,} simulations.")


# ============================================================
# 6. SAVE RESULTS
# ============================================================

results = pd.DataFrame(all_results)

output_file = TABLES / "block_length_sensitivity.csv"

results.to_csv(
    output_file,
    index=False
)

print("\nBLOCK-LENGTH SENSITIVITY RESULTS")
print("--------------------------------")

print(
    results[[
        "Block Length",
        "Strategy",
        "Annual Return Volatility",
        "VaR 95%",
        "Expected Shortfall 95%",
        "Average Maximum Drawdown"
    ]].round(5).to_string(index=False)
)


# ============================================================
# 7. CREATE COMPARISON CHARTS
# ============================================================

for metric, filename, title in [
    (
        "Annual Return Volatility",
        "block_length_volatility_comparison.png",
        "Annual Return Volatility by Block Length"
    ),
    (
        "VaR 95%",
        "block_length_var_comparison.png",
        "95% VaR by Block Length"
    ),
    (
        "Expected Shortfall 95%",
        "block_length_es_comparison.png",
        "95% Expected Shortfall by Block Length"
    )
]:

    pivot = results.pivot(
        index="Block Length",
        columns="Strategy",
        values=metric
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 7),
        width=0.8
    )

    ax.set_title(title)
    ax.set_xlabel("Block Length (Trading Days)")
    ax.set_ylabel(metric)
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        CHARTS / filename,
        dpi=300
    )

    plt.close()


# ============================================================
# 8. FINAL VALIDATION
# ============================================================

expected_rows = len(BLOCK_LENGTHS) * len(strategy_columns)

if len(results) != expected_rows:
    raise ValueError("Unexpected number of result rows.")

if results.isna().any().any():
    raise ValueError("Missing values found in final results.")

if not np.isfinite(
    results.select_dtypes(include=[np.number]).to_numpy()
).all():
    raise ValueError("Non-finite sensitivity results found.")

print("\nVALIDATION PASSED")
print("Block lengths:", BLOCK_LENGTHS)
print("Simulations per block length:", SIMULATIONS)
print("Total simulations:", SIMULATIONS * len(BLOCK_LENGTHS))
print("Strategies:", len(strategy_columns))
print("Result rows:", len(results))
print("Saved:", output_file)
print("\nBlock-length sensitivity analysis completed.")
