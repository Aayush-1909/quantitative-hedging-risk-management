
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT SETTINGS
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
# 2. LOAD FUTURES DATA
# ============================================================

rolling = pd.read_csv(
    PROCESSED / "rolling_hedged_backtest.csv",
    parse_dates=["Date"]
)

net_futures = pd.read_csv(
    PROCESSED / "net_hedged_daily_returns.csv",
    parse_dates=["Date"]
)

rolling = rolling.sort_values("Date").reset_index(drop=True)

futures_returns = rolling[[
    "Date",
    "Reliance",
    "Reliance Rolling Hedged Return",
    "Diversified Portfolio",
    "Portfolio Rolling Hedged Return"
]].copy()

futures_returns = futures_returns.rename(columns={
    "Reliance": "Reliance Unhedged",
    "Reliance Rolling Hedged Return": "Reliance Futures Gross",
    "Diversified Portfolio": "Portfolio Unhedged",
    "Portfolio Rolling Hedged Return": "Portfolio Futures Gross"
})


# ============================================================
# 3. ADD NET FUTURES RETURNS
# ============================================================

net_moderate = net_futures[
    net_futures["Scenario"] == "Moderate (1 bp)"
].copy()

reliance_net = net_moderate[
    net_moderate["Asset"] == "Reliance"
][["Date", "Net Hedged Return"]].rename(
    columns={"Net Hedged Return": "Reliance Futures Net"}
)

portfolio_net = net_moderate[
    net_moderate["Asset"] == "Diversified Portfolio"
][["Date", "Net Hedged Return"]].rename(
    columns={"Net Hedged Return": "Portfolio Futures Net"}
)

if reliance_net["Date"].duplicated().any():
    raise ValueError("Duplicate Reliance futures net-return dates.")

if portfolio_net["Date"].duplicated().any():
    raise ValueError("Duplicate portfolio futures net-return dates.")

futures_returns = futures_returns.merge(
    reliance_net,
    on="Date",
    how="inner",
    validate="one_to_one"
)

futures_returns = futures_returns.merge(
    portfolio_net,
    on="Date",
    how="inner",
    validate="one_to_one"
)


# ============================================================
# 4. LOAD PROTECTIVE-PUT NET RETURNS
# ============================================================

options = pd.read_csv(
    PROCESSED / "protective_put_net_daily_returns.csv",
    parse_dates=["Date"]
)

required_option_columns = [
    "Date",
    "Portfolio",
    "Strategy",
    "Base_Net_Return"
]

missing_columns = [
    col for col in required_option_columns
    if col not in options.columns
]

if missing_columns:
    raise ValueError(
        f"Missing options columns: {missing_columns}"
    )

options = options[required_option_columns].copy()

options["Base_Net_Return"] = pd.to_numeric(
    options["Base_Net_Return"],
    errors="coerce"
)

if options.duplicated(
    subset=["Date", "Portfolio", "Strategy"]
).any():
    raise ValueError(
        "Duplicate date/portfolio/strategy option observations found."
    )

expected_portfolios = [
    "Reliance",
    "Diversified Portfolio"
]

expected_strategies = [
    "ATM",
    "2% OTM",
    "5% OTM"
]

if set(options["Portfolio"].unique()) != set(expected_portfolios):
    raise ValueError("Unexpected portfolio labels in options data.")

if set(options["Strategy"].unique()) != set(expected_strategies):
    raise ValueError("Unexpected options strategy labels.")


# ============================================================
# 5. PIVOT OPTIONS INTO SIX RETURN COLUMNS
# ============================================================

options_wide = options.pivot(
    index="Date",
    columns=["Portfolio", "Strategy"],
    values="Base_Net_Return"
)

options_wide.columns = [
    f"{portfolio} {strategy} Put Net"
    for portfolio, strategy in options_wide.columns
]

options_wide = options_wide.reset_index()

option_strategy_columns = [
    "Reliance ATM Put Net",
    "Reliance 2% OTM Put Net",
    "Reliance 5% OTM Put Net",
    "Diversified Portfolio ATM Put Net",
    "Diversified Portfolio 2% OTM Put Net",
    "Diversified Portfolio 5% OTM Put Net"
]

missing_option_strategies = [
    col for col in option_strategy_columns
    if col not in options_wide.columns
]

if missing_option_strategies:
    raise ValueError(
        f"Missing option strategy columns: {missing_option_strategies}"
    )


# ============================================================
# 6. ALIGN ALL 12 STRATEGIES
# ============================================================

returns = futures_returns.merge(
    options_wide,
    on="Date",
    how="inner",
    validate="one_to_one"
)

returns = returns.sort_values("Date").reset_index(drop=True)

strategy_columns = [
    "Reliance Unhedged",
    "Reliance Futures Gross",
    "Reliance Futures Net",
    "Reliance ATM Put Net",
    "Reliance 2% OTM Put Net",
    "Reliance 5% OTM Put Net",
    "Portfolio Unhedged",
    "Portfolio Futures Gross",
    "Portfolio Futures Net",
    "Diversified Portfolio ATM Put Net",
    "Diversified Portfolio 2% OTM Put Net",
    "Diversified Portfolio 5% OTM Put Net"
]

returns[strategy_columns] = returns[strategy_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

if returns[strategy_columns].isna().any().any():
    missing_counts = returns[strategy_columns].isna().sum()
    raise ValueError(
        "Missing aligned strategy returns:\n"
        + missing_counts[missing_counts > 0].to_string()
    )

historical_returns = returns[strategy_columns].to_numpy()

if not np.isfinite(historical_returns).all():
    raise ValueError("Non-finite returns found.")

if len(returns) < TRADING_DAYS:
    raise ValueError("Insufficient aligned historical observations.")

print("Aligned observations:", len(returns))
print(
    "Date range:",
    returns["Date"].min().date(),
    "to",
    returns["Date"].max().date()
)

print("Number of strategies:", len(strategy_columns))

# Save the aligned dataset for audit and reproducibility.
returns.to_csv(
    PROCESSED / "all_hedging_strategies_aligned_returns.csv",
    index=False
)


# ============================================================
# 7. HISTORICAL BLOCK-BOOTSTRAP SIMULATION
# ============================================================

all_results = []

for block_length in BLOCK_LENGTHS:

    print(f"\nRunning block length: {block_length} days")

    if block_length > len(historical_returns):
        raise ValueError("Block length exceeds historical observations.")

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

        # Resample consecutive historical blocks.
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
    # 8. CALCULATE RISK METRICS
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
# 9. SAVE RESULTS
# ============================================================

results = pd.DataFrame(all_results)

results.to_csv(
    TABLES / "block_bootstrap_futures_options_summary.csv",
    index=False
)

print("\nFUTURES VS OPTIONS BLOCK-BOOTSTRAP RESULTS")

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
# 10. CREATE COMPARISON CHARTS
# ============================================================

chart_metrics = [
    (
        "Annual Return Volatility",
        "block_bootstrap_all_strategies_volatility.png",
        "Annual Return Volatility: Futures vs Protective Puts"
    ),
    (
        "VaR 95%",
        "block_bootstrap_all_strategies_var.png",
        "95% VaR: Futures vs Protective Puts"
    ),
    (
        "Expected Shortfall 95%",
        "block_bootstrap_all_strategies_es.png",
        "95% Expected Shortfall: Futures vs Protective Puts"
    )
]

for metric, filename, title in chart_metrics:

    pivot = results.pivot(
        index="Block Length",
        columns="Strategy",
        values=metric
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(15, 8),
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
# 11. VALIDATION
# ============================================================

expected_rows = len(BLOCK_LENGTHS) * len(strategy_columns)

if len(results) != expected_rows:
    raise ValueError("Unexpected number of result rows.")

if results.isna().any().any():
    raise ValueError("Missing values in final results.")

if not np.isfinite(
    results.select_dtypes(include=[np.number]).to_numpy()
).all():
    raise ValueError("Non-finite values in final results.")

print("\nVALIDATION PASSED")
print("Aligned observations:", len(returns))
print("Strategies:", len(strategy_columns))
print("Block lengths:", BLOCK_LENGTHS)
print("Simulations per block length:", SIMULATIONS)
print("Total simulations:", SIMULATIONS * len(BLOCK_LENGTHS))
print("Expected result rows:", expected_rows)
print("Actual result rows:", len(results))

print("\nOUTPUT FILES")
print("all_hedging_strategies_aligned_returns.csv")
print("block_bootstrap_futures_options_summary.csv")
print("block_bootstrap_all_strategies_volatility.png")
print("block_bootstrap_all_strategies_var.png")
print("block_bootstrap_all_strategies_es.png")

print("\nFutures vs options block-bootstrap analysis completed.")
