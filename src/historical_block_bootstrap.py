
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

PROCESSED = ROOT / "data" / "processed"
CHARTS = ROOT / "outputs" / "charts"
TABLES = ROOT / "outputs" / "tables"

CHARTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

SIMULATIONS = 10_000
TRADING_DAYS = 252
BLOCK_LENGTH = 20
INITIAL_CAPITAL = 10_000_000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 2. LOAD HISTORICAL DATA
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

print("Rolling observations:", len(rolling))


# ============================================================
# 3. PREPARE GROSS RETURNS
# ============================================================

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
# 4. PREPARE NET FUTURES RETURNS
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


# ============================================================
# 5. ALIGN ALL SIX STRATEGIES
# ============================================================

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

if len(returns) < TRADING_DAYS:
    raise ValueError("Insufficient historical observations.")

if not np.isfinite(
    returns[strategy_columns].to_numpy()
).all():
    raise ValueError("Non-finite returns found.")

if BLOCK_LENGTH > len(returns):
    raise ValueError("Block length exceeds available observations.")

print("\nAligned observations:", len(returns))
print(
    "Simulation period:",
    returns["Date"].min().date(),
    "to",
    returns["Date"].max().date()
)

historical_returns = returns[strategy_columns].to_numpy()

# Keep all six strategies together when resampling.
# This preserves their same-day relationships.


# ============================================================
# 6. MOVING BLOCK BOOTSTRAP
# ============================================================

print("\nStarting historical block-bootstrap simulation...")

blocks_needed = int(np.ceil(TRADING_DAYS / BLOCK_LENGTH))

maximum_start = len(historical_returns) - BLOCK_LENGTH

final_values = np.zeros((SIMULATIONS, len(strategy_columns)))
maximum_drawdowns = np.zeros((SIMULATIONS, len(strategy_columns)))

sample_paths = []

block_offsets = np.arange(BLOCK_LENGTH)

for simulation in range(SIMULATIONS):

    # Randomly select historical block starting positions.
    block_starts = rng.integers(
        0,
        maximum_start + 1,
        size=blocks_needed
    )

    # Join consecutive historical observations.
    sampled_indices = (
        block_starts[:, None] + block_offsets[None, :]
    ).reshape(-1)[:TRADING_DAYS]

    simulated_returns = historical_returns[sampled_indices]

    # Avoid impossible simple returns below -100%.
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

    if simulation < 20:
        sample_paths.append(wealth.copy())

print("Block-bootstrap simulation completed.")


# ============================================================
# 7. FINAL VALUE DISTRIBUTIONS
# ============================================================

final_value_df = pd.DataFrame(
    final_values,
    columns=strategy_columns
)

final_value_df.to_csv(
    TABLES / "block_bootstrap_final_values.csv",
    index=False
)


# ============================================================
# 8. ANNUAL RETURN AND TAIL RISK
# ============================================================

annual_returns = (
    final_values / INITIAL_CAPITAL
) - 1

risk_results = []

for i, strategy in enumerate(strategy_columns):

    strategy_returns = annual_returns[:, i]

    losses = -strategy_returns

    var_95 = np.quantile(
        losses,
        CONFIDENCE_LEVEL
    )

    es_95 = losses[losses >= var_95].mean()

    risk_results.append({
        "Strategy": strategy,
        "Mean Annual Return": strategy_returns.mean(),
        "Median Annual Return": np.median(strategy_returns),
        "Annual Return Volatility": strategy_returns.std(ddof=1),
        "VaR 95%": var_95,
        "Expected Shortfall 95%": es_95,
        "Probability of Loss": (strategy_returns < 0).mean(),
        "Probability of 10% Loss": (
            strategy_returns <= -0.10
        ).mean()
    })

risk_summary = pd.DataFrame(risk_results)

risk_summary.to_csv(
    TABLES / "block_bootstrap_risk_summary.csv",
    index=False
)

print("\nBLOCK-BOOTSTRAP RISK SUMMARY")
print(risk_summary.round(5).to_string(index=False))


# ============================================================
# 9. MAXIMUM DRAWDOWN SUMMARY
# ============================================================

drawdown_results = []

for i, strategy in enumerate(strategy_columns):

    strategy_drawdowns = maximum_drawdowns[:, i]

    drawdown_results.append({
        "Strategy": strategy,
        "Average Maximum Drawdown": strategy_drawdowns.mean(),
        "Median Maximum Drawdown": np.median(strategy_drawdowns),
        "Worst Simulated Drawdown": strategy_drawdowns.min()
    })

drawdown_summary = pd.DataFrame(drawdown_results)

drawdown_summary.to_csv(
    TABLES / "block_bootstrap_drawdown_summary.csv",
    index=False
)

print("\nMAXIMUM DRAWDOWN SUMMARY")
print(drawdown_summary.round(5).to_string(index=False))


# ============================================================
# 10. ANNUAL RETURN DISTRIBUTION CHART
# ============================================================

plt.figure(figsize=(12, 7))

for strategy in strategy_columns:

    plt.hist(
        annual_returns[:, strategy_columns.index(strategy)],
        bins=80,
        density=True,
        alpha=0.30,
        label=strategy
    )

plt.title("Historical Block-Bootstrap Annual Return Distributions")
plt.xlabel("Annual Return")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    CHARTS / "block_bootstrap_return_distributions.png",
    dpi=300
)

plt.close()


# ============================================================
# 11. SAMPLE WEALTH PATHS
# ============================================================

plt.figure(figsize=(12, 7))

days = np.arange(TRADING_DAYS + 1)

for i, strategy in enumerate(strategy_columns):

    for path in sample_paths:

        sample_wealth = np.concatenate([
            [INITIAL_CAPITAL],
            path[:, i]
        ])

        plt.plot(
            days,
            sample_wealth,
            alpha=0.15
        )

plt.title("Historical Block-Bootstrap Sample Wealth Paths")
plt.xlabel("Trading Days")
plt.ylabel("Portfolio Value (INR)")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    CHARTS / "block_bootstrap_sample_paths.png",
    dpi=300
)

plt.close()


# ============================================================
# 12. SIMULATION METADATA
# ============================================================

metadata = pd.DataFrame({
    "Parameter": [
        "Simulation method",
        "Number of simulations",
        "Trading days per simulation",
        "Historical block length",
        "Initial capital (INR)",
        "Confidence level",
        "Random seed",
        "Historical observations",
        "Start date",
        "End date",
        "Net futures transaction cost scenario"
    ],
    "Value": [
        "Moving Block Bootstrap",
        SIMULATIONS,
        TRADING_DAYS,
        BLOCK_LENGTH,
        INITIAL_CAPITAL,
        CONFIDENCE_LEVEL,
        RANDOM_SEED,
        len(returns),
        returns["Date"].min().date(),
        returns["Date"].max().date(),
        "Moderate (1 bp)"
    ]
})

metadata.to_csv(
    TABLES / "block_bootstrap_metadata.csv",
    index=False
)


# ============================================================
# 13. FINAL VALIDATION
# ============================================================

print("\nOUTPUT FILES")
print("------------------------------")
print("block_bootstrap_final_values.csv")
print("block_bootstrap_risk_summary.csv")
print("block_bootstrap_drawdown_summary.csv")
print("block_bootstrap_metadata.csv")
print("block_bootstrap_return_distributions.png")
print("block_bootstrap_sample_paths.png")

print("\nValidation:")
print("Expected simulations:", SIMULATIONS)
print("Actual simulations:", len(final_value_df))
print("Expected trading days:", TRADING_DAYS)
print("Block length:", BLOCK_LENGTH)
print("Number of strategies:", len(strategy_columns))

if len(final_value_df) != SIMULATIONS:
    raise ValueError("Simulation count validation failed.")

if not np.isfinite(final_values).all():
    raise ValueError("Non-finite final values generated.")

print("\nHistorical block-bootstrap simulation finished successfully.")
