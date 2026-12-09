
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
INITIAL_CAPITAL = 10_000_000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 2. LOAD DATA
# ============================================================

rolling = pd.read_csv(
    PROCESSED / "rolling_hedged_backtest.csv",
    parse_dates=["Date"]
)

net = pd.read_csv(
    PROCESSED / "net_hedged_daily_returns.csv",
    parse_dates=["Date"]
)

rolling["Date"] = pd.to_datetime(rolling["Date"])
net["Date"] = pd.to_datetime(net["Date"])

rolling = rolling.sort_values("Date").reset_index(drop=True)

print("Rolling observations:", len(rolling))
print("Rolling date range:",
      rolling["Date"].min().date(),
      "to",
      rolling["Date"].max().date())


# ============================================================
# 3. PREPARE GROSS RETURN DATA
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
# 4. FILTER NET RETURNS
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

# Check for duplicate dates before merging
if reliance_net["Date"].duplicated().any():
    raise ValueError("Duplicate Reliance net-return dates found.")

if portfolio_net["Date"].duplicated().any():
    raise ValueError("Duplicate portfolio net-return dates found.")


# ============================================================
# 5. MERGE USING DATE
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

if len(returns) < 500:
    raise ValueError(
        f"Only {len(returns)} aligned observations. "
        "Check the date alignment and net-return data."
    )

if not np.isfinite(
    returns[strategy_columns].to_numpy()
).all():
    raise ValueError("Non-finite returns found in input data.")

print("\nAligned simulation observations:", len(returns))
print("Simulation period:",
      returns["Date"].min().date(),
      "to",
      returns["Date"].max().date())

print("\nStrategy return summary:")
print(returns[strategy_columns].describe().round(5))


# ============================================================
# 6. ESTIMATE MEAN AND COVARIANCE
# ============================================================

mean_returns = returns[strategy_columns].mean().to_numpy()

covariance = returns[strategy_columns].cov().to_numpy()

# Ensure covariance matrix is numerically positive
# semidefinite before simulation.
eigenvalues, eigenvectors = np.linalg.eigh(covariance)

if eigenvalues.min() < -1e-10:
    print("\nWarning: covariance matrix required adjustment.")

eigenvalues = np.maximum(eigenvalues, 0)

covariance = (
    eigenvectors
    @ np.diag(eigenvalues)
    @ eigenvectors.T
)

print("\nCovariance matrix validation:")
print("Minimum eigenvalue:", np.linalg.eigvalsh(covariance).min())


# ============================================================
# 7. MONTE CARLO SIMULATION
# ============================================================

print("\nStarting Monte Carlo simulation...")

simulated = rng.multivariate_normal(
    mean=mean_returns,
    cov=covariance,
    size=(SIMULATIONS, TRADING_DAYS)
)

# Prevent simulated simple returns below -100%
simulated = np.maximum(simulated, -0.999999)

# Convert simulated daily returns into wealth paths
wealth = INITIAL_CAPITAL * np.cumprod(
    1 + simulated,
    axis=1
)

print("Simulation completed.")


# ============================================================
# 8. FINAL PORTFOLIO VALUES
# ============================================================

final_values = wealth[:, -1, :]

final_value_df = pd.DataFrame(
    final_values,
    columns=strategy_columns
)

final_value_df.to_csv(
    TABLES / "monte_carlo_final_values.csv",
    index=False
)


# ============================================================
# 9. ANNUAL RETURN AND TAIL RISK
# ============================================================

risk_results = []

for i, strategy in enumerate(strategy_columns):

    annual_returns = (
        final_values[:, i] / INITIAL_CAPITAL
    ) - 1

    losses = -annual_returns

    var_95 = np.quantile(
        losses,
        CONFIDENCE_LEVEL
    )

    es_95 = losses[losses >= var_95].mean()

    risk_results.append({
        "Strategy": strategy,
        "Mean Annual Return": annual_returns.mean(),
        "Median Annual Return": np.median(annual_returns),
        "Annual Return Volatility": annual_returns.std(ddof=1),
        "VaR 95%": var_95,
        "Expected Shortfall 95%": es_95,
        "Probability of Loss": (annual_returns < 0).mean(),
        "Probability of 10% Loss": (annual_returns <= -0.10).mean()
    })

risk_summary = pd.DataFrame(risk_results)

risk_summary.to_csv(
    TABLES / "monte_carlo_risk_summary.csv",
    index=False
)

print("\nMONTE CARLO RISK SUMMARY")
print(risk_summary.round(5).to_string(index=False))


# ============================================================
# 10. MAXIMUM DRAWDOWN
# ============================================================

drawdown_results = []

for i, strategy in enumerate(strategy_columns):

    paths = np.column_stack([
        np.full(SIMULATIONS, INITIAL_CAPITAL),
        wealth[:, :, i]
    ])

    running_max = np.maximum.accumulate(
        paths,
        axis=1
    )

    drawdowns = paths / running_max - 1

    max_drawdowns = drawdowns.min(axis=1)

    drawdown_results.append({
        "Strategy": strategy,
        "Average Maximum Drawdown": max_drawdowns.mean(),
        "Median Maximum Drawdown": np.median(max_drawdowns),
        "Worst Simulated Drawdown": max_drawdowns.min()
    })

drawdown_summary = pd.DataFrame(drawdown_results)

drawdown_summary.to_csv(
    TABLES / "monte_carlo_drawdown_summary.csv",
    index=False
)

print("\nMAXIMUM DRAWDOWN SUMMARY")
print(drawdown_summary.round(5).to_string(index=False))


# ============================================================
# 11. ANNUAL RETURN DISTRIBUTION CHART
# ============================================================

plt.figure(figsize=(12, 7))

for strategy in strategy_columns:

    annual_returns = (
        final_value_df[strategy] / INITIAL_CAPITAL
    ) - 1

    plt.hist(
        annual_returns,
        bins=80,
        density=True,
        alpha=0.30,
        label=strategy
    )

plt.title("Monte Carlo Simulated Annual Return Distributions")
plt.xlabel("Annual Return")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    CHARTS / "monte_carlo_return_distributions.png",
    dpi=300
)

plt.close()


# ============================================================
# 12. SAMPLE WEALTH PATHS
# ============================================================

plt.figure(figsize=(12, 7))

days = np.arange(TRADING_DAYS + 1)

for i, strategy in enumerate(strategy_columns):

    for path in range(20):

        sample_path = np.concatenate([
            [INITIAL_CAPITAL],
            wealth[path, :, i]
        ])

        plt.plot(
            days,
            sample_path,
            alpha=0.15
        )

plt.title("Monte Carlo Sample Wealth Paths")
plt.xlabel("Trading Days")
plt.ylabel("Portfolio Value (₹)")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    CHARTS / "monte_carlo_sample_paths.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. SAVE SIMULATION METADATA
# ============================================================

metadata = pd.DataFrame({
    "Parameter": [
        "Number of simulations",
        "Trading days per simulation",
        "Initial capital (INR)",
        "Confidence level",
        "Random seed",
        "Historical observations",
        "Start date",
        "End date",
        "Net hedge transaction cost scenario"
    ],
    "Value": [
        SIMULATIONS,
        TRADING_DAYS,
        INITIAL_CAPITAL,
        CONFIDENCE_LEVEL,
        RANDOM_SEED,
        len(returns),
        returns["Date"].min().date(),
        returns["Date"].max().date(),
        "Moderate (1 bps)"
    ]
})

metadata.to_csv(
    TABLES / "monte_carlo_simulation_metadata.csv",
    index=False
)


# ============================================================
# 14. FINAL VALIDATION
# ============================================================

print("\nOUTPUT FILES")
print("------------------------------")
print("monte_carlo_final_values.csv")
print("monte_carlo_risk_summary.csv")
print("monte_carlo_drawdown_summary.csv")
print("monte_carlo_simulation_metadata.csv")
print("monte_carlo_return_distributions.png")
print("monte_carlo_sample_paths.png")

print("\nMonte Carlo simulation finished successfully.")
