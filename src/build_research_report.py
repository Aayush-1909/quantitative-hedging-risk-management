
from pathlib import Path
import pandas as pd
import numpy as np

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "outputs" / "tables"
PROCESSED = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "report"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = REPORT_DIR / "Quantitative_Hedging_Research_Report.docx"


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required report source missing: {path}")
    return pd.read_csv(path)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_table(doc, df, title, max_rows=20):
    if df is None or df.empty:
        return

    doc.add_heading(title, level=2)

    view = df.head(max_rows).copy()
    table = doc.add_table(rows=1, cols=len(view.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    for i, col in enumerate(view.columns):
        cell = table.rows[0].cells[i]
        cell.text = str(col)
        shade_cell(cell, "1F4E78")

        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)
                run.font.size = Pt(8)

    for _, row in view.iterrows():
        cells = table.add_row().cells

        for i, value in enumerate(row):
            if pd.isna(value):
                text = ""
            elif isinstance(value, (float, np.floating)):
                text = f"{value:,.3f}"
            else:
                text = str(value)

            cells[i].text = text
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

            for paragraph in cells[i].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(7.5)

    doc.add_paragraph()


def add_bullet(doc, text):
    doc.add_paragraph(text, style="List Bullet")


def add_body(doc, heading, paragraphs):
    doc.add_heading(heading, level=1)
    for paragraph in paragraphs:
        doc.add_paragraph(paragraph)


# ---------------------------------------------------------
# LOAD ACTUAL PROJECT RESULTS
# ---------------------------------------------------------

comparison = read_csv(
    TABLES / "final_futures_options_comparison.csv"
)

daily = read_csv(
    PROCESSED / "final_futures_options_daily_comparison.csv"
)

stress = read_csv(
    TABLES / "final_historical_stress_comparison.csv"
)

mc = read_csv(
    TABLES / "monte_carlo_risk_summary.csv"
)

bootstrap = read_csv(
    TABLES / "block_bootstrap_futures_options_summary.csv"
)

block_sensitivity = read_csv(
    TABLES / "block_length_sensitivity.csv"
)

iv_sensitivity = read_csv(
    TABLES / "protective_put_iv_sensitivity_summary.csv"
)

options_costs = read_csv(
    TABLES / "protective_put_transaction_cost_summary.csv"
)

futures_costs = read_csv(
    TABLES / "risk_cost_tradeoff_summary.csv"
)

options_master = read_csv(
    PROCESSED / "nifty_put_options_full_history_with_lot_sizes.csv"
)

futures_master = read_csv(
    PROCESSED / "nifty_futures_continuous_corrected.csv"
)

portfolio_returns = read_csv(
    PROCESSED / "comparison_daily_returns.csv"
)


# ---------------------------------------------------------
# VALIDATE CORE DATA BEFORE REPORT GENERATION
# ---------------------------------------------------------

daily["Date"] = pd.to_datetime(daily["Date"])

if daily["Date"].nunique() != 980:
    raise ValueError("Expected 980 aligned daily observations.")

if daily.duplicated(
    subset=[
        "Date", "Portfolio", "Strategy",
        "Method", "Cost_Scenario"
    ]
).any():
    raise ValueError("Duplicate daily strategy observations found.")

if daily["Daily_Return"].isna().any():
    raise ValueError("Missing daily strategy returns found.")

if len(options_master) != 525397:
    raise ValueError("Options master row count differs from audited count.")

if len(comparison) != 20:
    raise ValueError("Final comparison should contain 20 rows.")


# ---------------------------------------------------------
# SELECT MAIN COMPARISON RESULTS
# ---------------------------------------------------------

selected_rows = []

for portfolio in ["Reliance", "Diversified Portfolio"]:

    subset = comparison[
        comparison["Portfolio"] == portfolio
    ]

    selections = [
        ("Unhedged", "No hedge"),
        ("Rolling Futures Hedge", "Moderate (1 bp)"),
        ("ATM Protective Put", "Base"),
        ("2% OTM Protective Put", "Base"),
        ("5% OTM Protective Put", "Base")
    ]

    for strategy, cost in selections:

        match = subset[
            (subset["Strategy"] == strategy)
            & (subset["Cost_Scenario"] == cost)
        ]

        if len(match) == 1:
            selected_rows.append(match.iloc[0])

main_comparison = pd.DataFrame(selected_rows)

main_columns = [
    "Portfolio",
    "Strategy",
    "Cost_Scenario",
    "Cumulative_Return_Percent",
    "Annualised_Volatility_Percent",
    "Maximum_Drawdown_Percent",
    "VaR_95_Percent",
    "ES_95_Percent"
]

main_comparison = main_comparison[main_columns]


# ---------------------------------------------------------
# STRESS TEST SUMMARY
# ---------------------------------------------------------

stress_summary = (
    stress[
        stress["Coverage_Status"].astype(str).str.lower().eq("complete")
    ]
    .groupby(
        ["Portfolio", "Strategy", "Method", "Cost_Scenario"],
        as_index=False
    )
    .agg(
        Mean_Stress_Return_Percent=(
            "Strategy_Cumulative_Return_pct", "mean"
        ),
        Mean_Protection_vs_Unhedged_pp=(
            "Protection_vs_Unhedged_pp", "mean"
        ),
        Stress_Windows=("Start_Date", "nunique")
    )
)

stress_summary = stress_summary[
    stress_summary["Strategy"].isin([
        "Unhedged",
        "Rolling Futures Hedge",
        "ATM Protective Put",
        "2% OTM Protective Put",
        "5% OTM Protective Put"
    ])
]


# ---------------------------------------------------------
# BLOCK BOOTSTRAP: 20-DAY RESULTS
# ---------------------------------------------------------

bootstrap_20 = bootstrap[
    bootstrap["Block Length"] == 20
].copy()

bootstrap_columns = [
    "Strategy",
    "Annual Return Volatility",
    "VaR 95%",
    "Expected Shortfall 95%",
    "Average Maximum Drawdown"
]

bootstrap_20 = bootstrap_20[bootstrap_columns]


# ---------------------------------------------------------
# CREATE DOCUMENT
# ---------------------------------------------------------

doc = Document()

section = doc.sections[0]
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.7)
section.left_margin = Inches(0.8)
section.right_margin = Inches(0.8)

styles = doc.styles
styles["Normal"].font.name = "Times New Roman"
styles["Normal"].font.size = Pt(11)

for style_name in ["Heading 1", "Heading 2"]:
    styles[style_name].font.name = "Times New Roman"
    styles[style_name].font.color.rgb = RGBColor(31, 78, 121)


# ---------------------------------------------------------
# TITLE PAGE
# ---------------------------------------------------------

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

run = p.add_run("\n\nQUANTITATIVE EVALUATION OF\n")
run.bold = True
run.font.size = Pt(20)

run = p.add_run(
    "DERIVATIVE-BASED HEDGING STRATEGIES\n"
    "IN THE INDIAN EQUITY MARKET"
)
run.bold = True
run.font.size = Pt(19)

p = doc.add_paragraph(
    "\nA comparative empirical study of NIFTY index futures "
    "and protective put options"
)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

p = doc.add_paragraph(
    "\n\nResearch Project\n\n"
    "Prepared by: __________________________\n\n"
    "Institution: ____________________________\n\n"
    "Department: ___________________________\n\n"
    "Academic Year: ________________________"
)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_page_break()


# ---------------------------------------------------------
# ABSTRACT
# ---------------------------------------------------------

doc.add_heading("Abstract", level=1)

doc.add_paragraph(
    "This study evaluates derivative-based hedging strategies for "
    "Indian equity exposures using Reliance Industries and an "
    "equal-weighted diversified portfolio of seven Indian listed "
    "companies. NIFTY 50 index futures and NIFTY protective put "
    "options are examined as alternative instruments for reducing "
    "portfolio risk."
)

doc.add_paragraph(
    "The empirical analysis uses historical equity and index data, "
    "NSE historical futures records and NSE historical NIFTY put-option "
    "records. The main comparative backtest contains 980 aligned "
    "trading-day observations from 1 November 2022 to 23 October 2026. "
    "Risk is assessed through annualised volatility, maximum drawdown, "
    "Value at Risk and Expected Shortfall. Transaction costs, historical "
    "stress periods, Gaussian Monte Carlo simulation and historical "
    "block-bootstrap simulation are also examined."
)

doc.add_paragraph(
    "The results indicate that the rolling NIFTY futures strategy "
    "provides stronger overall volatility and tail-risk reduction "
    "than the tested protective-put strategies. ATM protective puts "
    "also reduce risk in several portfolio comparisons, while the "
    "5% out-of-the-money strategy performs poorly on several risk "
    "measures. These findings are conditional on the selected "
    "hedging rules, historical sample and option valuation assumptions."
)


# ---------------------------------------------------------
# 1. INTRODUCTION
# ---------------------------------------------------------

add_body(doc, "1. Introduction", [
    "Equity portfolios are exposed to market risk arising from changes "
    "in security prices, market-wide movements, volatility and unexpected "
    "economic events. Derivative instruments can be used to alter this "
    "risk exposure without necessarily liquidating the underlying "
    "portfolio.",

    "Index futures provide linear exposure: gains or losses on the "
    "futures position offset part of the movement in the underlying "
    "equity portfolio. Protective put options provide asymmetric "
    "payoffs because the holder has the right, but not the obligation, "
    "to sell at the strike price.",

    "The purpose of this research is to compare these approaches using "
    "historical Indian market data and a consistent backtesting period."
])


# ---------------------------------------------------------
# 2. OBJECTIVES
# ---------------------------------------------------------

doc.add_heading("2. Research Objectives", level=1)

for item in [
    "Measure the historical risk characteristics of Reliance Industries "
    "and a diversified Indian equity portfolio.",
    "Estimate hedge ratios for NIFTY index futures.",
    "Evaluate fixed, rolling and quarterly futures hedging approaches.",
    "Evaluate ATM, 2% OTM and 5% OTM protective put strategies.",
    "Incorporate estimated transaction costs into strategy returns.",
    "Compare risk reduction using volatility, drawdown, VaR and ES.",
    "Examine performance during selected historical market stress windows.",
    "Assess simulation results using Gaussian Monte Carlo and historical "
    "block-bootstrap methods.",
    "Identify the limitations and practical implications of each strategy."
]:
    add_bullet(doc, item)


# ---------------------------------------------------------
# 3. DATA AND PORTFOLIO CONSTRUCTION
# ---------------------------------------------------------

add_body(doc, "3. Data and Portfolio Construction", [
    "The study uses historical daily market data covering approximately "
    "five years, from October 2021 to October 2026. The underlying "
    "equity and NIFTY 50 data were collected using Yahoo Finance data "
    "accessed through Python. Historical NIFTY futures and options "
    "records were processed from NSE archives.",

    "The single-stock case study is Reliance Industries. The diversified "
    "portfolio contains HDFC Bank, TCS, ITC, Sun Pharmaceutical, Larsen "
    "& Toubro, Bharti Airtel and Maruti Suzuki. The portfolio uses equal "
    "weights of one-seventh for each constituent.",

    "The portfolio return series is constructed from adjusted closing "
    "prices. The NIFTY 50 benchmark uses the available index closing "
    "series. It is a price-index series rather than a total-return index; "
    "this is an important limitation because dividends are not included "
    "in the benchmark return series.",

    "The complete historical NIFTY put-options master contains "
    f"{len(options_master):,} records. The corrected NIFTY futures "
    f"dataset contains {len(futures_master):,} records. The final "
    "strategy comparison uses 980 common trading dates from "
    "1 November 2022 to 23 October 2026."
])

add_table(
    doc,
    pd.DataFrame({
        "Dataset": [
            "Historical NIFTY put options",
            "Corrected NIFTY futures",
            "Underlying portfolio daily returns",
            "Final aligned strategy observations"
        ],
        "Records": [
            len(options_master),
            len(futures_master),
            len(portfolio_returns),
            daily["Date"].nunique()
        ]
    }),
    "Table 1. Dataset coverage"
)


# ---------------------------------------------------------
# 4. RISK MEASUREMENT
# ---------------------------------------------------------

add_body(doc, "4. Risk Measurement Framework", [
    "Annualised volatility is calculated as the standard deviation "
    "of daily returns multiplied by the square root of 252. Maximum "
    "drawdown measures the largest peak-to-trough decline in the "
    "cumulative portfolio value.",

    "Historical Value at Risk at the 95% and 99% confidence levels "
    "measures the relevant loss quantile. Expected Shortfall measures "
    "the average loss in the tail beyond the corresponding VaR "
    "threshold. In this report, VaR and ES are presented as positive "
    "loss magnitudes in the comparative tables.",

    "The risk-reduction percentage is calculated as the reduction "
    "in a risk measure relative to the corresponding unhedged "
    "portfolio. A negative risk reduction indicates that the hedged "
    "strategy increased the measured risk."
])

doc.add_paragraph(
    "Annualised volatility = Standard deviation of daily returns × √252"
)

doc.add_paragraph(
    "Hedge ratio (minimum variance) = Covariance(asset return, "
    "index return) / Variance(index return)"
)


# ---------------------------------------------------------
# 5. FUTURES METHODOLOGY
# ---------------------------------------------------------

add_body(doc, "5. NIFTY Futures Hedging Methodology", [
    "The futures hedge uses NIFTY index futures to offset part of the "
    "market exposure of the underlying portfolio. The minimum-variance "
    "hedge ratio is estimated from the relationship between portfolio "
    "returns and NIFTY returns.",

    "The rolling hedge ratio is estimated using a 252-trading-day "
    "rolling covariance and variance calculation, shifted by one day "
    "to avoid using future information. The target hedge exposure "
    "is based on the prior-day portfolio value and the selected hedge "
    "target.",

    "The number of futures contracts is determined using the hedge "
    "target, estimated hedge ratio and prior-day futures contract "
    "notional. Historical contract lot sizes are incorporated. "
    "The continuous futures series applies a defined near-month "
    "selection and rollover procedure.",

    "The main comparison uses the rolling futures strategy and a "
    "moderate transaction-cost scenario of one basis point. Low "
    "and high transaction-cost sensitivities are also retained."
])


# ---------------------------------------------------------
# 6. PROTECTIVE PUT METHODOLOGY
# ---------------------------------------------------------

add_body(doc, "6. Protective Put Methodology", [
    "Three NIFTY put-option moneyness categories are examined: "
    "at-the-money, 2% out-of-the-money and 5% out-of-the-money. "
    "Historical option records are filtered using defined moneyness "
    "bands and an expiry-selection rule targeting approximately "
    "30 calendar days to expiry.",

    "The portfolio strategy initiates new protective-put positions "
    "on a schedule of every 21 trading days. Contract quantities are "
    "sized using the estimated put delta, rolling hedge ratio, "
    "portfolio value and the 50% hedge target. Existing live put "
    "exposure is considered when calculating remaining target "
    "exposure for a new position.",

    "Historical closing option premiums are used for entry costs "
    "when the selected contract has positive trading volume. "
    "At expiry, the option payoff is calculated from the strike "
    "and the available underlying NIFTY spot value.",

    "Between entry and expiry, option positions are revalued using "
    "the Black–Scholes model. The implied volatility estimated from "
    "the entry premium is held constant during the position's life. "
    "Consequently, intermediate daily option values are model-based "
    "estimates rather than observed historical option closing prices.",

    "The strategy is a periodically initiated, delta-sized protective "
    "put strategy. It does not continuously rebalance existing "
    "contracts to maintain a constant daily delta."
])


# ---------------------------------------------------------
# 7. TRANSACTION COSTS
# ---------------------------------------------------------

add_body(doc, "7. Transaction Costs", [
    "Futures transaction costs are examined through low, moderate "
    "and high basis-point scenarios applied to turnover. Protective "
    "put transaction costs include estimated brokerage, exchange "
    "charges, statutory charges, GST, stamp duty and applicable "
    "exercise-related charges.",

    "A conservative option-cost sensitivity is also included. "
    "The conservative case applies a hypothetical monthly minimum "
    "charge adjustment under the assumptions encoded in the "
    "transaction-cost script. It should not be interpreted as "
    "a verified invoice from a particular broker.",

    "Historical exchange charge schedules and lot-size rules should "
    "be independently checked against the relevant NSE circulars "
    "before treating the estimated costs as exact executable costs."
])


# ---------------------------------------------------------
# 8. EMPIRICAL RESULTS
# ---------------------------------------------------------

doc.add_heading("8. Empirical Results", level=1)

doc.add_paragraph(
    "Table 2 presents the principal strategy comparison. The "
    "figures are taken directly from the final comparison dataset. "
    "The futures row uses the moderate one-basis-point cost scenario; "
    "the protective-put rows use the base transaction-cost scenario."
)

add_table(
    doc,
    main_comparison,
    "Table 2. Main futures and protective-put comparison",
    max_rows=10
)

doc.add_paragraph(
    "The results should be interpreted separately for the single-stock "
    "and diversified-portfolio cases. The use of NIFTY index derivatives "
    "against an individual stock or a seven-stock basket introduces "
    "basis risk: the underlying exposure and the hedging index do not "
    "move perfectly together."
)


# ---------------------------------------------------------
# 9. HISTORICAL STRESS TESTING
# ---------------------------------------------------------

add_body(doc, "9. Historical Stress Testing", [
    "Historical stress windows are identified from severe rolling "
    "NIFTY 50 declines over 20-trading-day and 60-trading-day periods. "
    "The selected windows are applied to the unhedged, futures and "
    "protective-put return series.",

    "Eight stress windows overlap the common strategy backtest period. "
    "Two earlier windows are outside the aligned backtest period and "
    "are therefore excluded from the strategy comparison.",

    "The selected windows overlap one another and should not be treated "
    "as eight statistically independent crisis events. In addition, "
    "the option stress results depend on the model-based daily "
    "revaluation assumption described in Section 6."
])

add_table(
    doc,
    stress_summary,
    "Table 3. Average strategy performance across covered stress windows",
    max_rows=20
)


# ---------------------------------------------------------
# 10. MONTE CARLO
# ---------------------------------------------------------

add_body(doc, "10. Gaussian Monte Carlo Simulation", [
    "A multivariate Gaussian simulation is used to generate "
    "10,000 simulated one-year paths of 252 trading days. The "
    "historical return means and covariance structure provide "
    "the simulation inputs. The simulation evaluates the "
    "distribution of annual outcomes, downside risk and "
    "maximum drawdown.",

    "The Gaussian assumption is restrictive. It does not fully "
    "capture fat-tailed returns, volatility clustering, regime "
    "changes or time-varying correlations. Its results are "
    "therefore treated as a model-based scenario analysis rather "
    "than a forecast."
])

add_table(
    doc,
    mc,
    "Table 4. Gaussian Monte Carlo risk summary",
    max_rows=10
)


# ---------------------------------------------------------
# 11. BLOCK BOOTSTRAP
# ---------------------------------------------------------

add_body(doc, "11. Historical Block-Bootstrap Simulation", [
    "A historical block-bootstrap simulation is used to complement "
    "the Gaussian Monte Carlo analysis. Consecutive blocks of "
    "historical daily returns are resampled to preserve some "
    "short-run dependence and clustering in the observed return "
    "series.",

    "The analysis uses block lengths of 10, 20 and 40 trading days, "
    "with 10,000 simulated paths for each block length. The "
    "20-day block results are presented as the central comparison, "
    "while the other block lengths provide sensitivity analysis.",

    "Block resampling retains historical observations rather than "
    "assuming normally distributed daily returns. However, it "
    "cannot generate market conditions more extreme than those "
    "represented in the historical sample, and results depend "
    "on the selected block length."
])

add_table(
    doc,
    bootstrap_20,
    "Table 5. Twenty-day block-bootstrap risk results",
    max_rows=20
)

add_table(
    doc,
    block_sensitivity,
    "Table 6. Block-length sensitivity",
    max_rows=18
)


# ---------------------------------------------------------
# 12. IMPLIED VOLATILITY SENSITIVITY
# ---------------------------------------------------------

add_body(doc, "12. Implied-Volatility Sensitivity", [
    "The option valuation model is tested under lower, base and "
    "higher implied-volatility assumptions. The sensitivity analysis "
    "changes the volatility used for daily mark-to-market valuation "
    "while keeping entry premiums, strikes, contract quantities "
    "and expiry payoffs unchanged.",

    "The sensitivity analysis isolates the impact of the constant "
    "implied-volatility valuation assumption. It is not a full "
    "simulation of changing implied volatility, volatility skew "
    "or volatility-surface dynamics."
])

add_table(
    doc,
    iv_sensitivity,
    "Table 7. Protective-put implied-volatility sensitivity",
    max_rows=18
)


# ---------------------------------------------------------
# 13. COST RESULTS
# ---------------------------------------------------------

doc.add_heading("13. Cost and Net Performance Analysis", level=1)

add_table(
    doc,
    futures_costs,
    "Table 8. Futures hedge cost and risk trade-off",
    max_rows=10
)

add_table(
    doc,
    options_costs,
    "Table 9. Protective-put transaction-cost summary",
    max_rows=10
)


# ---------------------------------------------------------
# 14. DISCUSSION
# ---------------------------------------------------------

add_body(doc, "14. Discussion", [
    "The empirical comparison indicates that the rolling NIFTY "
    "futures strategy achieves stronger overall volatility reduction "
    "than the tested protective-put strategies in the main aligned "
    "backtest. The diversified portfolio generally benefits more "
    "from index hedging than Reliance, reflecting differences in "
    "their historical relationships with the NIFTY 50.",

    "ATM protective puts provide a degree of downside protection "
    "but require premium expenditure. The 2% OTM and 5% OTM "
    "strategies have different payoff profiles and should not be "
    "judged solely by their option premiums. In this sample, "
    "the 5% OTM strategy increases volatility in the principal "
    "comparison for both portfolios.",

    "Futures provide a relatively direct and scalable hedge but "
    "can introduce basis risk and require contract rollover and "
    "margin management. Protective puts provide convex downside "
    "payoffs and limit the option buyer's loss to the premium, "
    "but the cost of protection can reduce portfolio returns.",

    "The Gaussian Monte Carlo and block-bootstrap results do not "
    "produce identical risk estimates. This difference reinforces "
    "the importance of model choice and sensitivity analysis when "
    "evaluating hedging strategies."
])


# ---------------------------------------------------------
# 15. LIMITATIONS
# ---------------------------------------------------------

doc.add_heading("15. Limitations", level=1)

limitations = [
    "The NIFTY 50 benchmark series is a price index rather than "
    "a total-return index.",

    "Index futures used to hedge Reliance and the diversified "
    "portfolio create basis risk.",

    "Intermediate protective-put valuations are model-based "
    "Black–Scholes estimates using constant entry implied volatility, "
    "not observed daily option market prices.",

    "The option backtest uses historical closing premiums and "
    "positive-volume filters. Closing prices do not guarantee "
    "execution at the displayed price for the required quantity.",

    "Some historical option expiry observations are unavailable "
    "or occur beyond the end of the underlying spot dataset. "
    "Such trades are excluded rather than assigned invented values.",

    "The transaction-cost model uses historical assumptions that "
    "require further verification against official exchange circulars "
    "and broker-specific charges.",

    "The block-bootstrap simulation depends on the selected block "
    "length and available historical sample.",

    "The Gaussian Monte Carlo model does not capture all features "
    "of real-world financial return distributions.",

    "The stress windows overlap and are not independent events.",

    "The study does not model interest-rate derivatives or "
    "interest-rate risk as a separate empirical case study."
]

for item in limitations:
    add_bullet(doc, item)


# ---------------------------------------------------------
# 16. CONCLUSION
# ---------------------------------------------------------

add_body(doc, "16. Conclusion", [
    "This research compares NIFTY futures and protective put options "
    "as tools for managing Indian equity portfolio risk. It combines "
    "historical data preparation, portfolio construction, hedge-ratio "
    "estimation, derivatives backtesting, transaction-cost analysis, "
    "stress testing and simulation.",

    "Within the sample and assumptions examined, rolling NIFTY "
    "futures provide the strongest overall volatility and tail-risk "
    "reduction. ATM protective puts also provide useful protection "
    "in selected comparisons, while the tested 5% OTM strategy "
    "does not consistently reduce risk.",

    "The findings are not universal recommendations. They depend "
    "on the underlying portfolio, hedge ratio, contract selection, "
    "transaction costs, option valuation assumptions and market "
    "conditions. Further work using observed daily option quotes, "
    "time-varying implied volatility, alternative bootstrap methods "
    "and more detailed execution-cost data would strengthen the "
    "analysis."
])


# ---------------------------------------------------------
# REFERENCES
# ---------------------------------------------------------

doc.add_heading("17. References", level=1)

references = [
    "Black, F., & Scholes, M. (1973). The pricing of options and "
    "corporate liabilities. Journal of Political Economy, 81(3), 637–654.",

    "Markowitz, H. (1952). Portfolio selection. The Journal of Finance, "
    "7(1), 77–91.",

    "Efron, B., & Tibshirani, R. J. (1993). An Introduction to the "
    "Bootstrap. Chapman & Hall.",

    "McNeil, A. J., Frey, R., & Embrechts, P. (2015). Quantitative "
    "Risk Management: Concepts, Techniques and Tools. Princeton "
    "University Press.",

    "Hull, J. C. Options, Futures, and Other Derivatives. Pearson. "
    "(Edition and publication year to be matched to the copy consulted.)",

    "National Stock Exchange of India. Historical derivatives "
    "contract data and bhavcopy archives. https://www.nseindia.com/",

    "Yahoo Finance. Historical market data accessed through the "
    "Python yfinance package. https://finance.yahoo.com/",

    "Python Software Foundation. Python documentation. "
    "https://docs.python.org/3/",

    "The pandas development team. pandas documentation. "
    "https://pandas.pydata.org/docs/"
]

for reference in references:
    doc.add_paragraph(reference, style="List Number")


# ---------------------------------------------------------
# APPENDIX
# ---------------------------------------------------------

doc.add_heading("Appendix A. Reproducibility and Project Files", level=1)

doc.add_paragraph(
    "The project uses Python scripts, processed CSV datasets, "
    "historical market-data archives, charts and an Excel workbook. "
    "The consolidated workbook is outputs/quantitative_hedging_workbook.xlsx. "
    "The principal daily comparison dataset is "
    "data/processed/final_futures_options_daily_comparison.csv. "
    "The final summary table is "
    "outputs/tables/final_futures_options_comparison.csv."
)

doc.add_paragraph(
    "The final aligned comparison contains "
    f"{daily['Date'].nunique():,} trading dates, from "
    f"{daily['Date'].min().date()} to {daily['Date'].max().date()}."
)

doc.add_paragraph(
    "This document is a research draft. Before academic submission, "
    "the author should verify all exchange circulars, complete the "
    "bibliographic details of consulted editions, add institution-specific "
    "formatting, and review the analysis and assumptions with the "
    "project supervisor."
)


# ---------------------------------------------------------
# HEADER AND FOOTER
# ---------------------------------------------------------

for section in doc.sections:

    header = section.header.paragraphs[0]
    header.text = (
        "QUANTITATIVE HEDGING STRATEGIES | RESEARCH REPORT"
    )
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Quantitative Hedging Research Project")


# ---------------------------------------------------------
# SAVE AND VERIFY
# ---------------------------------------------------------

doc.save(OUTPUT)

if not OUTPUT.exists() or OUTPUT.stat().st_size == 0:
    raise RuntimeError("Report file was not created correctly.")

print("\nRESEARCH REPORT CREATED")
print("=" * 55)
print("Output:", OUTPUT)
print("File size:", f"{OUTPUT.stat().st_size:,}", "bytes")
print("Final comparison rows:", len(comparison))
print("Daily observations:", daily["Date"].nunique())
print("Options master records:", f"{len(options_master):,}")
print("Futures master records:", f"{len(futures_master):,}")
print("Stress comparison rows:", len(stress))
print("Monte Carlo result rows:", len(mc))
print("Block-bootstrap result rows:", len(bootstrap))
print("\nReport generation and basic validation completed.")
