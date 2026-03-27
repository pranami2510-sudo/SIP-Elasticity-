from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.graphics.gofplots import qqplot
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson

try:
    import seaborn as sns
except ImportError:  # optional dependency
    sns = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
CHARTS_DIR = OUTPUT_DIR / "charts"


MONTH_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

EQUITY_KEYWORDS = [
    "equity",
    "large cap",
    "mid cap",
    "small cap",
    "multi cap",
    "flexi cap",
    "elss",
    "sectoral",
]


def discover_files(input_dir: Path) -> Tuple[List[Path], List[Path]]:
    amfi_files = sorted(input_dir.glob("am*.xls"))
    nifty_files = sorted(input_dir.glob("NIFTY*.csv"))
    return amfi_files, nifty_files


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_month_from_filename(file_path: Path) -> Optional[pd.Timestamp]:
    name = file_path.stem.lower()
    match = re.search(r"am([a-z]{3})(\d{4})repo", name)
    if not match:
        return None
    month_txt, year_txt = match.groups()
    month_num = MONTH_MAP.get(month_txt)
    if not month_num:
        return None
    return pd.Timestamp(year=int(year_txt), month=month_num, day=1)


def safe_to_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.replace("cr", "", case=False, regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def locate_amfi_table(df_raw: pd.DataFrame) -> Optional[pd.DataFrame]:
    expected_headers = [
        "category/sub category",
        "open ended aaum",
        "close ended aaum",
        "interval aaum",
        "total aaum",
    ]
    normalized = df_raw.copy()
    normalized = normalized.map(normalize_text)

    for idx in normalized.index:
        row_values = normalized.loc[idx].tolist()
        if all(any(hdr in cell for cell in row_values) for hdr in expected_headers):
            header_row = idx
            table = df_raw.loc[header_row:].reset_index(drop=True)
            headers = [normalize_text(v) for v in table.loc[0].tolist()]
            table = table.iloc[1:].copy()
            table.columns = headers
            return table
    return None


def extract_equity_aum_from_scheme_table(df_raw: pd.DataFrame) -> Optional[float]:
    normalized = df_raw.copy().map(normalize_text)

    header_idx = None
    scheme_col = None
    avg_aum_col = None

    for idx in normalized.index:
        row = normalized.loc[idx]
        cols = row.index.tolist()
        for col in cols:
            val = row[col]
            if "scheme name" in val:
                # Look for "Average Net Assets Under Management..." column in same header row.
                candidate = None
                for c2 in cols:
                    v2 = row[c2]
                    if (
                        "average net assets under management" in v2
                        or "average assets under management" in v2
                        or ("average" in v2 and "under management" in v2)
                    ):
                        candidate = c2
                        break
                if candidate is not None:
                    header_idx = idx
                    scheme_col = col
                    avg_aum_col = candidate
                    break
        if header_idx is not None:
            break

    if header_idx is None or scheme_col is None or avg_aum_col is None:
        return None

    table = df_raw.loc[header_idx + 1 :, [scheme_col, avg_aum_col]].copy()
    table.columns = ["Scheme", "Avg_AAUM"]
    table["Scheme_n"] = table["Scheme"].map(normalize_text)

    start_mask = table["Scheme_n"].str.contains(
        "growth/equity oriented schemes|equity oriented schemes", regex=True, na=False
    )
    if not start_mask.any():
        return None
    start_idx = start_mask.idxmax()

    working = table.loc[start_idx + 1 :].copy()

    stop_mask = working["Scheme_n"].str.contains(
        r"sub total|other schemes|close ended schemes|interval schemes|grand total",
        regex=True,
        na=False,
    )
    if stop_mask.any():
        stop_idx = stop_mask.idxmax()
        working = working.loc[: stop_idx - 1]

    working = working[~working["Scheme_n"].eq("")]
    working["Avg_AAUM"] = safe_to_numeric(working["Avg_AAUM"])
    working = working.dropna(subset=["Avg_AAUM"])

    if working.empty:
        return None
    return float(working["Avg_AAUM"].sum())


def process_single_amfi_file(file_path: Path) -> Optional[Dict[str, object]]:
    month = extract_month_from_filename(file_path)
    if month is None:
        return None

    xls = pd.ExcelFile(file_path)
    selected_table = None
    equity_aum_new_format = None
    for sheet in xls.sheet_names:
        raw = pd.read_excel(file_path, sheet_name=sheet, header=None)
        table = locate_amfi_table(raw)
        if table is not None:
            selected_table = table
            break
        if equity_aum_new_format is None:
            equity_aum_new_format = extract_equity_aum_from_scheme_table(raw)

    if selected_table is None and equity_aum_new_format is None:
        return None

    col_map = {}
    if selected_table is not None:
        for col in selected_table.columns:
            ncol = normalize_text(col)
            if "category/sub category" in ncol:
                col_map["category"] = col
            elif "total aaum" in ncol:
                col_map["total_aaum"] = col

    if selected_table is not None and "category" in col_map and "total_aaum" in col_map:
        table = selected_table[[col_map["category"], col_map["total_aaum"]]].copy()
        table.columns = ["Category", "Total_AAUM"]
        table["Category"] = table["Category"].map(normalize_text)
        table["Total_AAUM"] = safe_to_numeric(table["Total_AAUM"])
        table = table.dropna(subset=["Total_AAUM"])

        equity_mask = table["Category"].apply(
            lambda x: any(keyword in x for keyword in EQUITY_KEYWORDS)
        )
        equity_aum = table.loc[equity_mask, "Total_AAUM"].sum()
    else:
        equity_aum = equity_aum_new_format

    if equity_aum is None or pd.isna(equity_aum):
        return None

    return {"Month": month, "Equity_AUM": equity_aum}


def process_amfi_files(amfi_files: List[Path]) -> pd.DataFrame:
    records = []
    for file in amfi_files:
        try:
            result = process_single_amfi_file(file)
            if result is not None:
                records.append(result)
        except Exception as err:
            print(f"[WARN] AMFI parse failed: {file.name} -> {err}")

    if not records:
        return pd.DataFrame(columns=["Month", "Equity_AUM"])

    df = pd.DataFrame(records).drop_duplicates(subset=["Month"]).sort_values("Month")
    return df.reset_index(drop=True)


def process_nifty_files(nifty_files: List[Path]) -> pd.DataFrame:
    frames = []
    for file in nifty_files:
        df = pd.read_csv(file)
        df.columns = [c.strip() for c in df.columns]

        date_col = next((c for c in df.columns if c.lower().startswith("date")), None)
        close_col = next((c for c in df.columns if c.lower().startswith("close")), None)
        if date_col is None or close_col is None:
            print(f"[WARN] Required columns missing in {file.name}")
            continue

        temp = df[[date_col, close_col]].copy()
        temp.columns = ["Date", "Close"]
        temp["Date"] = pd.to_datetime(
            temp["Date"], format="%d-%b-%Y", errors="coerce", dayfirst=True
        )
        temp["Close"] = pd.to_numeric(temp["Close"], errors="coerce")
        temp = temp.dropna(subset=["Date", "Close"])
        frames.append(temp)

    if not frames:
        return pd.DataFrame(columns=["Date", "Close"])

    all_daily = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Date"])
    all_daily = all_daily.sort_values("Date").reset_index(drop=True)
    return all_daily


def daily_to_monthly_nifty(df_daily: pd.DataFrame) -> pd.DataFrame:
    if df_daily.empty:
        return pd.DataFrame(columns=["Month", "Nifty_Close"])
    monthly = (
        df_daily.set_index("Date")["Close"]
        .resample("ME")
        .last()
        .reset_index()
        .rename(columns={"Date": "Month", "Close": "Nifty_Close"})
    )
    monthly["Month"] = monthly["Month"].dt.to_period("M").dt.to_timestamp()
    return monthly


def merge_datasets(amfi_df: pd.DataFrame, nifty_monthly: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(amfi_df, nifty_monthly, on="Month", how="inner")
    merged = merged.sort_values("Month").reset_index(drop=True)
    return merged


def assign_drawdown_duration(drawdown: pd.Series) -> pd.Series:
    duration = []
    months_since_peak = 0
    for dd in drawdown:
        if pd.isna(dd) or abs(dd) < 1e-12:
            months_since_peak = 0
        else:
            months_since_peak += 1
        duration.append(months_since_peak)
    return pd.Series(duration, index=drawdown.index)


def classify_regime(drawdown: float) -> str:
    if pd.isna(drawdown):
        return "Unknown"
    if drawdown > -0.05:
        return "Bull/Stable"
    if -0.15 < drawdown <= -0.05:
        return "Correction"
    if -0.30 < drawdown <= -0.15:
        return "Bear Market"
    return "Crisis"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Peak"] = out["Nifty_Close"].cummax()
    out["Drawdown"] = (out["Nifty_Close"] - out["Peak"]) / out["Peak"]
    out["Drawdown_Depth"] = out["Drawdown"].abs()
    out["Drawdown_Duration"] = assign_drawdown_duration(out["Drawdown"])

    out["AUM_Growth"] = out["Equity_AUM"].pct_change()
    out["Lag_AUM_Growth"] = out["AUM_Growth"].shift(1)
    out["Flow_Momentum_3M"] = out["AUM_Growth"].rolling(3).mean()
    out["Market_Return"] = out["Nifty_Close"].pct_change()
    out["Regime"] = out["Drawdown"].apply(classify_regime)
    out["Post_COVID"] = (out["Month"] >= pd.Timestamp("2020-04-01")).astype(int)
    out["Interaction_DD_PostCOVID"] = out["Drawdown"] * out["Post_COVID"]
    return out


def run_ols(df: pd.DataFrame, y_col: str, x_cols: List[str]) -> Optional[dict]:
    model_df = df[[y_col] + x_cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(model_df) < 12:
        return None

    y = model_df[y_col]
    x = sm.add_constant(model_df[x_cols])
    fit = sm.OLS(y, x).fit()
    robust_fit = sm.OLS(y, x).fit(cov_type="HC3")

    bp_stat, bp_pvalue, _, _ = het_breuschpagan(fit.resid, fit.model.exog)
    dw_stat = durbin_watson(fit.resid)

    return {
        "fit": fit,
        "robust_fit": robust_fit,
        "bp_stat": bp_stat,
        "bp_pvalue": bp_pvalue,
        "dw_stat": dw_stat,
        "nobs": int(fit.nobs),
        "x_cols": x_cols,
        "model_df": model_df,
    }


def _save_actual_vs_fitted_and_residuals(
    model_name: str, fit, model_df: pd.DataFrame, y_col: str, charts_dir: Path
) -> None:
    y_true = model_df[y_col]
    y_hat = fit.fittedvalues
    resid = fit.resid

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    axes[0].scatter(y_true, y_hat, alpha=0.72, color="#1B5E8C")
    lim_low = min(y_true.min(), y_hat.min())
    lim_high = max(y_true.max(), y_hat.max())
    axes[0].plot([lim_low, lim_high], [lim_low, lim_high], linestyle="--", color="#B22222")
    axes[0].set_title(f"{model_name}: Actual vs Fitted")
    axes[0].set_xlabel("Actual AUM Growth")
    axes[0].set_ylabel("Fitted AUM Growth")

    axes[1].scatter(y_hat, resid, alpha=0.72, color="#2D6A4F")
    axes[1].axhline(0, color="#B22222", linestyle="--", linewidth=1.0)
    axes[1].set_title(f"{model_name}: Residuals vs Fitted")
    axes[1].set_xlabel("Fitted AUM Growth")
    axes[1].set_ylabel("Residual")

    axes[2].hist(resid, bins=18, color="#5A189A", alpha=0.82)
    axes[2].set_title(f"{model_name}: Residual Distribution")
    axes[2].set_xlabel("Residual")
    axes[2].set_ylabel("Frequency")

    fig.tight_layout()
    slug = model_name.lower().replace(" ", "_")
    fig.savefig(charts_dir / f"fit_{slug}_diagnostics.png", dpi=180)
    plt.close(fig)


def _save_partial_plots(model_name: str, fit, charts_dir: Path) -> None:
    # Partial regression plots are the closest visual to full multivariate fits per regressor.
    fig = plt.figure(figsize=(6.8 * len(fit.model.exog_names[1:]), 5.6))
    sm.graphics.plot_partregress_grid(fit, fig=fig)
    fig.suptitle(f"{model_name}: Partial Regression Plots", y=1.02)
    fig.tight_layout()
    slug = model_name.lower().replace(" ", "_")
    fig.savefig(charts_dir / f"fit_{slug}_partial_regression.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_qq_plot(model_name: str, fit, charts_dir: Path) -> None:
    fig = plt.figure(figsize=(6.8, 5.6))
    ax = fig.add_subplot(111)
    qqplot(fit.resid, line="s", ax=ax)
    ax.set_title(f"{model_name}: Residual Q-Q Plot")
    fig.tight_layout()
    slug = model_name.lower().replace(" ", "_")
    fig.savefig(charts_dir / f"fit_{slug}_qqplot.png", dpi=180)
    plt.close(fig)


def save_model_fit_charts(
    reg_results: Dict[str, Optional[dict]], charts_dir: Path, y_col: str = "AUM_Growth"
) -> None:
    for model_name, result in reg_results.items():
        if result is None:
            continue
        fit = result["fit"]
        model_df = result["model_df"]
        _save_actual_vs_fitted_and_residuals(model_name, fit, model_df, y_col, charts_dir)
        _save_partial_plots(model_name, fit, charts_dir)
        _save_qq_plot(model_name, fit, charts_dir)


def collect_regression_metrics(model_name: str, result: dict) -> pd.DataFrame:
    fit = result["fit"]
    rows = []
    for var in fit.params.index:
        rows.append(
            {
                "Model": model_name,
                "Variable": var,
                "Coefficient": fit.params[var],
                "t_stat": fit.tvalues[var],
                "p_value": fit.pvalues[var],
                "R2": fit.rsquared,
                "Adj_R2": fit.rsquared_adj,
                "Nobs": result["nobs"],
                "BP_pvalue": result["bp_pvalue"],
                "Durbin_Watson": result["dw_stat"],
            }
        )
    return pd.DataFrame(rows)


def save_charts(df: pd.DataFrame, charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    if sns is not None:
        sns.set_theme(style="whitegrid")
    else:
        plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["Month"], df["Nifty_Close"], linewidth=2.0, color="#174A7E")
    ax.set_title("Nifty 50 Index Level Over Time")
    ax.set_xlabel("Month")
    ax.set_ylabel("Nifty Close")
    fig.tight_layout()
    fig.savefig(charts_dir / "01_nifty_over_time.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["Month"], df["Equity_AUM"], linewidth=2.0, color="#0B7A4B")
    ax.set_title("Equity Mutual Fund AUM Over Time")
    ax.set_xlabel("Month")
    ax.set_ylabel("Equity AUM (Rs Crore)")
    fig.tight_layout()
    fig.savefig(charts_dir / "02_equity_aum_over_time.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(df["Month"], df["Drawdown"], 0, color="#B22222", alpha=0.35)
    ax.plot(df["Month"], df["Drawdown"], color="#7A0000", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Nifty Drawdown Series")
    ax.set_xlabel("Month")
    ax.set_ylabel("Drawdown")
    fig.tight_layout()
    fig.savefig(charts_dir / "03_drawdown_series.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    if sns is not None:
        sns.regplot(
            data=df,
            x="Drawdown",
            y="AUM_Growth",
            scatter_kws={"alpha": 0.65},
            line_kws={"color": "#B22222"},
            ax=ax,
        )
    else:
        clean = df[["Drawdown", "AUM_Growth"]].dropna()
        ax.scatter(clean["Drawdown"], clean["AUM_Growth"], alpha=0.65, color="#204E8A")
        if len(clean) >= 2:
            slope, intercept = np.polyfit(clean["Drawdown"], clean["AUM_Growth"], 1)
            x_grid = np.linspace(clean["Drawdown"].min(), clean["Drawdown"].max(), 100)
            ax.plot(x_grid, intercept + slope * x_grid, color="#B22222", linewidth=1.4)
    ax.set_title("AUM Growth vs Drawdown")
    fig.tight_layout()
    fig.savefig(charts_dir / "04_aum_growth_vs_drawdown.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    if sns is not None:
        sns.scatterplot(
            data=df, x="Drawdown", y="Equity_AUM", hue="Regime", alpha=0.8, ax=ax
        )
    else:
        for regime, grp in df.groupby("Regime"):
            ax.scatter(grp["Drawdown"], grp["Equity_AUM"], alpha=0.8, label=str(regime))
        ax.legend(title="Regime", fontsize=8)
    ax.set_title("Drawdown vs Equity AUM Level")
    fig.tight_layout()
    fig.savefig(charts_dir / "05_drawdown_vs_aum_level.png", dpi=180)
    plt.close(fig)

    rolling_corr = df["AUM_Growth"].rolling(6).corr(df["Market_Return"])
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["Month"], rolling_corr, color="#6A1B9A", linewidth=1.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("6-Month Rolling Correlation: AUM Growth vs Market Return")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rolling Correlation")
    fig.tight_layout()
    fig.savefig(charts_dir / "06_rolling_corr.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    drawdown_period = df.loc[df["Drawdown"] < 0, "AUM_Growth"].dropna()
    if sns is not None:
        sns.histplot(drawdown_period, bins=20, kde=True, ax=ax, color="#204E8A")
    else:
        ax.hist(drawdown_period, bins=20, color="#204E8A", alpha=0.8)
    ax.set_title("Distribution of AUM Growth During Drawdown Months")
    ax.set_xlabel("AUM Growth")
    fig.tight_layout()
    fig.savefig(charts_dir / "07_aum_growth_distribution_drawdowns.png", dpi=180)
    plt.close(fig)


def generate_summary_tables(df: pd.DataFrame, regression_table: pd.DataFrame) -> pd.DataFrame:
    table_drawdowns = (
        df[["Month", "Nifty_Close", "Peak", "Drawdown", "Drawdown_Depth", "Drawdown_Duration"]]
        .copy()
        .assign(Table="Table 1 - Market Drawdowns")
    )

    table_aum_stats = (
        df["AUM_Growth"]
        .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        .rename_axis("Metric")
        .reset_index(name="Value")
        .assign(Table="Table 2 - AUM Growth Statistics")
    )

    table_regime = (
        df.groupby("Regime", dropna=False)["AUM_Growth"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
        .rename(
            columns={
                "count": "Observations",
                "mean": "Avg_AUM_Growth",
                "median": "Median_AUM_Growth",
                "std": "Std_AUM_Growth",
            }
        )
        .assign(Table="Table 4 - Market Regime Analysis")
    )

    table_reg = regression_table.copy()
    table_reg["Table"] = "Table 3 - Regression Results"

    # Flatten to one exportable table with consistent columns.
    outputs = []

    t1 = table_drawdowns.copy()
    t1 = t1.rename(columns={"Month": "Key"})
    outputs.append(t1.astype({"Key": str}))

    t2 = table_aum_stats.copy()
    t2 = t2.rename(columns={"Metric": "Key", "Value": "Value1"})
    outputs.append(t2[["Table", "Key", "Value1"]])

    t3 = table_reg.copy()
    t3["Key"] = t3["Model"] + " | " + t3["Variable"]
    outputs.append(
        t3[
            [
                "Table",
                "Key",
                "Coefficient",
                "t_stat",
                "p_value",
                "R2",
                "Adj_R2",
                "Nobs",
                "BP_pvalue",
                "Durbin_Watson",
            ]
        ]
    )

    t4 = table_regime.copy()
    t4["Key"] = t4["Regime"]
    outputs.append(
        t4[
            [
                "Table",
                "Key",
                "Observations",
                "Avg_AUM_Growth",
                "Median_AUM_Growth",
                "Std_AUM_Growth",
            ]
        ]
    )

    return pd.concat(outputs, ignore_index=True, sort=False)


def scenario_simulation(model_result: Optional[dict]) -> pd.DataFrame:
    scenarios = pd.DataFrame(
        {
            "Scenario": ["10% decline", "20% decline", "30% decline"],
            "Drawdown": [-0.10, -0.20, -0.30],
        }
    )
    if model_result is None:
        scenarios["Predicted_AUM_Growth"] = np.nan
        return scenarios

    fit = model_result["fit"]
    params = fit.params
    const = params.get("const", 0.0)
    beta_dd = params.get("Drawdown", np.nan)
    scenarios["Predicted_AUM_Growth"] = const + beta_dd * scenarios["Drawdown"]
    return scenarios


def generate_research_note(df: pd.DataFrame, reg_results: Dict[str, Optional[dict]]) -> str:
    baseline = reg_results.get("Model 1")
    covid_model = reg_results.get("Structural Break")

    if baseline is None:
        return (
            "Research Note\n"
            "-------------\n"
            "Insufficient monthly observations after cleaning to estimate robust elasticity models. "
            "Please ensure AMFI files are present and correctly structured.\n"
        )

    beta_dd = baseline["fit"].params.get("Drawdown", np.nan)
    p_dd = baseline["fit"].pvalues.get("Drawdown", np.nan)
    sign_desc = "countercyclical" if beta_dd < 0 else "procyclical"

    avg_corr = df.loc[df["Regime"] == "Correction", "AUM_Growth"].mean()
    avg_bear = df.loc[df["Regime"] == "Bear Market", "AUM_Growth"].mean()
    avg_crisis = df.loc[df["Regime"] == "Crisis", "AUM_Growth"].mean()

    text = []
    text.append("SIP Elasticity Research Note")
    text.append("===========================")
    text.append("")
    text.append(
        "Indian retail equity mutual-fund flows show a "
        f"{sign_desc} relation to market stress in the baseline model."
    )
    text.append(
        f"Estimated cancellation elasticity (beta on drawdown) is {beta_dd:.4f} "
        f"with p-value {p_dd:.4f}."
    )
    text.append("")
    text.append("Regime behavior indicates:")
    text.append(f"- Correction regime average AUM growth: {avg_corr:.4%}")
    text.append(f"- Bear market regime average AUM growth: {avg_bear:.4%}")
    text.append(f"- Crisis regime average AUM growth: {avg_crisis:.4%}")
    text.append("")
    text.append(
        "Interpretation: if drawdowns materially reduce AUM growth, retail investors "
        "demonstrate positive cancellation elasticity, weakening the stabilizing role of SIP flows."
    )

    if covid_model is not None:
        inter_beta = covid_model["fit"].params.get("Interaction_DD_PostCOVID", np.nan)
        inter_p = covid_model["fit"].pvalues.get("Interaction_DD_PostCOVID", np.nan)
        text.append(
            "Post-COVID structural break test: interaction elasticity "
            f"{inter_beta:.4f} (p={inter_p:.4f})."
        )
        text.append(
            "A significant interaction implies a regime shift in investor sensitivity after Apr-2020."
        )

    text.append("")
    text.append(
        "Portfolio implication: structurally stable SIP behavior can dampen selloffs, while high "
        "cancellation elasticity can amplify drawdown persistence through weaker incremental bid support."
    )
    return "\n".join(text)


def save_regression_output(
    reg_results: Dict[str, Optional[dict]],
    scenarios: pd.DataFrame,
    research_note: str,
    output_path: Path,
) -> None:
    lines = []
    lines.append("SIP ELASTICITY REGRESSION RESULTS")
    lines.append("================================")
    lines.append("")
    for model_name, result in reg_results.items():
        lines.append(model_name)
        lines.append("-" * len(model_name))
        if result is None:
            lines.append("Insufficient data to estimate this model.")
            lines.append("")
            continue

        fit = result["fit"]
        robust = result["robust_fit"]
        lines.append(str(fit.summary()))
        lines.append("")
        lines.append("Robust HC3 Standard Errors")
        lines.append(str(robust.summary()))
        lines.append("")
        lines.append(
            f"Breusch-Pagan p-value: {result['bp_pvalue']:.6f} | "
            f"Durbin-Watson: {result['dw_stat']:.4f}"
        )
        lines.append("")

    lines.append("Scenario Simulation")
    lines.append("-------------------")
    lines.append(scenarios.to_string(index=False))
    lines.append("")
    lines.append(research_note)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    amfi_files, nifty_files = discover_files(INPUT_DIR)
    print(f"[INFO] Found {len(amfi_files)} AMFI files and {len(nifty_files)} Nifty files.")

    if not nifty_files:
        raise FileNotFoundError("No NIFTY*.csv files found in input/.")
    if not amfi_files:
        raise FileNotFoundError(
            "No AMFI files found (pattern am*.xls) in input/. "
            "Please place AMFI monthly reports into input/."
        )

    amfi_df = process_amfi_files(amfi_files)
    nifty_daily = process_nifty_files(nifty_files)
    nifty_monthly = daily_to_monthly_nifty(nifty_daily)

    merged = merge_datasets(amfi_df, nifty_monthly)
    if merged.empty:
        raise ValueError(
            "Merged dataset is empty. Check AMFI month parsing and overlap with Nifty date range."
        )

    model_df = engineer_features(merged)
    model_df = model_df.replace([np.inf, -np.inf], np.nan)

    model_1 = run_ols(model_df, "AUM_Growth", ["Drawdown"])
    model_2 = run_ols(model_df, "AUM_Growth", ["Drawdown", "Drawdown_Duration"])
    model_3 = run_ols(model_df, "AUM_Growth", ["Drawdown", "Lag_AUM_Growth"])
    model_4 = run_ols(model_df, "AUM_Growth", ["Drawdown", "Market_Return"])
    model_break = run_ols(
        model_df,
        "AUM_Growth",
        ["Drawdown", "Post_COVID", "Interaction_DD_PostCOVID"],
    )

    reg_results = {
        "Model 1": model_1,
        "Model 2": model_2,
        "Model 3": model_3,
        "Model 4": model_4,
        "Structural Break": model_break,
    }

    reg_tables = []
    for name, result in reg_results.items():
        if result is not None:
            reg_tables.append(collect_regression_metrics(name, result))
    regression_table = (
        pd.concat(reg_tables, ignore_index=True) if reg_tables else pd.DataFrame()
    )

    save_charts(model_df, CHARTS_DIR)
    save_model_fit_charts(reg_results, CHARTS_DIR, y_col="AUM_Growth")
    summary_tables = generate_summary_tables(model_df, regression_table)
    scenarios = scenario_simulation(model_1)
    research_note = generate_research_note(model_df, reg_results)

    model_df.to_csv(OUTPUT_DIR / "cleaned_dataset.csv", index=False)
    summary_tables.to_csv(OUTPUT_DIR / "summary_tables.csv", index=False)
    save_regression_output(
        reg_results,
        scenarios,
        research_note,
        OUTPUT_DIR / "regression_results.txt",
    )

    print(f"[OK] Cleaned dataset: {OUTPUT_DIR / 'cleaned_dataset.csv'}")
    print(f"[OK] Summary tables: {OUTPUT_DIR / 'summary_tables.csv'}")
    print(f"[OK] Regression output: {OUTPUT_DIR / 'regression_results.txt'}")
    print(f"[OK] Charts saved in: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
