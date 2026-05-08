import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
 
 
def load_ndx(filepath):
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    data = np.zeros(len(df), dtype=[("date", "datetime64[ns]"), ("ndx", np.float64)])
    data["date"] = df["Date"].values
    data["ndx"]  = df["Close"].values.astype(np.float64)
    opens = df["Open"].values.astype(np.float64)
    return data, opens
 
 
def compute_raw_returns(closes, opens):
    raw = np.empty(len(closes))
    raw[0]  = (closes[0] - opens[0]) / opens[0]
    raw[1:] = closes[1:] / closes[:-1] - 1
    return raw
 
 
def simulate_leveraged(
    data, opens, factor: float,
    borrow_rate: float = 2.5, mgmt_fee: float = 0.9,
    start_date: str = None, end_date: str = None,
):
    mask = np.ones(len(data), dtype=bool)
    if start_date is not None:
        mask &= data["date"] >= np.datetime64(start_date)
    if end_date is not None:
        mask &= data["date"] <= np.datetime64(end_date)
    data, opens = data[mask], opens[mask]
    closes      = data["ndx"]
    raw_returns = compute_raw_returns(closes, opens)
    annual_cost = mgmt_fee + borrow_rate * (factor - 1)
    daily_decay = (1.0 - annual_cost / 100.0) ** (1.0 / 252)
    lev_closes  = opens[0] * np.cumprod((1.0 + factor * raw_returns) * daily_decay)
    result      = np.zeros(len(closes), dtype=[("date", "datetime64[ns]"), ("ndx_leveraged", np.float64)])
    result["date"], result["ndx_leveraged"] = data["date"], lev_closes
    return result
 
 
def sweep_optimal_leverage(raw_returns, dates, factors, daily_decay):
    sample_dates = pd.date_range(dates[0], dates[-252], freq="QS")
    best_factors, best_returns, plot_dates = [], [], []
    n_total = len(sample_dates)
    for i, sd in enumerate(sample_dates):
        idx = int(np.searchsorted(dates, sd))
        if idx >= len(raw_returns) - 252:
            continue
        r, n_days = raw_returns[idx:], len(raw_returns) - idx
        leveraged  = np.maximum(1.0 + factors[np.newaxis, :] * r[:, np.newaxis], 0.0)
        log_final  = np.sum(np.log(np.maximum(leveraged * daily_decay, 1e-300)), axis=0)
        annualized = (np.exp(log_final) ** (252.0 / n_days) - 1) * 100
        best_idx   = int(np.argmax(annualized))
        best_factors.append(factors[best_idx])
        best_returns.append(annualized[best_idx])
        plot_dates.append(sd)
        print(f"\r{i + 1}/{n_total} ({(i + 1) / n_total * 100:.1f}%)", end="", flush=True)
    print()
    return best_factors, best_returns, plot_dates
 
 
def compute_dca(sd, opt_factor, raw_returns, dates, daily_decay, factors):
    first_idx  = int(np.searchsorted(dates, sd))
    opt_decay  = daily_decay[int(np.argmin(np.abs(factors - opt_factor)))]
    r_dca      = raw_returns[first_idx:]
    lev_m      = np.maximum(1.0 + opt_factor * r_dca, 0.0) * opt_decay
    lev_prices = np.exp(np.cumsum(np.log(np.maximum(lev_m, 1e-300))))
    monthly    = pd.date_range(sd, dates[-1], freq="MS")
    entries    = np.minimum(np.searchsorted(dates[first_idx:], monthly), len(lev_prices) - 1)
    total_units = np.sum(1000.0 / lev_prices[entries])
    return total_units * lev_prices[-1], len(monthly) * 1_000.0
 
 
def build_yearly_table(plot_dates, best_factors, best_returns, raw_returns, dates, daily_decay, factors):
    seen_years = {}
    for j, sd in enumerate(plot_dates):
        if sd.year not in seen_years:
            seen_years[sd.year] = j
    rows = []
    for j in [seen_years[y] for y in sorted(seen_years)]:
        sd, opt_f, ann_r = plot_dates[j], best_factors[j], best_returns[j]
        final_val, total_inv = compute_dca(sd, opt_f, raw_returns, dates, daily_decay, factors)
        rows.append([str(sd.year), f"×{opt_f:.2f}", f"${total_inv:>12,.0f}", f"${final_val:>12,.0f}", f"{ann_r:.1f}%"])
    return rows
 
 
def plot_table(rows, title):
    cols = ["Start Year", "Opt. Leverage", "Total Invested", "Final Value", "Avg Yearly Return"]
    fig, ax = plt.subplots(figsize=(10, max(3, len(rows) * 0.32 + 0.8)))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="right")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.auto_set_column_width(col=list(range(len(cols))))
    for (row, _), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f2f2f2")
    fig.suptitle(title, fontsize=10, y=0.98)
    fig.tight_layout()
 
 
def plot_dual_axis(plot_dates, best_factors, best_returns, borrow_rate, mgmt_fee, end_label):
    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax1.set_xlabel("Start Date")
    ax1.set_ylabel("Optimal Leverage Factor", color="tab:blue")
    ax1.plot(plot_dates, best_factors, color="tab:blue", linewidth=1.5)
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.set_ylabel("Annualized Return at Optimal Leverage (%)", color="tab:orange")
    ax2.plot(plot_dates, best_returns, color="tab:orange", linewidth=1.5)
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    plt.title(f"Optimal leverage & annualized return by start date\n"
              f"(borrow {borrow_rate}%/yr + mgmt {mgmt_fee}%/yr, end: {end_label})")
    fig.tight_layout()
 
 
if __name__ == "__main__":
    data, opens = load_ndx(os.path.join(os.path.dirname(__file__), "history", "^NDX.csv"))
    print(f"Loaded {len(data)} rows — {data['date'][0]} → {data['date'][-1]}")
    closes, dates = data["ndx"], pd.DatetimeIndex(data["date"])
    raw_returns   = compute_raw_returns(closes, opens)
    borrow_rate, mgmt_fee = 2.0, 0.9
    factors      = np.arange(1.0, 7.01, 0.05)
    daily_decay  = (1.0 - (mgmt_fee + borrow_rate * (factors - 1)) / 100.0) ** (1.0 / 252)
    best_factors, best_returns, plot_dates = sweep_optimal_leverage(
        raw_returns, dates, factors, daily_decay
    )
    end_label = dates[-1].strftime("%Y-%m-%d")
    rows = build_yearly_table(plot_dates, best_factors, best_returns, raw_returns, dates, daily_decay, factors)
    plot_table(rows, f"$1 000/month DCA — borrow {borrow_rate}%/yr + mgmt {mgmt_fee}%/yr — end {end_label}")
    plot_dual_axis(plot_dates, best_factors, best_returns, borrow_rate, mgmt_fee, end_label)
    plt.show()