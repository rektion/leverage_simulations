import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt


def load_ndx(filepath):
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    data = np.zeros(len(df), dtype=[("date", "datetime64[ns]"), ("ndx", np.float64)])
    data["date"] = df["Date"].values
    data["ndx"] = df["Close"].values.astype(np.float64)
    opens = df["Open"].values.astype(np.float64)
    return data, opens


def compute_raw_returns(closes, opens):
    raw = np.empty(len(closes))
    raw[0] = (closes[0] - opens[0]) / opens[0]
    raw[1:] = closes[1:] / closes[:-1] - 1
    return raw


def sweep_optimal_leverage_dca(raw_returns, dates, factors, daily_decay):
    sample_dates = pd.date_range(dates[0], dates[-252], freq="QS")
    best_factors, best_returns, plot_dates = [], [], []
    n_total = len(sample_dates)
    dates_ns = dates.asi8  # int64 ns for fast searchsorted

    for i, sd in enumerate(sample_dates):
        first_idx = int(np.searchsorted(dates_ns, sd.value))
        if first_idx >= len(raw_returns) - 252:
            continue

        r = raw_returns[first_idx:]
        n_days = len(r)

        # shape: (n_factors, n_days)
        lev_daily = (
            np.maximum(1.0 + factors[:, np.newaxis] * r[np.newaxis, :], 0.0)
            * daily_decay[:, np.newaxis]
        )
        lev_prices = np.exp(
            np.cumsum(np.log(np.maximum(lev_daily, 1e-300)), axis=1)
        )
        # high-leverage paths can underflow exp() to 0; clamp to avoid 1000/0 overflow
        np.maximum(lev_prices, 1e-300, out=lev_prices)

        monthly_ns = pd.date_range(sd, dates[-1], freq="MS").asi8
        entries = np.minimum(
            np.searchsorted(dates_ns[first_idx:], monthly_ns), n_days - 1
        )

        total_invested = len(monthly_ns) * 1_000.0
        # shape: (n_factors,)
        total_units = np.sum(1_000.0 / lev_prices[:, entries], axis=1)
        final_values = total_units * lev_prices[:, -1]

        n_years = n_days / 252.0
        annualized = ((final_values / total_invested) ** (1.0 / n_years) - 1) * 100

        best_idx = int(np.argmax(annualized))
        best_factors.append(factors[best_idx])
        best_returns.append(annualized[best_idx])
        plot_dates.append(sd)

        print(f"\r{i + 1}/{n_total} ({(i + 1) / n_total * 100:.1f}%)", end="", flush=True)

    print()
    return best_factors, best_returns, plot_dates


def fmt_value(v):
    if v >= 1e9:
        return f"{v / 1e9:.3g}B"
    if v >= 1e6:
        return f"{v / 1e6:.3g}M"
    if v >= 1e3:
        return f"{v / 1e3:.3g}k"
    return f"{v:.3g}"


def compute_dca_series(sd, opt_factor, raw_returns, dates, daily_decay, factors):
    """Returns (nav, total_invested) for year 1, 2, 3, ... until data runs out."""
    first_idx = int(np.searchsorted(dates, sd))
    opt_decay = daily_decay[int(np.argmin(np.abs(factors - opt_factor)))]
    r_dca = raw_returns[first_idx:]
    lev_m = np.maximum(1.0 + opt_factor * r_dca, 0.0) * opt_decay
    lev_prices = np.exp(np.cumsum(np.log(np.maximum(lev_m, 1e-300))))
    np.maximum(lev_prices, 1e-300, out=lev_prices)

    all_monthly = pd.date_range(sd, dates[-1], freq="MS")
    all_entries = np.minimum(
        np.searchsorted(dates[first_idx:], all_monthly), len(lev_prices) - 1
    )

    results = []
    yr = 1
    while True:
        year_end = sd + pd.DateOffset(years=yr)
        is_partial = year_end > dates[-1]
        eval_end = dates[-1] if is_partial else year_end
        year_end_idx = min(
            int(np.searchsorted(dates[first_idx:], eval_end)),
            len(lev_prices) - 1,
        )
        mask = all_monthly < eval_end
        entries_yr = np.minimum(all_entries[mask], year_end_idx)
        total_invested = int(mask.sum()) * 1_000.0
        total_units = np.sum(1_000.0 / lev_prices[entries_yr])
        nav = total_units * lev_prices[year_end_idx]
        results.append((nav, total_invested))
        if is_partial:
            break
        yr += 1

    return results


def build_heatmap_table(plot_dates, best_factors, raw_returns, dates, daily_decay, factors):
    seen_years = {}
    for j, sd in enumerate(plot_dates):
        if sd.year not in seen_years:
            seen_years[sd.year] = j

    rows_data = []
    for y in sorted(seen_years):
        j = seen_years[y]
        sd, opt_f = plot_dates[j], best_factors[j]
        series = compute_dca_series(sd, opt_f, raw_returns, dates, daily_decay, factors)
        rows_data.append((y, opt_f, series))

    max_cols = max(len(r[2]) for r in rows_data)
    return rows_data, max_cols


def plot_heatmap_table(rows_data, max_cols, title):
    n_rows = len(rows_data)

    HDR_W = 1.5   # row-header width in column units
    HDR_H = 0.65  # column-header height in row units
    COL_IN = 0.82  # inches per column unit
    ROW_IN = 0.50  # inches per row unit
    FONT = 6.5
    HDR_COLOR = "#2c3e50"

    total_w = HDR_W + max_cols
    total_h = HDR_H + n_rows
    fig_w = total_w * COL_IN
    TITLE_IN = 0.55  # inches reserved for suptitle
    fig_h = total_h * ROW_IN + TITLE_IN

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    title_frac = TITLE_IN / fig_h
    ax.set_position([0.003, 0.003, 0.994, 1 - title_frac - 0.015])

    def rect(x, y, w, h, color):
        ax.add_patch(plt.Rectangle((x, y), w, h,
                                   facecolor=color, edgecolor="white", lw=0.4))

    # Column headers (top strip: y from n_rows to n_rows + HDR_H)
    for col_idx in range(max_cols):
        x0 = HDR_W + col_idx
        rect(x0, n_rows, 1.0, HDR_H, HDR_COLOR)
        ax.text(x0 + 0.5, n_rows + HDR_H / 2, str(col_idx + 1),
                ha="center", va="center", fontsize=FONT,
                fontweight="bold", color="white")

    for row_idx, (y_val, opt_f, series) in enumerate(rows_data):
        y0 = n_rows - row_idx - 1  # rows fill from top down
        display_len = len(series) if row_idx == 0 else len(series) - 1

        # Row header
        rect(0, y0, HDR_W, 1.0, HDR_COLOR)
        ax.text(HDR_W / 2, y0 + 0.5, f"{y_val}\n×{opt_f:.2f}",
                ha="center", va="center", fontsize=FONT,
                fontweight="bold", color="white", multialignment="center")

        for col_idx in range(max_cols):
            xc = HDR_W + col_idx
            if col_idx < display_len:
                nav, invested = series[col_idx]
                color = "#90ee90" if nav >= invested else "#ffb3b3"
                rect(xc, y0, 1.0, 1.0, color)
                ax.text(xc + 0.5, y0 + 0.67, fmt_value(nav),
                        ha="center", va="center", fontsize=FONT,
                        fontweight="bold")
                ax.text(xc + 0.5, y0 + 0.27, fmt_value(invested),
                        ha="center", va="center", fontsize=FONT - 1.0,
                        color="#444444")
            else:
                rect(xc, y0, 1.0, 1.0, "#f0f0f0")

    fig.suptitle(title, fontsize=9)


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
    plt.title(
        f"Optimal leverage & annualized return by start date\n"
        f"(borrow {borrow_rate}%/yr + mgmt {mgmt_fee}%/yr, end: {end_label})"
    )
    fig.tight_layout()


if __name__ == "__main__":
    data, opens = load_ndx(os.path.join(os.path.dirname(__file__), "history", "^NDX.csv"))
    print(f"Loaded {len(data)} rows — {data['date'][0]} → {data['date'][-1]}")
    closes, dates = data["ndx"], pd.DatetimeIndex(data["date"])
    raw_returns = compute_raw_returns(closes, opens)
    borrow_rate, mgmt_fee = 2.0, 0.9
    factors = np.arange(1.0, 7.01, 0.05)
    daily_decay = (1.0 - (mgmt_fee + borrow_rate * (factors - 1)) / 100.0) ** (1.0 / 252)
    best_factors, best_returns, plot_dates = sweep_optimal_leverage_dca(
        raw_returns, dates, factors, daily_decay
    )
    end_label = dates[-1].strftime("%Y-%m-%d")
    rows_data, max_cols = build_heatmap_table(
        plot_dates, best_factors, raw_returns, dates, daily_decay, factors
    )
    plot_heatmap_table(
        rows_data, max_cols,
        f"$1 000/month DCA — borrow {borrow_rate}%/yr + mgmt {mgmt_fee}%/yr — end {end_label}",
    )
    plot_dual_axis(plot_dates, best_factors, best_returns, borrow_rate, mgmt_fee, end_label)
    plt.show()
    print()