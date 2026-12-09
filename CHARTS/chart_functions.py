import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.ticker as ticker
from CHARTS.hover_helper import attach_point_hover
from CHARTS.currency_utils import get_currency_info, fmt_money_full

plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 9.5,
    'axes.labelsize': 8,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
})

def _ensure_datetime(df, col='Ngày bán'):
    """Đảm bảo cột ngày tháng ở dạng datetime linh hoạt (hỗ trợ cả chuẩn VN và quốc tế)."""
    if col not in df.columns:
        return df
    if not pd.api.types.is_datetime64_any_dtype(df[col]):
        df[col] = pd.to_datetime(df[col], format='mixed', errors='coerce')
    return df

def plot_total_revenue_bar(df):
    if df.empty or 'Thành tiền' not in df.columns:
        return None
    _, curr_label, is_usd = get_currency_info(df)
    total = df['Thành tiền'].sum()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, f"Tổng doanh thu: {fmt_money_full(total, is_usd)}", 
            ha='center', va='center', fontsize=12)
    ax.set_title("Tổng doanh thu")
    ax.axis('off')
    return fig

def plot_monthly_revenue(df):
    if df.empty or 'Ngày bán' not in df.columns or 'Thành tiền' not in df.columns:
        return None
    _, curr_label, is_usd = get_currency_info(df)
    _ensure_datetime(df, 'Ngày bán')
    valid = df.dropna(subset=['Ngày bán']).copy()
    if valid.empty:
        return None
    valid['Tháng'] = valid['Ngày bán'].dt.to_period('M')
    monthly = valid.groupby('Tháng')['Thành tiền'].sum().reset_index()
    if monthly.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.plot(monthly['Tháng'].astype(str), monthly['Thành tiền'], marker='o', color='#1976D2', linewidth=2)
    ax.set_ylabel(f"Doanh thu ({curr_label})")
    ax.set_title("Doanh thu theo tháng", fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', labelrotation=0)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    ax.grid(True, linestyle='--', alpha=0.5)
    attach_point_hover(fig, ax, x_labels=monthly['Tháng'].astype(str).tolist(),
                       y_prefix="Doanh thu", x_prefix="Tháng",
                       y_fmt=lambda v: fmt_money_full(v, is_usd))
    return fig

def plot_predicted_revenue(df):
    if df.empty or 'Ngày bán' not in df.columns or 'Thành tiền' not in df.columns:
        return None
    _, curr_label, is_usd = get_currency_info(df)
    _ensure_datetime(df, 'Ngày bán')
    valid = df.dropna(subset=['Ngày bán']).copy()
    if valid.empty:
        return None
    valid['Tháng'] = valid['Ngày bán'].dt.to_period('M')
    monthly = valid.groupby('Tháng')['Thành tiền'].sum()
    if monthly.empty:
        return None
    predicted = monthly.mean()
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    monthly.plot(kind='bar', ax=ax, color='skyblue', label='Thực tế')
    ax.axhline(predicted, color='red', linestyle='--', label='Dự đoán tháng tiếp theo (trung bình)')
    ax.set_title("Dự đoán doanh thu", fontsize=12, fontweight='bold')
    ax.set_ylabel(f"Doanh thu ({curr_label})")
    ax.legend()
    ax.tick_params(axis='x', labelrotation=0)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    return fig

def plot_top_5_products(df):
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Số lượng' not in df.columns:
        return None
    top = df[['Tên mặt hàng', 'Số lượng']].groupby('Tên mặt hàng')['Số lượng'].sum().nlargest(5)
    if top.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    top.plot(kind='bar', ax=ax, color='green')
    ax.set_title("Top 5 sản phẩm bán chạy nhất", fontsize=12, fontweight='bold')
    ax.set_ylabel("Số lượng bán")
    ax.tick_params(axis='x', labelrotation=0)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    return fig

def plot_bottom_5_products(df):
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Số lượng' not in df.columns:
        return None
    bottom = df[['Tên mặt hàng', 'Số lượng']].groupby('Tên mặt hàng')['Số lượng'].sum().nsmallest(5)
    if bottom.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    bottom.plot(kind='bar', ax=ax, color='orange')
    ax.set_title("5 sản phẩm bán chậm nhất", fontsize=12, fontweight='bold')
    ax.set_ylabel("Số lượng bán")
    ax.tick_params(axis='x', labelrotation=0)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    return fig

def plot_revenue_by_city(df):
    if df.empty or 'Thành phố' not in df.columns or 'Thành tiền' not in df.columns:
        return None
    _, curr_label, _ = get_currency_info(df)
    revenue = df[['Thành phố', 'Thành tiền']].groupby('Thành phố')['Thành tiền'].sum().nlargest(5)
    if revenue.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    revenue.plot(kind='bar', ax=ax, color='purple')
    ax.set_title("Top 5 thành phố có doanh thu cao nhất", fontsize=12, fontweight='bold')
    ax.set_ylabel(f"Doanh thu ({curr_label})")
    ax.tick_params(axis='x', labelrotation=0)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    return fig

def plot_revenue_by_hour(df):
    if df.empty or 'Thành tiền' not in df.columns:
        return None
    _, curr_label, is_usd = get_currency_info(df)
    time_col = 'Thời gian' if 'Thời gian' in df.columns else 'Ngày bán'
    if time_col not in df.columns:
        return None
    _ensure_datetime(df, time_col)
    valid = df.dropna(subset=[time_col]).copy()
    if valid.empty:
        return None
    valid['Giờ'] = valid[time_col].dt.hour
    hourly = valid.groupby('Giờ')['Thành tiền'].sum()
    if hourly.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    hourly.plot(kind='line', marker='o', ax=ax, color='#E65100', linewidth=2)
    ax.set_title("Doanh thu theo giờ", fontsize=12, fontweight='bold')
    ax.set_xlabel("Giờ")
    ax.set_ylabel(f"Doanh thu ({curr_label})")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    ax.grid(True, linestyle='--', alpha=0.5)
    attach_point_hover(fig, ax, x_labels=[f"{int(h):02d}:00" for h in hourly.index],
                       y_prefix="Doanh thu", x_prefix="Khung giờ",
                       y_fmt=lambda v: fmt_money_full(v, is_usd))
    return fig

def plot_top_revenue_days(df):
    if df.empty or 'Ngày bán' not in df.columns or 'Thành tiền' not in df.columns:
        return None
    _, curr_label, _ = get_currency_info(df)
    _ensure_datetime(df, 'Ngày bán')
    valid = df.dropna(subset=['Ngày bán']).copy()
    if valid.empty:
        return None
    daily = valid.groupby(valid['Ngày bán'].dt.date)['Thành tiền'].sum().sort_values(ascending=False).head(5)
    if daily.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    daily.plot(kind='bar', ax=ax, color='teal')
    ax.set_title("Top 5 ngày doanh thu cao nhất", fontsize=12, fontweight='bold')
    ax.set_ylabel(f"Doanh thu ({curr_label})")
    ax.tick_params(axis='x', labelrotation=0)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    return fig

def plot_top_revenue_products(df):
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Thành tiền' not in df.columns:
        return None
    _, curr_label, _ = get_currency_info(df)
    revenue = df[['Tên mặt hàng', 'Thành tiền']].groupby('Tên mặt hàng')['Thành tiền'].sum().nlargest(5)
    if revenue.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    revenue.plot(kind='bar', ax=ax, color='navy')
    ax.set_title("Top 5 sản phẩm doanh thu cao nhất", fontsize=12, fontweight='bold')
    ax.set_ylabel(f"Doanh thu ({curr_label})")
    ax.tick_params(axis='x', labelrotation=0)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    return fig

def plot_bottom_revenue_products(df):
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Thành tiền' not in df.columns:
        return None
    _, curr_label, _ = get_currency_info(df)
    revenue = df[['Tên mặt hàng', 'Thành tiền']].groupby('Tên mặt hàng')['Thành tiền'].sum().nsmallest(5)
    if revenue.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    revenue.plot(kind='bar', ax=ax, color='red')
    ax.set_title("5 sản phẩm doanh thu thấp nhất", fontsize=12, fontweight='bold')
    ax.set_ylabel(f"Doanh thu ({curr_label})")
    ax.tick_params(axis='x', labelrotation=0)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    return fig


def plot_revenue_by_time(df):
    """Gộp 3 biểu đồ xếp dọc: Doanh thu theo tháng, theo giờ và Top 5 ngày doanh thu cao nhất."""
    if df.empty or 'Ngày bán' not in df.columns or 'Thành tiền' not in df.columns:
        return None
    _ensure_datetime(df, 'Ngày bán')
    valid = df.dropna(subset=['Ngày bán']).copy()
    if valid.empty:
        return None

    valid['Tháng'] = valid['Ngày bán'].dt.to_period('M')
    monthly = valid.groupby('Tháng')['Thành tiền'].sum().reset_index()

    time_col = 'Thời gian' if 'Thời gian' in valid.columns else 'Ngày bán'
    _ensure_datetime(valid, time_col)
    valid_h = valid.dropna(subset=[time_col])
    hourly = valid_h.groupby(valid_h[time_col].dt.hour)['Thành tiền'].sum()

    daily = valid.groupby(valid['Ngày bán'].dt.date)['Thành tiền'].sum().sort_values(ascending=False).head(5)

    _, curr_label, is_usd = get_currency_info(df)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.2, 11.2))
    fig.suptitle("Phân Tích Doanh Thu Theo Thời Gian", fontsize=11, fontweight='bold')

    # 1. Theo tháng
    if not monthly.empty:
        months_str = monthly['Tháng'].astype(str).tolist()
        ax1.plot(months_str, monthly['Thành tiền'], marker='o', color='#1976D2', linewidth=2)
        ax1.set_title("Doanh thu theo tháng", fontsize=10, fontweight='bold')
        ax1.set_ylabel(f"Doanh thu ({curr_label})")
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        ax1.grid(True, linestyle='--', alpha=0.5)
        attach_point_hover(fig, ax1, x_labels=months_str, y_prefix="Doanh thu",
                           x_prefix="Tháng", y_fmt=lambda v: fmt_money_full(v, is_usd))

    # 2. Theo giờ
    if not hourly.empty:
        hours_labels = [f"{int(h):02d}:00" for h in hourly.index]
        ax2.plot(hourly.index, hourly.values, marker='o', color='#E65100', linewidth=2)
        ax2.set_title("Doanh thu theo giờ trong ngày", fontsize=10, fontweight='bold')
        ax2.set_xlabel("Giờ")
        ax2.set_ylabel(f"Doanh thu ({curr_label})")
        ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        ax2.grid(True, linestyle='--', alpha=0.5)
        attach_point_hover(fig, ax2, x_labels=hours_labels, y_prefix="Doanh thu",
                           x_prefix="Khung giờ", y_fmt=lambda v: fmt_money_full(v, is_usd))

    # 3. Top 5 ngày cao nhất
    if not daily.empty:
        day_labels = [str(d) for d in daily.index]
        ax3.bar(day_labels, daily.values, color='#00897B', width=0.55)
        ax3.set_title("Top 5 ngày doanh thu cao nhất", fontsize=10, fontweight='bold')
        ax3.set_ylabel(f"Doanh thu ({curr_label})")
        ax3.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        ax3.tick_params(axis='x', labelrotation=0)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_products_by_qty(df):
    """Gộp 2 biểu đồ đối chiếu trên-dưới: Top 5 SP bán chạy và Top 5 SP kém bán (theo số lượng)."""
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Số lượng' not in df.columns:
        return None
    grouped = df.groupby('Tên mặt hàng')['Số lượng'].sum()
    if grouped.empty:
        return None
    top5 = grouped.nlargest(5)
    bottom5 = grouped.nsmallest(5)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 8.2))
    fig.suptitle("Đối Chiếu Sản Phẩm Theo Số Lượng Bán", fontsize=11, fontweight='bold')

    top5.plot(kind='bar', ax=ax1, color='#2E7D32')
    ax1.set_title("Top 5 sản phẩm bán chạy nhất", fontsize=10, fontweight='bold')
    ax1.set_ylabel("Số lượng bán")
    ax1.tick_params(axis='x', labelrotation=12)
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    bottom5.plot(kind='bar', ax=ax2, color='#EF6C00')
    ax2.set_title("Top 5 sản phẩm bán chậm nhất", fontsize=10, fontweight='bold')
    ax2.set_ylabel("Số lượng bán")
    ax2.tick_params(axis='x', labelrotation=12)
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_products_by_revenue(df):
    """Gộp 3 biểu đồ xếp dọc: Top 5 SP doanh thu cao, Top 5 SP doanh thu thấp và Doanh thu theo Thành phố."""
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Thành tiền' not in df.columns:
        return None
    grouped = df.groupby('Tên mặt hàng')['Thành tiền'].sum()
    if grouped.empty:
        return None
    top5 = grouped.nlargest(5)
    bottom5 = grouped.nsmallest(5)

    has_city = 'Thành phố' in df.columns and not df['Thành phố'].dropna().empty
    if has_city:
        city_rev = df.groupby('Thành phố')['Thành tiền'].sum().nlargest(5)
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.2, 11.2))
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 8.2))
        ax3 = None

    _, curr_label, is_usd = get_currency_info(df)
    fig.suptitle("Phân Tích Doanh Thu Sản Phẩm & Thành Phố", fontsize=11, fontweight='bold')

    top5.plot(kind='bar', ax=ax1, color='#1565C0')
    ax1.set_title("Top 5 sản phẩm doanh thu cao nhất", fontsize=10, fontweight='bold')
    ax1.set_ylabel(f"Doanh thu ({curr_label})")
    ax1.tick_params(axis='x', labelrotation=12)
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    bottom5.plot(kind='bar', ax=ax2, color='#C62828')
    ax2.set_title("Top 5 sản phẩm doanh thu thấp nhất", fontsize=10, fontweight='bold')
    ax2.set_ylabel(f"Doanh thu ({curr_label})")
    ax2.tick_params(axis='x', labelrotation=12)
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    if ax3 is not None and not city_rev.empty:
        city_rev.plot(kind='bar', ax=ax3, color='#6A1B9A')
        ax3.set_title("Top 5 thành phố có doanh thu cao nhất", fontsize=10, fontweight='bold')
        ax3.set_ylabel(f"Doanh thu ({curr_label})")
        ax3.tick_params(axis='x', labelrotation=0)
        ax3.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig
