import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np
import logging
from CHARTS.hover_helper import attach_point_hover, attach_bar_hover
from CHARTS.currency_utils import get_currency_info, fmt_money_full, fmt_money_short, auto_scale_series

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# ============================================================
#  Cấu hình chung
# ============================================================
plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 9.5,
    'axes.labelsize': 8,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'figure.titlesize': 11,
})
COLORS = {
    'primary': '#2196F3',
    'success': '#4CAF50',
    'warning': '#FF9800',
    'danger': '#F44336',
    'info': '#00BCD4',
    'purple': '#9C27B0',
    'teal': '#009688',
    'navy': '#1A237E',
}
PALETTE = ['#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0',
           '#00BCD4', '#795548', '#607D8B', '#E91E63', '#3F51B5']


def _fmt_vnd(x, _=None):
    """Định dạng số tiền VNĐ."""
    return f'{x:,.0f}'


# ============================================================
#  1. BIỂU ĐỒ CHẤT LƯỢNG DỮ LIỆU
# ============================================================

def plot_data_quality_report(df):
    """Biểu đồ tổng quan chất lượng dữ liệu (đã tinh chỉnh chống đè chữ và bỏ thông tin trùng lặp)."""
    if df.empty:
        return None

    from FUNCTION.data_cleaning import data_quality_report
    report = data_quality_report(df)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.2, 10.5))
    fig.suptitle('Báo Cáo Chất Lượng Dữ Liệu', fontsize=11, fontweight='bold')

    # 1. Số giá trị duy nhất theo từng cột (Unique values)
    if report.get('unique_values'):
        uv_series = pd.Series(report['unique_values']).sort_values(ascending=True)
        # Giới hạn tối đa 15 cột để chữ không bao giờ bị đè lên nhau
        if len(uv_series) > 15:
            uv_series = uv_series.tail(15)
        colors_uv = [COLORS['primary'] if v > 10 else COLORS['teal'] for v in uv_series.values]
        bars1 = ax1.barh(uv_series.index, uv_series.values, color=colors_uv, alpha=0.85, height=0.55)
        ax1.set_title('Số giá trị duy nhất theo cột (Unique Values)', fontsize=11, fontweight='bold')
        ax1.set_xlabel('Số lượng giá trị duy nhất', fontsize=9)
        max_uv = uv_series.max() if not uv_series.empty else 1
        for bar, val in zip(bars1, uv_series.values):
            ax1.text(bar.get_width() + (max_uv * 0.02),
                     bar.get_y() + bar.get_height() / 2,
                     f'{val:,}',
                     va='center', fontsize=8.5, fontweight='bold', color='#2c3e50')
        ax1.set_xlim(0, max_uv * 1.25)
    else:
        ax1.text(0.5, 0.5, 'Không có dữ liệu unique values', ha='center', va='center')
        ax1.axis('off')

    # 2. Giá trị thiếu theo từng cột (Missing values)
    missing_dict = report.get('missing_values', {})
    if missing_dict:
        mv_series = pd.Series(missing_dict).sort_values(ascending=True)
        has_missing = any(v > 0 for v in mv_series.values)
        if not has_missing:
            ax2.barh(['Tất cả các cột'], [100], color=COLORS['success'], alpha=0.85, height=0.45)
            ax2.text(50, 0, '100% Đầy đủ (Không có giá trị thiếu)', ha='center', va='center',
                     fontsize=10, fontweight='bold', color='white')
            ax2.set_xlim(0, 105)
            ax2.set_xlabel('Tỷ lệ hoàn chỉnh (%)', fontsize=9)
            ax2.set_title('Tình trạng giá trị khuyết thiếu (Missing Values)', fontsize=11, fontweight='bold')
        else:
            # Lọc các cột có giá trị thiếu trước, nếu ít hơn 15 thì hiển thị tối đa 15
            missing_only = mv_series[mv_series > 0]
            if len(missing_only) > 0 and len(missing_only) <= 15:
                mv_series = missing_only
            elif len(mv_series) > 15:
                mv_series = mv_series.tail(15)
            colors_mv = [COLORS['danger'] if v > 0 else COLORS['success'] for v in mv_series.values]
            bars2 = ax2.barh(mv_series.index, mv_series.values, color=colors_mv, alpha=0.85, height=0.55)
            ax2.set_title('Số lượng giá trị thiếu theo cột', fontsize=11, fontweight='bold')
            ax2.set_xlabel('Số lượng dòng thiếu', fontsize=9)
            max_mv = max(mv_series.max(), 1)
            for bar, val in zip(bars2, mv_series.values):
                ax2.text(bar.get_width() + (max_mv * 0.02),
                         bar.get_y() + bar.get_height() / 2,
                         f'{val:,}',
                         va='center', fontsize=8, color='#c0392b' if val > 0 else '#27ae60')
            ax2.set_xlim(0, max_mv * 1.25)
    else:
        ax2.axis('off')

    # 3. Phân bổ kiểu dữ liệu (Data types)
    if report.get('data_types'):
        dtype_counts = {}
        for dt in report['data_types'].values():
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
        colors_dt = PALETTE[:len(dtype_counts)]
        wedges, texts, autotexts = ax3.pie(
            dtype_counts.values(),
            labels=dtype_counts.keys(),
            autopct='%1.0f%%',
            colors=colors_dt,
            startangle=90,
            pctdistance=0.7,
            wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2)
        )
        for at in autotexts:
            at.set_fontsize(8.5)
            at.set_fontweight('bold')
        ax3.set_title('Phân bổ kiểu dữ liệu (Data Types)', fontsize=11, fontweight='bold')
    else:
        ax3.axis('off')

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_outliers(df):
    """Biểu đồ phát hiện outliers bằng IQR."""
    if df.empty or 'Thành tiền' not in df.columns:
        return None

    from FUNCTION.data_cleaning import detect_outliers_iqr
    outliers, lower, upper = detect_outliers_iqr(df, 'Thành tiền')
    curr_sym, curr_label, is_usd = get_currency_info(df)

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.0))
    fig.suptitle('Phát hiện Giá trị Ngoại lệ (Outliers)', fontsize=11, fontweight='bold')

    # Box plot
    ax = axes[0]
    ax.boxplot(df['Thành tiền'].dropna(), vert=True, patch_artist=True,
               boxprops=dict(facecolor=COLORS['info'], alpha=0.7))
    ax.set_title('Box Plot - Thành tiền')
    ax.set_ylabel(curr_label)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}' if not is_usd or abs(x) >= 100 else f'{x:,.1f}'))

    # Scatter plot
    ax = axes[1]
    normal = df[~df.index.isin(outliers.index)]
    ax.scatter(range(len(normal)), normal['Thành tiền'], alpha=0.3,
               color=COLORS['primary'], label='Bình thường', s=10)
    if not outliers.empty:
        ax.scatter(outliers.index, outliers['Thành tiền'], alpha=0.7,
                   color=COLORS['danger'], label=f'Outlier ({len(outliers)})', s=20)
    ax.axhline(upper, color=COLORS['warning'], linestyle='--', label=f'Ngưỡng trên: {fmt_money_full(upper, is_usd)}')
    ax.axhline(lower, color=COLORS['warning'], linestyle='--', label=f'Ngưỡng dưới: {fmt_money_full(lower, is_usd)}')
    ax.set_title('Phân bố Thành tiền')
    ax.set_ylabel(curr_label)
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}' if not is_usd or abs(x) >= 100 else f'{x:,.1f}'))

    # Tooltip khi đưa chuột vào điểm tròn (hiển thị Thành tiền + Ngày bán)
    date_map = None
    if 'Ngày bán' in df.columns:
        dt_s = pd.to_datetime(df['Ngày bán'], errors='coerce').dt.strftime('%d/%m/%Y')
        date_map = dt_s.to_dict()
    attach_point_hover(fig, ax, x_labels=date_map, y_prefix="Thành tiền",
                       x_prefix="Ngày bán", y_fmt=lambda v: fmt_money_full(v, is_usd))

    fig.tight_layout()
    return fig


# ============================================================
#  2. BIỂU ĐỒ LUẬT KẾT HỢP (ASSOCIATION RULES)
# ============================================================

def plot_association_rules(df):
    """Gộp 2 biểu đồ xếp dọc: Luật kết hợp (Apriori) và Top cặp sản phẩm hay mua cùng."""
    if df.empty:
        return None
    try:
        from FUNCTION.association_rules import generate_rules, get_top_product_pairs
        rules = generate_rules(df)
        pairs = get_top_product_pairs(df, top_n=10)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 8.6))
        fig.suptitle('Phân Tích Giỏ Hàng & Mua Kèm (Apriori)', fontsize=11.5, fontweight='bold')

        # 1. Biểu đồ trên: Top luật kết hợp theo độ tin cậy (Confidence %)
        if rules is not None and not rules.empty:
            top_r = rules.head(10).copy()
            r_labels = [f"{r['antecedents']} → {r['consequents']}" for _, r in top_r.iterrows()]
            r_conf = top_r['confidence'].values * 100
            bars1 = ax1.barh(range(len(r_labels)), r_conf, color=COLORS['primary'], alpha=0.85)
            ax1.set_yticks(range(len(r_labels)))
            ax1.set_yticklabels(r_labels, fontsize=8)
            ax1.set_xlabel('Độ tin cậy - Confidence (%)')
            sup_used = rules.attrs.get('used_support', 0.01)
            conf_used = rules.attrs.get('used_confidence', 0.3)
            ax1.set_title(f'Top Luật Kết Hợp (min_support={sup_used}, min_conf={conf_used})', fontsize=10, fontweight='bold')
            ax1.invert_yaxis()
            max_c = float(r_conf.max()) if len(r_conf) > 0 else 100.0
            for bar, (_, r) in zip(bars1, top_r.iterrows()):
                ax1.text(bar.get_width() + max_c * 0.02, bar.get_y() + bar.get_height() / 2,
                         f"{r['confidence']*100:.1f}% (Lift {r['lift']:.2f})",
                         va='center', fontsize=8, fontweight='bold', color='#1e3a8a')
            ax1.set_xlim(0, max_c * 1.28)
        else:
            ax1.text(0.5, 0.5, 'Chưa đủ giỏ hàng lặp lại để sinh luật Apriori.\nXem bảng cặp sản phẩm hay mua cùng ở bên dưới.',
                     ha='center', va='center', fontsize=10, color='#475569')
            ax1.set_title('Luật Kết Hợp (Apriori)', fontsize=10, fontweight='bold')
            ax1.axis('off')

        # 2. Biểu đồ dưới: Top 10 cặp sản phẩm hay mua cùng
        if pairs is not None and not pairs.empty:
            p_labels = [f"{r.iloc[0]} + {r.iloc[1]}" for _, r in pairs.iterrows()]
            p_vals = pairs.iloc[:, 2].values
            bars2 = ax2.barh(range(len(p_labels)), p_vals, color=COLORS['teal'], alpha=0.85)
            ax2.set_yticks(range(len(p_labels)))
            ax2.set_yticklabels(p_labels, fontsize=8)
            ax2.set_xlabel('Số lần mua cùng trong giỏ')
            ax2.set_title('Top 10 Cặp Sản Phẩm Hay Mua Cùng Nhau', fontsize=10, fontweight='bold')
            ax2.invert_yaxis()
            max_p = float(p_vals.max()) if len(p_vals) > 0 else 1.0
            for bar, val in zip(bars2, p_vals):
                ax2.text(bar.get_width() + max_p * 0.02, bar.get_y() + bar.get_height() / 2,
                         f'{int(val):,} lần', va='center', fontsize=8, fontweight='bold', color='#0f766e')
            ax2.set_xlim(0, max_p * 1.18)
        else:
            ax2.text(0.5, 0.5, 'Không có dữ liệu cặp sản phẩm mua cùng.', ha='center', va='center')
            ax2.axis('off')

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ association rules: {e}")
        return None


def plot_frequent_itemsets(df):
    """Biểu đồ top sản phẩm hay mua cùng nhau."""
    if df.empty:
        return None
    try:
        from FUNCTION.association_rules import get_top_product_pairs
        pairs = get_top_product_pairs(df, top_n=10)
        if pairs is None or pairs.empty:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'Không tìm thấy cặp sản phẩm nào được mua cùng nhau.',
                    ha='center', va='center', fontsize=12)
            ax.set_title('Sản phẩm hay mua cùng')
            ax.axis('off')
            return fig

        fig, ax = plt.subplots(figsize=(10, 7))
        pair_labels = [f"{row.iloc[0]}\n+ {row.iloc[1]}" for _, row in pairs.iterrows()]
        counts = pairs.iloc[:, 2]
        bars = ax.barh(range(len(pair_labels)), counts, color=PALETTE[:len(pair_labels)])
        ax.set_yticks(range(len(pair_labels)))
        ax.set_yticklabels(pair_labels, fontsize=8)
        ax.set_xlabel('Số lần mua cùng')
        ax.set_title('Top 10 Cặp sản phẩm hay mua cùng nhau')
        ax.invert_yaxis()

        for bar, val in zip(bars, counts):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                    str(int(val)), va='center', fontsize=9)
        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ frequent itemsets: {e}")
        return None


def plot_product_recommendations(df):
    """Biểu đồ gợi ý sản phẩm dựa trên luật kết hợp."""
    if df.empty:
        return None
    try:
        from FUNCTION.association_rules import generate_rules
        rules = generate_rules(df)
        if rules is None or rules.empty:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'Không có dữ liệu gợi ý sản phẩm.',
                    ha='center', va='center', fontsize=12)
            ax.axis('off')
            return fig

        top = rules.nlargest(10, 'lift')
        fig, ax = plt.subplots(figsize=(10, 7))
        labels = [f"{row['antecedents']} → {row['consequents']}" for _, row in top.iterrows()]
        lifts = top['lift'].values
        confs = top['confidence'].values

        y_pos = range(len(labels))
        bars = ax.barh(y_pos, lifts, color=COLORS['purple'], alpha=0.7, label='Lift')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('Lift')
        ax.set_title('Top 10 Gợi ý Sản phẩm (theo Lift)')
        ax.invert_yaxis()

        # Thêm confidence label
        for i, (bar, conf) in enumerate(zip(bars, confs)):
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                    f'Conf: {conf:.0%}', va='center', fontsize=8, color=COLORS['info'])
        ax.legend()
        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ recommendations: {e}")
        return None


def plot_payment_methods(df):
    """Biểu đồ phân tích phương thức thanh toán: số lượng giao dịch và doanh thu."""
    if df.empty or 'Phương thức thanh toán' not in df.columns:
        return None

    df_copy = df.dropna(subset=['Phương thức thanh toán']).copy()
    if df_copy.empty:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.0))
    fig.suptitle('Phân Tích Phương Thức Thanh Toán', fontsize=11, fontweight='bold')

    # 1. Tỷ lệ số lượt giao dịch (Donut / Pie chart)
    ax1 = axes[0]
    counts = df_copy['Phương thức thanh toán'].value_counts()
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(counts))]
    wedges, texts, autotexts = ax1.pie(
        counts.values,
        labels=counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=140,
        pctdistance=0.75,
        wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2)
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_fontweight('bold')
    ax1.set_title('Tỷ lệ số lượt giao dịch (%)', fontsize=11, fontweight='bold')

    # 2. Doanh thu theo phương thức thanh toán
    ax2 = axes[1]
    _, _, is_usd = get_currency_info(df)
    rev = df_copy.groupby('Phương thức thanh toán')['Thành tiền'].sum().reindex(counts.index)
    rev_scaled, unit_title, suffix, fmt_s = auto_scale_series(rev, is_usd)
    bars = ax2.barh(rev.index, rev_scaled, color=colors, alpha=0.85, edgecolor='gray', height=0.55)
    ax2.set_xlabel(f'Doanh thu ({unit_title})', fontsize=9)
    ax2.set_title(f'Doanh thu theo phương thức thanh toán ({unit_title})', fontsize=11, fontweight='bold')
    ax2.invert_yaxis()

    max_val = rev_scaled.max() if not rev_scaled.empty else 1
    for bar, val in zip(bars, rev_scaled):
        ax2.text(bar.get_width() + (max_val * 0.02),
                 bar.get_y() + bar.get_height() / 2,
                 f'{fmt_s.format(val)} {suffix}',
                 va='center', fontsize=9, fontweight='bold', color='#2c3e50')

    ax2.set_xlim(0, max_val * 1.2)
    fig.tight_layout()
    return fig


# ============================================================
#  3. BIỂU ĐỒ PHÂN TÍCH KHÁCH HÀNG
# ============================================================

def plot_rfm_analysis(df):
    """Biểu đồ phân bổ RFM (đã chuyển Monetary sang Triệu VNĐ chống đè chữ)."""
    if df.empty:
        return None
    try:
        from FUNCTION.customer_analysis import calculate_rfm
        rfm = calculate_rfm(df)
        if rfm is None or rfm.empty:
            return None

        fig, axes = plt.subplots(3, 1, figsize=(9.2, 10.5))
        fig.suptitle('Phân tích RFM - Khách hàng', fontsize=11, fontweight='bold')

        # Recency (chỉ đặt nhãn trục Y đại diện ở biểu đồ đầu tiên)
        axes[0].hist(rfm['Recency'], bins=20, color=COLORS['primary'], alpha=0.75, edgecolor='white')
        axes[0].set_title('Recency (Ngày mua gần nhất)', fontsize=9.5, fontweight='bold')
        axes[0].set_xlabel('Số ngày', fontsize=8.5)
        axes[0].set_ylabel('Số khách hàng', fontsize=8.5)
        attach_bar_hover(fig, axes[0], val_prefix="Số khách hàng", label_prefix="Khoảng ngày", val_fmt=lambda v: f"{v:,.0f} KH")

        # Frequency
        axes[1].hist(rfm['Frequency'], bins=20, color=COLORS['success'], alpha=0.75, edgecolor='white')
        axes[1].set_title('Frequency (Tần suất mua hàng)', fontsize=9.5, fontweight='bold')
        axes[1].set_xlabel('Số đơn hàng', fontsize=8.5)
        attach_bar_hover(fig, axes[1], val_prefix="Số khách hàng", label_prefix="Khoảng số đơn", val_fmt=lambda v: f"{v:,.0f} KH")

        # Monetary (tự động chọn thang đo theo VNĐ / USD)
        _, _, is_usd = get_currency_info(df)
        monetary_scaled, unit_title, suffix_m, fmt_s = auto_scale_series(rfm['Monetary'], is_usd)
        axes[2].hist(monetary_scaled, bins=20, color=COLORS['warning'], alpha=0.75, edgecolor='white')
        axes[2].set_title(f'Monetary ({unit_title})', fontsize=9.5, fontweight='bold')
        axes[2].set_xlabel(f'Tổng chi tiêu ({unit_title})', fontsize=8.5)
        axes[2].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: fmt_s.format(x)))
        attach_bar_hover(fig, axes[2], val_prefix="Số khách hàng", label_prefix=f"Khoảng ({suffix_m})", val_fmt=lambda v: f"{v:,.0f} KH")

        fig.tight_layout(rect=[0, 0, 1, 0.97])
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ RFM: {e}")
        return None


def plot_customer_segments(df):
    """Biểu đồ phân khúc khách hàng (đã chuyển Monetary sang Triệu VNĐ)."""
    if df.empty:
        return None
    try:
        from FUNCTION.customer_analysis import segment_customers
        rfm_seg, summary = segment_customers(df)
        if rfm_seg is None or rfm_seg.empty:
            return None

        fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.0))
        fig.suptitle('Phân khúc Khách hàng (K-Means)', fontsize=11, fontweight='bold')

        # Pie chart phân bổ
        ax = axes[0]
        seg_counts = rfm_seg['Phân khúc'].value_counts()
        ax.pie(seg_counts.values, labels=seg_counts.index, autopct='%1.1f%%',
               colors=PALETTE[:len(seg_counts)], startangle=90)
        ax.set_title('Phân bổ khách hàng theo phân khúc', fontsize=11, fontweight='bold')

        # Bar chart so sánh monetary (Triệu VNĐ)
        ax = axes[1]
        if summary is not None and not summary.empty:
            seg_names = summary.iloc[:, 0]
            monetary_col = [c for c in summary.columns if 'Monetary' in c or 'monetary' in c.lower() or 'DT' in c]
            if monetary_col:
                _, _, is_usd = get_currency_info(df)
                vals = summary[monetary_col[0]]
                vals_scaled, unit_title, suffix, fmt_s = auto_scale_series(vals, is_usd)
                bars = ax.bar(seg_names, vals_scaled, color=PALETTE[:len(seg_names)], width=0.55)
                ax.set_title(f'Chi tiêu trung bình theo phân khúc ({unit_title})', fontsize=11, fontweight='bold')
                ax.set_ylabel(unit_title, fontsize=9)
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: fmt_s.format(x)))
                max_v = vals_scaled.max() if not vals_scaled.empty else 1
                for bar, val in zip(bars, vals_scaled):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + (max_v * 0.02),
                            f'{fmt_s.format(val)} {suffix}',
                            ha='center', va='bottom', fontsize=8.5, fontweight='bold')
                ax.set_ylim(0, max_v * 1.18)
                ax.tick_params(axis='x', rotation=15)
                attach_bar_hover(fig, ax, labels=list(seg_names), val_prefix="Chi tiêu TB",
                                 label_prefix="Phân khúc", val_fmt=lambda v: f"{fmt_s.format(v)} {suffix}")
            else:
                ax.text(0.5, 0.5, 'Không có dữ liệu monetary', ha='center', va='center')
                ax.axis('off')
        else:
            ax.text(0.5, 0.5, 'Không có dữ liệu tổng hợp', ha='center', va='center')
            ax.axis('off')

        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ customer segments: {e}")
        return None


def plot_customer_value(df):
    """Biểu đồ giá trị vòng đời khách hàng (đã chuyển đơn vị sang Triệu VNĐ chống đè chữ)."""
    if df.empty:
        return None
    try:
        from FUNCTION.customer_analysis import customer_lifetime_value
        clv = customer_lifetime_value(df)
        if clv is None or clv.empty:
            return None

        fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.0))
        fig.suptitle('Giá trị Vòng đời Khách hàng (CLV)', fontsize=11, fontweight='bold')

        # 1. Distribution
        ax = axes[0]
        _, _, is_usd = get_currency_info(df)
        monetary_col = clv.columns[1]  # Tổng DT
        dt_scaled, unit_title, suffix, fmt_s = auto_scale_series(clv[monetary_col], is_usd)
        ax.hist(dt_scaled, bins=25, color=COLORS['info'], alpha=0.75, edgecolor='white')
        ax.set_title(f'Phân bổ Tổng doanh thu KH ({unit_title})', fontsize=11, fontweight='bold')
        ax.set_xlabel(f'Doanh thu ({unit_title})', fontsize=9)
        ax.set_ylabel('Số khách hàng', fontsize=9)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: fmt_s.format(x)))
        attach_bar_hover(fig, ax, val_prefix="Số khách hàng", label_prefix=f"Khoảng DT ({suffix})", val_fmt=lambda v: f"{v:,.0f} KH")

        # 2. Top 10 customers
        ax = axes[1]
        top10 = clv.nlargest(10, monetary_col).copy()
        top10_s, unit_t10, suf_t10, fmt_t10 = auto_scale_series(top10[monetary_col], is_usd)
        bars = ax.barh(top10.iloc[:, 0].astype(str), top10_s,
                       color=COLORS['success'], alpha=0.85, edgecolor='gray', height=0.6)
        ax.set_title('Top 10 Khách hàng giá trị nhất', fontsize=11, fontweight='bold')
        ax.set_xlabel(f'Tổng doanh thu ({unit_t10})', fontsize=9)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: fmt_t10.format(x)))
        ax.invert_yaxis()

        max_val = top10_s.max() if not top10_s.empty else 1
        for bar, val in zip(bars, top10_s):
            ax.text(bar.get_width() + (max_val * 0.02),
                    bar.get_y() + bar.get_height() / 2,
                    f'{fmt_t10.format(val)} {suf_t10}',
                    va='center', fontsize=8.5, fontweight='bold', color='#1b5e20')
        ax.set_xlim(0, max_val * 1.18)
        attach_bar_hover(fig, ax, labels=top10.iloc[:, 0].astype(str).tolist(),
                         val_prefix="Tổng doanh thu", label_prefix="Mã khách hàng",
                         val_fmt=lambda v: f"{fmt_t10.format(v)} {suf_t10}", horizontal=True)

        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ CLV: {e}")
        return None


# ============================================================
#  4. BIỂU ĐỒ PHÂN TÍCH VỊ TRÍ
# ============================================================

def plot_revenue_by_region(df):
    """Biểu đồ doanh thu theo vùng miền."""
    if df.empty:
        return None
    try:
        from FUNCTION.location_analysis import revenue_by_region
        region_data = revenue_by_region(df)
        if region_data is None or region_data.empty:
            return None

        fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.0))
        fig.suptitle('Doanh thu theo Vùng miền', fontsize=11, fontweight='bold')

        # Bar chart
        ax = axes[0]
        _, curr_label, is_usd = get_currency_info(df)
        regions = region_data.iloc[:, 0]
        revenue = region_data['Doanh thu']
        reg_colors = [PALETTE[i % len(PALETTE)] for i in range(len(regions))]
        bars = ax.bar(regions, revenue, color=reg_colors)
        ax.set_title('Doanh thu')
        ax.set_ylabel(curr_label)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(_fmt_vnd))
        for bar, val in zip(bars, revenue):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    fmt_money_short(val, is_usd), ha='center', va='bottom', fontsize=8)

        # Pie chart tỷ lệ
        ax = axes[1]
        if 'Tỷ lệ (%)' in region_data.columns:
            ax.pie(region_data['Tỷ lệ (%)'], labels=regions, autopct='%1.1f%%',
                   colors=reg_colors, startangle=90)
        else:
            ax.pie(revenue, labels=regions, autopct='%1.1f%%',
                   colors=reg_colors, startangle=90)
        ax.set_title('Tỷ lệ doanh thu')

        fig.tight_layout(rect=[0, 0, 1, 0.97])
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ revenue by region: {e}")
        return None


def plot_products_by_region(df):
    """Biểu đồ sản phẩm phổ biến theo vùng miền."""
    if df.empty:
        return None
    try:
        from FUNCTION.location_analysis import popular_products_by_region
        prod_data = popular_products_by_region(df, top_n=5)
        if prod_data is None or prod_data.empty:
            return None

        regions = prod_data.iloc[:, 0].unique()
        n_regions = len(regions)
        fig, axes = plt.subplots(n_regions, 1, figsize=(9.2, max(4.2, 3.6 * n_regions)))
        if n_regions == 1:
            axes = [axes]
        fig.suptitle('Top 5 Sản phẩm phổ biến theo Vùng miền', fontsize=11, fontweight='bold')

        for idx, (ax, region) in enumerate(zip(axes, regions)):
            color = PALETTE[idx % len(PALETTE)]
            region_prods = prod_data[prod_data.iloc[:, 0] == region]
            names = region_prods.iloc[:, 1]
            qty = region_prods.iloc[:, 2]
            ax.barh(range(len(names)), qty, color=color, alpha=0.8)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=8)
            ax.set_title(region)
            ax.set_xlabel('Số lượng')
            ax.invert_yaxis()

        fig.tight_layout(rect=[0, 0, 1, 0.97])
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ products by region: {e}")
        return None


def plot_payment_by_region(df):
    """Biểu đồ phương thức thanh toán theo vùng miền."""
    if df.empty:
        return None
    try:
        from FUNCTION.location_analysis import payment_by_region
        pay_data = payment_by_region(df)
        if pay_data is None or pay_data.empty:
            return None

        fig, ax = plt.subplots(figsize=(10, 6))
        regions = pay_data.iloc[:, 0]
        payment_cols = pay_data.columns[1:]
        x = np.arange(len(regions))
        width = 0.8 / len(payment_cols)

        for i, col in enumerate(payment_cols):
            ax.bar(x + i * width, pay_data[col], width, label=col,
                   color=PALETTE[i % len(PALETTE)], alpha=0.8)

        ax.set_xticks(x + width * (len(payment_cols) - 1) / 2)
        ax.set_xticklabels(regions)
        ax.set_title('Phương thức Thanh toán theo Vùng miền', fontsize=14, fontweight='bold')
        ax.set_ylabel('Số giao dịch')
        ax.legend(title='PT Thanh toán', fontsize=8)
        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ payment by region: {e}")
        return None


# ============================================================
#  5. BIỂU ĐỒ DỰ ĐOÁN
# ============================================================

def plot_predict_ml(df):
    """Biểu đồ dự đoán doanh thu bằng ML."""
    if df.empty:
        return None
    try:
        from FUNCTION.prediction import predict_revenue_linear
        predictions, metrics = predict_revenue_linear(df, months_ahead=3)
        if predictions is None or predictions.empty:
            return None

        fig, ax = plt.subplots(figsize=(9.2, 5.2))

        months = predictions['Tháng'].astype(str)
        actual = predictions['Doanh thu thực tế']
        predicted = predictions['Doanh thu dự đoán']

        # Actual data
        mask_actual = actual.notna()
        ax.plot(months[mask_actual], actual[mask_actual], 'o-',
                color=COLORS['primary'], label='Thực tế', linewidth=2, markersize=6)

        # Predicted (all)
        ax.plot(months, predicted, 's--',
                color=COLORS['danger'], label='Dự đoán (Linear Regression)',
                linewidth=2, markersize=6, alpha=0.8)

        # Highlight future
        mask_future = actual.isna()
        if mask_future.any():
            ax.fill_between(months[mask_future], predicted[mask_future] * 0.9,
                            predicted[mask_future] * 1.1,
                            color=COLORS['danger'], alpha=0.1, label='Khoảng dự đoán (±10%)')

        _, curr_label, is_usd = get_currency_info(df)
        ax.set_title(f"Dự đoán Doanh thu (R² = {metrics.get('r2_score', 0):.3f})",
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Tháng')
        ax.set_ylabel(f'Doanh thu ({curr_label})')
        ax.legend()
        ax.tick_params(axis='x', rotation=45)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(_fmt_vnd))

        # Trend annotation
        trend = metrics.get('trend', '')
        ax.annotate(f"Xu hướng: {trend}", xy=(0.02, 0.95), xycoords='axes fraction',
                    fontsize=11, fontweight='bold',
                    color=COLORS['success'] if 'Tăng' in str(trend) else COLORS['danger'])

        attach_point_hover(fig, ax, x_labels=months.tolist(), y_prefix="Doanh thu",
                           x_prefix="Tháng/Năm", y_fmt=lambda v: fmt_money_full(v, is_usd))

        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ prediction: {e}")
        return None


def plot_product_trends(df):
    """Biểu đồ xu hướng sản phẩm."""
    if df.empty:
        return None
    try:
        from FUNCTION.prediction import product_trend_analysis
        trends = product_trend_analysis(df, top_n=10)
        if trends is None or trends.empty:
            return None

        fig, ax = plt.subplots(figsize=(9.2, 5.5))

        products = trends.iloc[:, 0]
        change_col = [c for c in trends.columns if 'thay đổi' in c.lower() or '%' in c]
        if change_col:
            changes = trends[change_col[0]]
        else:
            changes = trends.iloc[:, -1]

        colors = [COLORS['success'] if v >= 0 else COLORS['danger'] for v in changes]
        bars = ax.barh(range(len(products)), changes, color=colors, alpha=0.8)
        ax.set_yticks(range(len(products)))
        ax.set_yticklabels(products, fontsize=9)
        ax.set_xlabel('Độ thay đổi (%)')
        ax.set_title('Xu hướng Sản phẩm (Top 10 thay đổi nhiều nhất)', fontsize=14, fontweight='bold')
        ax.axvline(0, color='gray', linewidth=0.8, linestyle='-')
        ax.invert_yaxis()

        max_abs = float(np.abs(changes).max()) if len(changes) > 0 else 10.0
        offset = max(max_abs * 0.02, 0.8)
        min_v = min(float(changes.min()), 0.0)
        max_v = max(float(changes.max()), 0.0)
        pad = max(max_abs * 0.18, 4.0)
        ax.set_xlim(min_v - pad, max_v + pad)

        for bar, val in zip(bars, changes):
            x_pos = bar.get_width() + (offset if val >= 0 else -offset)
            ha = 'left' if val >= 0 else 'right'
            ax.text(x_pos,
                    bar.get_y() + bar.get_height()/2,
                    f'{val:+.1f}%', va='center', ha=ha, fontsize=8.5, fontweight='bold',
                    color=COLORS['success'] if val >= 0 else COLORS['danger'])

        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ product trends: {e}")
        return None


def plot_seasonal_analysis(df):
    """Biểu đồ phân tích mùa vụ."""
    if df.empty:
        return None
    try:
        from FUNCTION.prediction import seasonal_analysis
        seasonal = seasonal_analysis(df)
        if seasonal is None or seasonal.empty:
            return None

        fig, ax = plt.subplots(figsize=(11, 6))

        months = seasonal.iloc[:, 0].astype(str)
        revenue = seasonal.iloc[:, 1]
        types = seasonal.iloc[:, 2] if len(seasonal.columns) > 2 else ['Bình thường'] * len(seasonal)

        color_map = {
            'Cao điểm': COLORS['success'],
            'Thấp điểm': COLORS['danger'],
            'Bình thường': COLORS['primary']
        }
        bar_colors = [color_map.get(str(t), COLORS['primary']) for t in types]

        bars = ax.bar(months, revenue, color=bar_colors, alpha=0.8, edgecolor='white')
        mean_val = revenue.mean()
        ax.axhline(mean_val, color='gray', linestyle='--', label=f'Trung bình: {mean_val:,.0f}')

        ax.set_title('Phân tích Mùa vụ - Doanh thu theo Tháng', fontsize=14, fontweight='bold')
        ax.set_xlabel('Tháng')
        _, curr_label, _ = get_currency_info(df)
        ax.set_ylabel(f'Doanh thu TB ({curr_label})')
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(_fmt_vnd))
        ax.legend()

        # Legend cho colors
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=COLORS['success'], label='Cao điểm'),
            Patch(facecolor=COLORS['primary'], label='Bình thường'),
            Patch(facecolor=COLORS['danger'], label='Thấp điểm'),
        ]
        ax.legend(handles=legend_elements, loc='upper right')

        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ seasonal: {e}")
        return None


def plot_anomaly_detection(df):
    """Biểu đồ phát hiện bất thường."""
    if df.empty:
        return None
    try:
        from FUNCTION.prediction import detect_anomalies
        anomalies = detect_anomalies(df)
        if anomalies is None or anomalies.empty:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'Không phát hiện bất thường nào trong dữ liệu.',
                    ha='center', va='center', fontsize=12)
            ax.set_title('Phát hiện Bất thường')
            ax.axis('off')
            return fig

        # Cần dữ liệu daily revenue đầy đủ để vẽ context
        df_copy = df.copy()
        df_copy['Ngày bán'] = pd.to_datetime(df_copy['Ngày bán'], errors='coerce')
        daily = df_copy.groupby(df_copy['Ngày bán'].dt.date)['Thành tiền'].sum().reset_index()
        daily.columns = ['Ngày', 'Doanh thu']

        fig, ax = plt.subplots(figsize=(9.2, 5.2))
        ax.plot(range(len(daily)), daily['Doanh thu'], '-', color=COLORS['primary'],
                alpha=0.5, linewidth=1, label='Doanh thu hàng ngày')

        # Mark anomalies
        anomaly_dates = set(anomalies.iloc[:, 0].astype(str).values)
        for i, row in daily.iterrows():
            if str(row['Ngày']) in anomaly_dates:
                ax.plot(i, row['Doanh thu'], 'o', color=COLORS['danger'],
                        markersize=8, zorder=5)

        _, curr_label, is_usd = get_currency_info(df)
        ax.set_title(f'Phát hiện Bất thường ({len(anomalies)} ngày)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Ngày')
        ax.set_ylabel(f'Doanh thu ({curr_label})')
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(_fmt_vnd))

        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color=COLORS['primary'], label='Bình thường'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['danger'],
                   markersize=8, label=f'Bất thường ({len(anomalies)})'),
        ]
        ax.legend(handles=legend_elements)
        attach_point_hover(fig, ax, x_labels=daily['Ngày'].astype(str).tolist(),
                           y_prefix="Doanh thu", x_prefix="Ngày/Tháng/Năm",
                           y_fmt=lambda v: fmt_money_full(v, is_usd))
        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ anomaly: {e}")
        return None


# ============================================================
#  6. BIỂU ĐỒ HỖ TRỢ QUYẾT ĐỊNH
# ============================================================

def plot_employee_performance(df):
    """Biểu đồ hiệu suất nhân viên."""
    if df.empty:
        return None
    try:
        from FUNCTION.decision_support import employee_performance
        perf = employee_performance(df)
        if perf is None or perf.empty:
            return None

        fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.0))
        fig.suptitle('Hiệu suất Nhân viên', fontsize=11, fontweight='bold')

        # Top 10 by revenue
        ax = axes[0]
        top10 = perf.nlargest(10, 'Doanh thu')
        eval_col = 'Đánh giá' if 'Đánh giá' in top10.columns else None
        color_map_emp = {'Xuất sắc': COLORS['success'], 'Tốt': COLORS['primary'],
                         'Trung bình': COLORS['warning'], 'Cần cải thiện': COLORS['danger']}
        if eval_col:
            bar_colors = [color_map_emp.get(str(e), COLORS['primary']) for e in top10[eval_col]]
        else:
            bar_colors = COLORS['primary']

        _, curr_label, is_usd = get_currency_info(df)
        ax.barh(top10['Mã nhân viên'].astype(str), top10['Doanh thu'],
                color=bar_colors, alpha=0.8)
        ax.set_title('Top 10 Nhân viên Doanh thu cao nhất')
        ax.set_xlabel(f'Doanh thu ({curr_label})')
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt_vnd))
        ax.invert_yaxis()

        # Distribution by tier
        ax = axes[1]
        if eval_col:
            tier_counts = perf[eval_col].value_counts()
            tier_colors = [color_map_emp.get(str(t), COLORS['primary']) for t in tier_counts.index]
            ax.pie(tier_counts.values, labels=tier_counts.index, autopct='%1.0f%%',
                   colors=tier_colors, startangle=90)
            ax.set_title('Phân bổ đánh giá nhân viên')
        else:
            ax.text(0.5, 0.5, 'Không có dữ liệu đánh giá', ha='center', va='center')
            ax.axis('off')

        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ employee performance: {e}")
        return None


def plot_inventory_alerts(df):
    """Biểu đồ cảnh báo tồn kho."""
    if df.empty:
        return None
    try:
        from FUNCTION.decision_support import inventory_alerts
        alerts = inventory_alerts(df)
        if alerts is None or alerts.empty:
            return None

        fig, ax = plt.subplots(figsize=(9.2, 5.5))

        alert_col = [c for c in alerts.columns if 'Cảnh báo' in c or 'cảnh báo' in c.lower()]
        alert_col = alert_col[0] if alert_col else alerts.columns[-1]

        color_map_inv = {
            'Bán chạy - Cần nhập thêm': COLORS['success'],
            'Bán chậm - Giảm nhập': COLORS['danger'],
            'Ổn định': COLORS['primary']
        }
        alert_counts = alerts[alert_col].value_counts()
        colors_inv = [color_map_inv.get(str(a), COLORS['info']) for a in alert_counts.index]
        ax.pie(alert_counts.values, labels=alert_counts.index, autopct='%1.0f%%',
               colors=colors_inv, startangle=90, textprops={'fontsize': 11})
        ax.set_title('Báo cáo tồn kho - Phân loại sản phẩm', fontsize=14, fontweight='bold')

        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ inventory alerts: {e}")
        return None


def plot_cross_sell(df):
    """Biểu đồ gợi ý Cross-sell."""
    if df.empty:
        return None
    try:
        from FUNCTION.decision_support import cross_sell_recommendations
        recs = cross_sell_recommendations(df, top_n=10)
        if recs is None or recs.empty:
            return None

        fig, ax = plt.subplots(figsize=(9.2, 5.5))

        labels = [f"{row.iloc[0]} → {row.iloc[1]}" for _, row in recs.iterrows()]
        # Hiển thị Tỷ lệ mua cùng (%) thay cho số khách hàng mua cùng
        values = recs.iloc[:, 3] if recs.shape[1] > 3 else recs.iloc[:, 2]

        bars = ax.barh(range(len(labels)), values, color=COLORS['teal'], alpha=0.85)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('Tỷ lệ mua cùng (%)')
        ax.set_title('Top 10 Gợi ý Bán kèm (Tỷ lệ mua cùng %)', fontsize=12, fontweight='bold')
        ax.invert_yaxis()

        max_v = float(values.max()) if not values.empty else 1.0
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + max_v * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:.1f}%', va='center', fontsize=8.5, fontweight='bold', color='#0f766e')
        ax.set_xlim(0, max_v * 1.18)

        fig.tight_layout()
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ cross-sell: {e}")
        return None


def plot_kpi_dashboard(df):
    """Dashboard Tổng hợp KPI 3 tầng trực quan: Thẻ KPI -> Biểu đồ toàn cảnh -> Highlight nhanh."""
    if df.empty:
        return None
    try:
        from matplotlib.patches import FancyBboxPatch
        from matplotlib.gridspec import GridSpec
        from FUNCTION.decision_support import kpi_summary
        kpi = kpi_summary(df)
        if kpi is None:
            return None

        fig = plt.figure(figsize=(9.2, 9.8))
        fig.patch.set_facecolor('#f8fafc')
        fig.suptitle('DASHBOARD TỔNG QUAN HOẠT ĐỘNG KINH DOANH (KPI)',
                     fontsize=12, fontweight='bold', color='#0f172a', y=0.98)

        # Lưới 3 tầng: Tầng 1 (Thẻ KPI), Tầng 2 (Area + Donut), Tầng 3 (3 Insight Highlight)
        gs = GridSpec(3, 12, figure=fig, height_ratios=[1.15, 2.35, 1.05], hspace=0.38, wspace=0.55)

        _, curr_label, is_usd = get_currency_info(df)
        tong_dt = kpi.get('tong_doanh_thu', 0)
        dt_main = fmt_money_short(tong_dt, is_usd)
        tang_truong = kpi.get('tang_truong_dt', 0)
        tt_badge = f"▲ {tang_truong:+.1f}%" if tang_truong >= 0 else f"▼ {tang_truong:+.1f}%"
        tt_color = '#16a34a' if tang_truong >= 0 else '#dc2626'

        # ========================================================
        # TẦNG 1: 4 THẺ KPI THU GỌN
        # ========================================================
        tier1_cards = [
            ('TỔNG DOANH THU', dt_main, tt_badge, '#1d4ed8', '#eff6ff', tt_color),
            ('SỐ GIAO DỊCH', f"{kpi.get('so_giao_dich', 0):,}", 'Tổng đơn hàng', '#059669', '#ecfdf5', '#047857'),
            ('TB / ĐƠN HÀNG', fmt_money_full(kpi.get('gia_tri_tb_gd', 0), is_usd), 'Giá trị trung bình', '#d97706', '#fffbeb', '#b45309'),
            ('KHÁCH & MẶT HÀNG', f"{kpi.get('so_khach_hang', 0):,} KH", f"{kpi.get('so_san_pham', 0):,} sản phẩm", '#7c3aed', '#f5f3ff', '#6d28d9'),
        ]
        for idx, (title, val, sub, accent, bg_c, sub_c) in enumerate(tier1_cards):
            ax = fig.add_subplot(gs[0, idx*3:(idx+1)*3])
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
            ax.add_patch(FancyBboxPatch((0.03, 0.06), 0.94, 0.88,
                                        boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=bg_c, edgecolor=accent, linewidth=1.4,
                                        transform=ax.transAxes))
            ax.add_patch(FancyBboxPatch((0.03, 0.84), 0.94, 0.10,
                                        boxstyle="round,pad=0.0,rounding_size=0.04",
                                        facecolor=accent, edgecolor='none', transform=ax.transAxes))
            ax.text(0.5, 0.67, title, ha='center', va='center', fontsize=7.5, fontweight='bold', color='#475569', transform=ax.transAxes)
            ax.text(0.5, 0.42, val, ha='center', va='center', fontsize=11.5, fontweight='bold', color=accent, transform=ax.transAxes)
            ax.text(0.5, 0.18, sub, ha='center', va='center', fontsize=7.5, fontweight='bold', color=sub_c, transform=ax.transAxes)

        # ========================================================
        # TẦNG 2: BIỂU ĐỒ XU HƯỚNG THÁNG (AREA) + TỶ TRỌNG THANH TOÁN (DONUT)
        # ========================================================
        ax_area = fig.add_subplot(gs[1, 0:7])
        if 'Ngày bán' in df.columns and 'Thành tiền' in df.columns:
            tmp = df[['Ngày bán', 'Thành tiền']].copy()
            tmp['Ngày bán'] = pd.to_datetime(tmp['Ngày bán'], format='mixed', errors='coerce')
            tmp = tmp.dropna(subset=['Ngày bán'])
            if not tmp.empty:
                tmp['Tháng'] = tmp['Ngày bán'].dt.to_period('M')
                m_rev = tmp.groupby('Tháng')['Thành tiền'].sum().sort_index()
                x_labels = [p.strftime('%m-%Y') for p in m_rev.index]
                x_idx = np.arange(len(x_labels))
                y_vals = m_rev.values.astype(float)
                ax_area.plot(x_idx, y_vals, marker='o', color='#1d4ed8', linewidth=2, markersize=5)
                ax_area.fill_between(x_idx, y_vals, color='#3b82f6', alpha=0.16)
                ax_area.set_xticks(x_idx)
                ax_area.set_xticklabels(x_labels, rotation=25, fontsize=7.5)
                ax_area.yaxis.set_major_formatter(ticker.FuncFormatter(
                    lambda x, _: (f'${x/1e6:,.2f}M' if is_usd and x >= 1e6 else (f'${x/1e3:,.0f}K' if is_usd and x >= 1e3 else (f'${x:,.0f}' if is_usd else (f'{x/1e6:,.1f}Tr' if x >= 1e6 else f'{x:,.0f}'))))
                ))
                ax_area.set_title('Xu Hướng Doanh Thu Theo Tháng', fontsize=9.5, fontweight='bold', color='#1e293b')
                ax_area.grid(True, linestyle='--', alpha=0.4)
                attach_point_hover(fig, ax_area, x_labels=x_labels, y_prefix="Doanh thu",
                                   x_prefix="Tháng", y_fmt=lambda v: fmt_money_full(v, is_usd))
            else:
                ax_area.text(0.5, 0.5, 'Chưa có dữ liệu thời gian', ha='center', va='center')
                ax_area.axis('off')
        else:
            ax_area.text(0.5, 0.5, 'Chưa có dữ liệu thời gian', ha='center', va='center')
            ax_area.axis('off')

        ax_donut = fig.add_subplot(gs[1, 7:12])
        if 'Phương thức thanh toán' in df.columns and not df['Phương thức thanh toán'].dropna().empty:
            pm_counts = df['Phương thức thanh toán'].dropna().value_counts().head(6)
            colors_pm = [PALETTE[i % len(PALETTE)] for i in range(len(pm_counts))]
            wedges, texts, autotexts = ax_donut.pie(
                pm_counts.values, labels=pm_counts.index, autopct='%1.0f%%',
                colors=colors_pm, startangle=140, pctdistance=0.76,
                wedgeprops=dict(width=0.42, edgecolor='white', linewidth=1.8),
                textprops={'fontsize': 7.5}
            )
            for at in autotexts:
                at.set_fontweight('bold')
                at.set_fontsize(7.5)
            ax_donut.set_title('Tỷ Trọng Thanh Toán', fontsize=9.5, fontweight='bold', color='#1e293b')
        else:
            ax_donut.text(0.5, 0.5, 'Chưa có dữ liệu thanh toán', ha='center', va='center')
            ax_donut.axis('off')

        # ========================================================
        # TẦNG 3: 3 KHUNG HIGHLIGHT / INSIGHT NHANH
        # ========================================================
        top_sp_name, top_sp_val = "Chưa có dữ liệu", ""
        if 'Tên mặt hàng' in df.columns and 'Số lượng' in df.columns:
            sp_s = df.groupby('Tên mặt hàng')['Số lượng'].sum()
            if not sp_s.empty:
                top_sp_name = str(sp_s.idxmax())[:26]
                top_sp_val = f"Bán ra: {sp_s.max():,.0f} sản phẩm"

        top_city_name, top_city_val = "Chưa có dữ liệu", ""
        if 'Thành phố' in df.columns and 'Thành tiền' in df.columns:
            ct_s = df.groupby('Thành phố')['Thành tiền'].sum()
            if not ct_s.empty:
                top_city_name = str(ct_s.idxmax())[:24]
                top_city_val = f"DT: {fmt_money_short(ct_s.max(), is_usd)}"

        peak_hour_name, peak_hour_val = "Chưa có dữ liệu", ""
        if 'Ngày bán' in df.columns and 'Thành tiền' in df.columns:
            dt_col = pd.to_datetime(df['Ngày bán'], format='mixed', errors='coerce')
            hr_df = df.assign(_hr=dt_col.dt.hour).dropna(subset=['_hr'])
            if not hr_df.empty:
                hr_s = hr_df.groupby('_hr')['Thành tiền'].sum()
                best_h = int(hr_s.idxmax())
                peak_hour_name = f"{best_h:02d}:00 – {best_h:02d}:59"
                peak_hour_val = f"DT: {fmt_money_short(hr_s.max(), is_usd)}"

        insights = [
            ('SẢN PHẨM BÁN CHẠY NHẤT', top_sp_name, top_sp_val, '#0f766e', '#f0fdfa'),
            ('THÀNH PHỐ DẪN ĐẦU', top_city_name, top_city_val, '#be185d', '#fdf2f8'),
            ('KHUNG GIỜ VÀNG MUA SẮM', peak_hour_name, peak_hour_val, '#b45309', '#fffbeb'),
        ]
        for idx, (title, main_t, sub_t, accent, bg_c) in enumerate(insights):
            ax = fig.add_subplot(gs[2, idx*4:(idx+1)*4])
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
            ax.add_patch(FancyBboxPatch((0.03, 0.06), 0.94, 0.88,
                                        boxstyle="round,pad=0.02,rounding_size=0.07",
                                        facecolor=bg_c, edgecolor=accent, linewidth=1.3,
                                        transform=ax.transAxes))
            ax.text(0.5, 0.74, title, ha='center', va='center', fontsize=7.5, fontweight='bold', color='#475569', transform=ax.transAxes)
            ax.text(0.5, 0.46, main_t, ha='center', va='center', fontsize=10, fontweight='bold', color=accent, transform=ax.transAxes)
            ax.text(0.5, 0.20, sub_t, ha='center', va='center', fontsize=8, color='#334155', transform=ax.transAxes)

        fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.03)
        return fig
    except Exception as e:
        logging.error(f"Lỗi tạo biểu đồ KPI dashboard: {e}")
        return None
