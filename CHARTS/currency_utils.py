"""
Tiện ích chuẩn hóa hiển thị đơn vị tiền tệ ($ cho USD, đ / VNĐ cho Việt Nam Đồng)
và tự động chọn thang đo (Triệu / Nghìn / đơn vị gốc) để biểu đồ không bị tròn về 0 khi đổi sang USD.
"""


def get_currency_info(df):
    """Trả về (symbol, label, is_usd) từ metadata của DataFrame."""
    curr = ''
    if df is not None and hasattr(df, 'attrs'):
        curr = str(df.attrs.get('display_currency') or df.attrs.get('source_currency') or 'VNĐ')
    is_usd = 'USD' in curr.upper() or '$' in curr
    if is_usd:
        return '$', 'USD ($)', True
    return 'đ', 'VNĐ', False


def fmt_money_full(val, is_usd):
    """Định dạng số tiền đầy đủ kèm ký hiệu $ hoặc VNĐ."""
    if is_usd:
        if abs(val) >= 1000:
            return f"${val:,.0f}"
        return f"${val:,.2f}"
    return f"{val:,.0f} VNĐ"


def fmt_money_short(val, is_usd):
    """Định dạng số tiền rút gọn cho KPI Card / Highlight."""
    if is_usd:
        if abs(val) >= 1e9:
            return f"${val / 1e9:,.2f}B"
        if abs(val) >= 1e6:
            return f"${val / 1e6:,.2f}M"
        if abs(val) >= 1e3:
            return f"${val / 1e3:,.1f}K"
        return f"${val:,.2f}"
    if abs(val) >= 1e9:
        return f"{val / 1e9:,.2f} Tỷ đ"
    if abs(val) >= 1e6:
        return f"{val / 1e6:,.1f} Tr đ"
    return f"{val:,.0f} đ"


def auto_scale_series(series, is_usd):
    """
    Tự động chọn hệ số chia (1e6, 1e3, hoặc 1) dựa trên giá trị lớn nhất của series
    để tránh các cột USD nhỏ bị chia cho 1e6 thành 0.0.
    Trả về: (scaled_series, unit_title, bar_suffix, tick_fmt_str)
    """
    max_v = float(series.max()) if series is not None and len(series) > 0 else 0.0
    if is_usd:
        if max_v >= 1e6:
            return series / 1e6, 'Triệu USD ($)', 'M $', '{:,.2f}'
        if max_v >= 1e4:
            return series / 1e3, 'Nghìn USD ($)', 'K $', '{:,.1f}'
        return series, 'USD ($)', '$', '{:,.1f}'
    else:
        if max_v >= 1e6:
            return series / 1e6, 'Triệu VNĐ', 'Tr', '{:,.1f}'
        return series, 'VNĐ', 'đ', '{:,.0f}'
