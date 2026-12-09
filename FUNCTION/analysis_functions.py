import pandas as pd

def _ensure_datetime(df, col='Ngày bán'):
    """Đảm bảo cột ngày tháng ở dạng datetime linh hoạt (hỗ trợ cả chuẩn VN và quốc tế)."""
    if col not in df.columns:
        return df
    if not pd.api.types.is_datetime64_any_dtype(df[col]):
        df[col] = pd.to_datetime(df[col], format='mixed', errors='coerce')
    return df

def calculate_total_revenue(df):
    if df.empty:
        return 0
    return df['Thành tiền'].sum()

def revenue_by_month(df):
    if df.empty or 'Ngày bán' not in df.columns or 'Thành tiền' not in df.columns:
        return pd.DataFrame(columns=['Tháng', 'Doanh thu'])
    _ensure_datetime(df, 'Ngày bán')
    valid = df.dropna(subset=['Ngày bán'])
    if valid.empty:
        return pd.DataFrame(columns=['Tháng', 'Doanh thu'])
    df['Tháng'] = valid['Ngày bán'].dt.strftime('%m-%Y')
    result = df.groupby('Tháng')['Thành tiền'].sum().reset_index()
    result.columns = ['Tháng', 'Doanh thu']
    return result

def predict_revenue(df):
    if df.empty or 'Ngày bán' not in df.columns or 'Thành tiền' not in df.columns:
        return "Không có dữ liệu để dự đoán"
    _ensure_datetime(df, 'Ngày bán')
    valid = df.dropna(subset=['Ngày bán'])
    if valid.empty:
        return 0
    monthly_series = valid.groupby(valid['Ngày bán'].dt.to_period('M'))['Thành tiền'].sum()
    monthly_avg = monthly_series.mean() if not monthly_series.empty else 0
    return monthly_avg

def top_5_best_selling(df):
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Số lượng' not in df.columns:
        return pd.DataFrame(columns=['Product', 'Số lượng'])
    result = df.groupby('Tên mặt hàng')['Số lượng'].sum().nlargest(5).reset_index()
    result.columns = ['Product', 'Số lượng']
    return result

def bottom_5_worst_selling(df):
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Số lượng' not in df.columns:
        return pd.DataFrame(columns=['Product', 'Số lượng'])
    result = df.groupby('Tên mặt hàng')['Số lượng'].sum().nsmallest(5).reset_index()
    result.columns = ['Product', 'Số lượng']
    return result

def revenue_by_city(df):
    if df.empty or 'Thành phố' not in df.columns or 'Thành tiền' not in df.columns:
        return pd.DataFrame(columns=['Thành phố', 'Doanh thu'])
    result = df.groupby('Thành phố')['Thành tiền'].sum().sort_values(ascending=False).reset_index()
    result.columns = ['Thành phố', 'Doanh thu']
    return result

def revenue_by_hour(df):
    if df.empty or 'Thành tiền' not in df.columns:
        return pd.DataFrame(columns=['Giờ', 'Doanh thu'])
    time_col = 'Thời gian' if 'Thời gian' in df.columns else 'Ngày bán'
    if time_col not in df.columns:
        return pd.DataFrame(columns=['Giờ', 'Doanh thu'])
    _ensure_datetime(df, time_col)
    valid = df.dropna(subset=[time_col])
    if valid.empty:
        return pd.DataFrame(columns=['Giờ', 'Doanh thu'])
    hours = valid[time_col].dt.hour
    result = valid.groupby(hours)['Thành tiền'].sum().reset_index()
    result.columns = ['Giờ', 'Doanh thu']
    return result

def top_revenue_day(df):
    if df.empty or 'Ngày bán' not in df.columns or 'Thành tiền' not in df.columns:
        return pd.DataFrame(columns=['Ngày', 'Doanh thu'])
    _ensure_datetime(df, 'Ngày bán')
    valid = df.dropna(subset=['Ngày bán'])
    if valid.empty:
        return pd.DataFrame(columns=['Ngày', 'Doanh thu'])
    result = valid.groupby(valid['Ngày bán'].dt.date)['Thành tiền'].sum().sort_values(ascending=False).head(5).reset_index()
    result.columns = ['Ngày', 'Doanh thu']
    return result

def detailed_monthly_revenue(df):
    if df.empty or 'Ngày bán' not in df.columns or 'Thành tiền' not in df.columns:
        return pd.DataFrame(columns=['Tháng', 'Doanh thu'])
    _ensure_datetime(df, 'Ngày bán')
    valid = df.dropna(subset=['Ngày bán'])
    if valid.empty:
        return pd.DataFrame(columns=['Tháng', 'Doanh thu'])
    df['Tháng'] = valid['Ngày bán'].dt.strftime('%m-%Y')
    result = df.groupby('Tháng')['Thành tiền'].sum().reset_index()
    result.columns = ['Tháng', 'Doanh thu']
    return result

def top_5_highest_revenue_products(df):
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Thành tiền' not in df.columns:
        return pd.DataFrame(columns=['Product', 'Doanh thu'])
    result = df.groupby('Tên mặt hàng')['Thành tiền'].sum().nlargest(5).reset_index()
    result.columns = ['Product', 'Doanh thu']
    return result

def bottom_5_lowest_revenue_products(df):
    if df.empty or 'Tên mặt hàng' not in df.columns or 'Thành tiền' not in df.columns:
        return pd.DataFrame(columns=['Product', 'Doanh thu'])
    result = df.groupby('Tên mặt hàng')['Thành tiền'].sum().nsmallest(5).reset_index()
    result.columns = ['Product', 'Doanh thu']
    return result

def most_used_payment_method(df):
    if df.empty or 'Phương thức thanh toán' not in df.columns:
        return pd.DataFrame(columns=['Phương thức thanh toán', 'Số lần sử dụng'])
    result = df['Phương thức thanh toán'].value_counts().reset_index()
    result.columns = ['Phương thức thanh toán', 'Số lần sử dụng']
    return result
