import logging
import pandas as pd

logger = logging.getLogger(__name__)

# Bảng danh mục yêu cầu các cột tối thiểu cho từng chức năng phân tích
FEATURE_REQUIREMENTS = {
    # Nhóm 1: Phân tích cơ bản
    "kpi_dashboard": ["Thành tiền"],
    "revenue_by_time": ["Ngày bán", "Thành tiền"],
    "products_by_qty": ["Tên mặt hàng", "Số lượng"],
    "products_by_rev": ["Tên mặt hàng", "Thành tiền"],
    "monthly": ["Ngày bán", "Thành tiền"],
    "predict": ["Ngày bán", "Thành tiền"],
    "top_products": ["Tên mặt hàng", "Số lượng"],
    "bottom_products": ["Tên mặt hàng", "Số lượng"],
    "by_city": ["Thành phố", "Thành tiền"],
    "by_hour": ["Ngày bán", "Thành tiền"],
    "top_days": ["Ngày bán", "Thành tiền"],
    "top_revenue_products": ["Tên mặt hàng", "Thành tiền"],
    "bottom_revenue_products": ["Tên mặt hàng", "Thành tiền"],
    "payment_method": ["Phương thức thanh toán"],

    # Nhóm 2: Chất lượng dữ liệu
    "data_quality": [], # Luôn khả dụng nếu có dữ liệu
    "outlier_detection": ["Thành tiền"],

    # Nhóm 3: Luật kết hợp
    "association_rules": ["Tên mặt hàng"],
    "frequent_items": ["Tên mặt hàng"],
    "product_recommendations": ["Tên mặt hàng"],

    # Nhóm 4: Phân tích khách hàng
    "rfm_analysis": ["Mã khách hàng", "Ngày bán", "Thành tiền"],
    "customer_segments": ["Mã khách hàng", "Ngày bán", "Thành tiền"],
    "customer_value": ["Mã khách hàng", "Ngày bán", "Thành tiền"],

    # Nhóm 5: Vị trí địa lý
    "revenue_region": ["Thành tiền"],
    "products_region": ["Tên mặt hàng", "Số lượng"],
    "payment_region": ["Phương thức thanh toán"],

    # Nhóm 6: Dự đoán (ML)
    "predict_ml": ["Ngày bán", "Thành tiền"],
    "product_trends": ["Tên mặt hàng", "Số lượng", "Ngày bán"],
    "seasonal": ["Ngày bán", "Thành tiền"],
    "anomaly_detection": ["Ngày bán", "Thành tiền"],

    # Nhóm 7: Hỗ trợ quyết định
    "employee_perf": ["Mã nhân viên", "Thành tiền"],
    "inventory_alerts": ["Tên mặt hàng", "Số lượng"],
    "cross_sell": ["Tên mặt hàng"],
}

def is_feature_supported(key: str, df: pd.DataFrame) -> bool:
    """
    Kiểm tra xem tập dữ liệu hiện tại có đáp ứng được chức năng phân tích tương ứng không.
    Trả về True nếu đáp ứng đủ các cột cần thiết, ngược lại trả về False.
    """
    if df is None or not hasattr(df, 'empty') or df.empty:
        return False

    # Chức năng báo cáo chất lượng luôn hiển thị được nếu có dữ liệu
    if key == "data_quality":
        return True

    # Kiểm tra các cột cơ bản bắt buộc
    req_cols = FEATURE_REQUIREMENTS.get(key, [])
    for col in req_cols:
        if col not in df.columns:
            return False
        # Nếu toàn bộ cột đều là giá trị rỗng/NaN
        if df[col].dropna().empty:
            return False

    # Kiểm tra điều kiện riêng của từng nhóm chức năng:
    if key in ["revenue_region", "products_region", "payment_region"]:
        # Cần có Vùng miền (hoặc region) hoặc Thành phố (hoặc city)
        has_region_or_city = any(
            c in df.columns and not df[c].dropna().empty
            for c in ['Vùng miền', 'region', 'Thành phố', 'city', 'customer_city']
        )
        if not has_region_or_city:
            return False

    if key in ["association_rules", "frequent_items", "product_recommendations"]:
        # Cần có giỏ hàng (basket_id, Mã giỏ hàng) hoặc khách hàng (Mã khách hàng, customer_id)
        has_basket_info = any(
            c in df.columns and not df[c].dropna().empty
            for c in ['Mã giỏ hàng', 'basket_id', 'cart_id', 'Mã khách hàng', 'customer_id']
        )
        if not has_basket_info:
            return False

    if key == "cross_sell":
        has_cust_or_basket = any(
            c in df.columns and not df[c].dropna().empty
            for c in ['Mã khách hàng', 'customer_id', 'Mã giỏ hàng', 'basket_id']
        )
        if not has_cust_or_basket:
            return False

    if key == "by_hour":
        # Cần có cột ngày bán chứa giờ hợp lệ
        if 'Ngày bán' in df.columns:
            try:
                hours = pd.to_datetime(df['Ngày bán'], errors='coerce').dt.hour
                if hours.dropna().empty:
                    return False
            except Exception:
                return False

    return True

def get_supported_features(df: pd.DataFrame) -> dict:
    """
    Trả về dict {key: bool} cho biết tất cả các chức năng có được đáp ứng bởi df không.
    """
    return {key: is_feature_supported(key, df) for key in FEATURE_REQUIREMENTS.keys()}
