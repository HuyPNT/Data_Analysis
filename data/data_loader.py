import pandas as pd
import os
import glob
import logging

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# Từ điển ánh xạ các tên cột phổ biến (tiếng Anh / viết tắt) sang tên cột chuẩn tiếng Việt
COLUMN_MAPPINGS = {
    # Mã giao dịch
    'transaction_id': 'Mã giao dịch',
    'trans_id': 'Mã giao dịch',
    'order_id': 'Mã giao dịch',
    'invoice_id': 'Mã giao dịch',
    'bill_id': 'Mã giao dịch',
    'ma_giao_dich': 'Mã giao dịch',

    # Ngày bán
    'transaction_datetime': 'Ngày bán',
    'transaction_date': 'Ngày bán',
    'order_date': 'Ngày bán',
    'sale_date': 'Ngày bán',
    'date': 'Ngày bán',
    'datetime': 'Ngày bán',
    'ngay_ban': 'Ngày bán',

    # Tên mặt hàng
    'product_name': 'Tên mặt hàng',
    'item_name': 'Tên mặt hàng',
    'product': 'Tên mặt hàng',
    'item': 'Tên mặt hàng',
    'description': 'Tên mặt hàng',
    'ten_mat_hang': 'Tên mặt hàng',

    # Mã sản phẩm
    'product_id': 'Mã sản phẩm',
    'item_id': 'Mã sản phẩm',
    'sku': 'Mã sản phẩm',
    'ma_san_pham': 'Mã sản phẩm',

    # Số lượng
    'quantity': 'Số lượng',
    'qty': 'Số lượng',
    'quantity_sold': 'Số lượng',
    'so_luong': 'Số lượng',

    # Đơn giá
    'final_unit_price': 'Đơn giá',
    'selling_price': 'Đơn giá',
    'unit_price': 'Đơn giá',
    'price': 'Đơn giá',
    'don_gia': 'Đơn giá',

    # Thành tiền
    'total_amount': 'Thành tiền',
    'net_sales': 'Thành tiền',
    'gross_sales': 'Thành tiền',
    'sales_revenue': 'Thành tiền',
    'total': 'Thành tiền',
    'thanh_tien': 'Thành tiền',

    # Mã nhân viên
    'employee_id': 'Mã nhân viên',
    'staff_id': 'Mã nhân viên',
    'cashier_id': 'Mã nhân viên',
    'ma_nhan_vien': 'Mã nhân viên',

    # Phương thức thanh toán
    'payment_method': 'Phương thức thanh toán',
    'payment_type': 'Phương thức thanh toán',
    'phuong_thuc_thanh_toan': 'Phương thức thanh toán',

    # Mã khách hàng
    'customer_id': 'Mã khách hàng',
    'client_id': 'Mã khách hàng',
    'user_id': 'Mã khách hàng',
    'ma_khach_hang': 'Mã khách hàng',

    # Thành phố
    'city': 'Thành phố',
    'customer_city': 'Thành phố',
    'store_city': 'Thành phố',
    'thanh_pho': 'Thành phố',

    # Vùng miền
    'region': 'Vùng miền',
    'customer_region': 'Vùng miền',
    'store_region': 'Vùng miền',
    'vung_mien': 'Vùng miền',

    # Giỏ hàng
    'basket_id': 'Mã giỏ hàng',
    'cart_id': 'Mã giỏ hàng',
}

# Bộ cột chuẩn của ứng dụng phân tích bán hàng (lấy sales_data làm gốc)
STANDARD_COLUMNS = [
    'Mã giao dịch',
    'Ngày bán',
    'Tên mặt hàng',
    'Mã sản phẩm',
    'Số lượng',
    'Đơn giá',
    'Thành tiền',
    'Mã nhân viên',
    'Phương thức thanh toán',
    'Mã khách hàng',
    'Thành phố',
    'Vùng miền',
    'Mã giỏ hàng',
    'Ngày',
    'Thời gian'
]

def map_and_normalize_columns(df):
    """
    Ánh xạ các tên cột của DataFrame (tiếng Anh, viết tắt, không dấu)
    về bộ tên cột chuẩn tiếng Việt của ứng dụng để mọi chức năng phân tích đều dùng được.
    Lấy bộ cấu trúc sales_data làm gốc để đồng bộ cách hiển thị và báo cáo cho mọi folder nạp vào.
    """
    if df is None or df.empty:
        return df

    # Chuẩn hóa tên cột gốc (bỏ khoảng trắng đầu cuối)
    df.columns = [str(c).strip() for c in df.columns]

    # Tập hợp các target_col đã có sẵn trong df
    target_already_mapped = {c for c in df.columns if c in COLUMN_MAPPINGS.values()}
    rename_dict = {}
    existing_cols_lower = {c.lower(): c for c in df.columns}

    for src_col_lower, target_col in COLUMN_MAPPINGS.items():
        # Nếu target_col đã tồn tại hoặc đã được gán bởi cột ưu tiên trước đó, bỏ qua
        if target_col in target_already_mapped:
            continue
        if src_col_lower in existing_cols_lower:
            actual_col = existing_cols_lower[src_col_lower]
            if actual_col not in rename_dict:
                rename_dict[actual_col] = target_col
                target_already_mapped.add(target_col)

    if rename_dict:
        df.rename(columns=rename_dict, inplace=True)
        logging.info(f"Đã tự động ánh xạ {len(rename_dict)} cột sang định dạng chuẩn: {rename_dict}")

    # Lấy sales_data làm gốc: nếu dataset có các cột chuẩn bán hàng,
    # giữ lại các cột chuẩn để đồng nhất giao diện và chống tràn biểu đồ chất lượng
    std_present = [c for c in STANDARD_COLUMNS if c in df.columns]
    if len(std_present) >= 3:
        df = df[std_present].copy()

    return df

def validate_csv(file_path):
    """
    Kiểm tra file CSV có đọc được và có dữ liệu không.
    Trả về True nếu hợp lệ, False nếu không.
    """
    if not os.path.exists(file_path):
        logging.error(f"File không tồn tại: {file_path}")
        return False
    try:
        df_head = pd.read_csv(file_path, nrows=5)
        if df_head.empty or len(df_head.columns) == 0:
            logging.error(f"File {file_path} không có cột dữ liệu nào.")
            return False
        return True
    except Exception as e:
        logging.error(f"Lỗi khi kiểm tra file {file_path}: {e}")
        return False

def load_single_file(file_path):
    """
    Tải và chuẩn hóa một file CSV bán hàng (hỗ trợ cả sales_data và supermarket_data).
    Trả về DataFrame hoặc DataFrame rỗng nếu lỗi.
    """
    if not os.path.exists(file_path):
        logging.warning(f"File không tồn tại: {file_path}")
        return pd.DataFrame()

    if not validate_csv(file_path):
        logging.warning(f"File không hợp lệ: {file_path}")
        return pd.DataFrame()

    try:
        # Đọc file CSV
        df = pd.read_csv(file_path, low_memory=False)
        if df.empty:
            logging.warning(f"File rỗng: {file_path}")
            return pd.DataFrame()

        # Ánh xạ cột sang chuẩn tiếng Việt
        df = map_and_normalize_columns(df)

        # Xóa các dòng hoàn toàn trống
        df.dropna(how='all', inplace=True)

        # Chuyển đổi kiểu dữ liệu cho các cột số nếu có
        for num_col in ['Số lượng', 'Đơn giá', 'Thành tiền']:
            if num_col in df.columns:
                df[num_col] = pd.to_numeric(df[num_col], errors='coerce')

        # Tự động nhận diện đơn vị tiền tệ gốc (USD nếu giá trị trung vị nhỏ < 1000, ngược lại VNĐ)
        source_currency = 'VNĐ'
        if 'Thành tiền' in df.columns:
            med = df['Thành tiền'].dropna().median()
            if pd.notna(med) and med < 1000:
                source_currency = 'USD'
        df.attrs['source_currency'] = source_currency

        # Chuyển đổi cột Ngày bán sang datetime linh hoạt (hỗ trợ cả có giây và không giây)
        if 'Ngày bán' in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df['Ngày bán']):
                df['Ngày bán'] = pd.to_datetime(df['Ngày bán'], format='mixed', errors='coerce')
            # Tạo thêm cột Ngày và Thời gian phục vụ phân tích
            if 'Ngày' not in df.columns:
                df['Ngày'] = df['Ngày bán'].dt.date
            if 'Thời gian' not in df.columns:
                df['Thời gian'] = df['Ngày bán']

        logging.info(f"Tải thành công: {os.path.basename(file_path)} ({len(df):,} dòng, {len(df.columns)} cột)")
        return df

    except Exception as e:
        logging.error(f"Lỗi khi nạp file {file_path}: {e}")
        return pd.DataFrame()

def load_multiple_files(file_paths):
    """
    Tải nhiều file CSV và gộp lại thành 1 DataFrame duy nhất.
    """
    if not file_paths:
        return pd.DataFrame()

    all_dataframes = []
    for path in file_paths:
        df = load_single_file(path)
        if df is not None and not df.empty:
            all_dataframes.append(df)

    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        combined_df.attrs['source_currency'] = all_dataframes[0].attrs.get('source_currency', 'VNĐ')
        logging.info(f"Gộp {len(all_dataframes)} file thành {len(combined_df):,} dòng")
        return combined_df
    else:
        logging.warning("Không có dữ liệu nào được tải từ các file đã chọn.")
        return pd.DataFrame()

def load_folder(folder_path):
    """
    Tải toàn bộ các file CSV trong thư mục được chỉ định.
    Hỗ trợ cả thư mục sales_data (12 file tháng) lẫn supermarket_data.
    """
    if not os.path.isdir(folder_path):
        logging.error(f"Đường dẫn không phải thư mục: {folder_path}")
        return pd.DataFrame()

    # Tìm tất cả file .csv trong thư mục
    csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    if not csv_files:
        # Tìm đệ quy nếu thư mục con chứa file csv
        csv_files = sorted(glob.glob(os.path.join(folder_path, "**", "*.csv"), recursive=True))

    if not csv_files:
        logging.warning(f"Không tìm thấy file CSV nào trong thư mục: {folder_path}")
        return pd.DataFrame()

    logging.info(f"Tìm thấy {len(csv_files)} file CSV trong thư mục '{os.path.basename(folder_path)}'")
    return load_multiple_files(csv_files)

def load_sales_data(file_or_files_or_dir):
    """
    Hàm tổng quát để nạp dữ liệu:
    - Có thể nhận đường dẫn 1 file CSV.
    - Có thể nhận đường dẫn 1 thư mục chứa các file CSV.
    - Có thể nhận 1 danh sách/tuple các file CSV.
    """
    if isinstance(file_or_files_or_dir, str):
        if os.path.isdir(file_or_files_or_dir):
            return load_folder(file_or_files_or_dir)
        elif os.path.isfile(file_or_files_or_dir):
            return load_single_file(file_or_files_or_dir)
        else:
            logging.error(f"Đường dẫn không tồn tại: {file_or_files_or_dir}")
            return pd.DataFrame()
    elif isinstance(file_or_files_or_dir, (list, tuple)):
        return load_multiple_files(file_or_files_or_dir)
    else:
        logging.error("Đầu vào không hợp lệ cho load_sales_data.")
        return pd.DataFrame()

def load_all_sales_data():
    """
    Tự động tìm thư mục data/sales_data và tải toàn bộ dữ liệu mẫu (dành cho kiểm thử).
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sales_dir = os.path.join(base_dir, 'sales_data')
    if os.path.exists(sales_dir):
        return load_folder(sales_dir)
    return pd.DataFrame()
