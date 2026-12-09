import tkinter as tk
from tkinter import ttk
from FUNCTION.feature_support import is_feature_supported

class SidebarGUI(tk.Frame):
    def __init__(self, parent, on_menu_click):
        super().__init__(parent, bg='#2c3e50')
        self.on_menu_click = on_menu_click
        self.data = None
        self.active_key = None
        self.button_widgets = {}  # key -> (button, original_text)

        # Tạo canvas + scrollbar để sidebar cuộn được (thu gọn vừa khít)
        self.canvas = tk.Canvas(self, bg='#2c3e50', highlightthickness=0, width=168)
        self.scrollbar = tk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg='#2c3e50')

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        # Hỗ trợ cuộn bằng chuột độc lập (chỉ cuộn khi con trỏ nằm trong Sidebar)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel, add="+")

        # =====================================================
        #  Danh sách chức năng theo nhóm
        # =====================================================
        menu_groups = [
            ("📊 PHÂN TÍCH CƠ BẢN", [
                ("Tổng Hợp KPI", "kpi_dashboard"),
                ("Doanh Thu Theo Thời Gian", "revenue_by_time"),
                ("Sản Phẩm Theo Số Lượng", "products_by_qty"),
                ("Doanh Thu SP & Thành Phố", "products_by_rev"),
                ("PT Thanh Toán", "payment_method"),
            ]),
            ("🧹 CHẤT LƯỢNG DỮ LIỆU", [
                ("Báo Cáo Chất Lượng", "data_quality"),
                ("Giá Trị Bất Thường", "outlier_detection"),
            ]),
            ("🔗 PHÂN TÍCH MUA KÈM", [
                ("Phân Tích Giỏ Hàng", "association_rules"),
            ]),
            ("👥 KHÁCH HÀNG", [
                ("Phân Tích RFM", "rfm_analysis"),
                ("Phân Khúc KH", "customer_segments"),
                ("Giá Trị Vòng Đời KH", "customer_value"),
            ]),
            ("📍 PHÂN TÍCH VỊ TRÍ", [
                ("DT Theo Vùng Miền", "revenue_region"),
                ("SP Theo Vùng Miền", "products_region"),
                ("Thanh Toán Theo Vùng", "payment_region"),
            ]),
            ("📈 DỰ BÁO XU HƯỚNG", [
                ("Dự Đoán Doanh Thu", "predict_ml"),
                ("Xu Hướng Sản Phẩm", "product_trends"),
                ("Phân Tích Mùa Vụ", "seasonal"),
                ("Phát Hiện Bất Thường", "anomaly_detection"),
            ]),
            ("💡 HỖ TRỢ QUYẾT ĐỊNH", [
                ("Hiệu Suất Nhân Viên", "employee_perf"),
                ("Báo Cáo Tồn Kho", "inventory_alerts"),
                ("Gợi Ý Bán Kèm (KH)", "cross_sell"),
            ]),
        ]

        for group_title, buttons in menu_groups:
            self.create_section(group_title, buttons)

        # Cập nhật trạng thái ban đầu (chưa nạp dữ liệu)
        self.update_data(None)

    def _on_mousewheel(self, event):
        widget = event.widget.winfo_containing(event.x_root, event.y_root)
        if widget is not None and str(widget).startswith(str(self)):
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def create_section(self, title, buttons):
        """Tạo một nhóm chức năng với tiêu đề."""
        # Separator
        sep = ttk.Separator(self.scrollable_frame, orient='horizontal')
        sep.pack(fill='x', pady=(8, 2), padx=5)

        # Section title
        tk.Label(
            self.scrollable_frame, text=title,
            font=('Arial', 10, 'bold'), bg='#2c3e50', fg='#1abc9c',
            anchor='w'
        ).pack(fill='x', padx=10, pady=(4, 2))

        # Buttons
        for text, key in buttons:
            self.create_button(text, key)

    def create_button(self, text, key):
        button = tk.Button(
            self.scrollable_frame,
            text=text,
            font=('Arial', 9),
            bg='#243342', fg='#7f8c8d',
            activebackground='#388e3c', activeforeground='white',
            relief='flat',
            anchor='w', padx=8,
            command=lambda k=key: self._handle_click(k)
        )
        button.pack(fill='x', padx=8, pady=2)

        # Lưu tham chiếu widget
        self.button_widgets[key] = (button, text)

        # Hiệu ứng hover (chỉ khi có data)
        button.bind("<Enter>", lambda e, b=button, k=key: self._on_enter(b, k))
        button.bind("<Leave>", lambda e, b=button, k=key: self._on_leave(b, k))

    def _get_btn_style(self, key):
        """Trả về (bg, fg, font) theo trạng thái active / supported / unsupported."""
        if self.data is None or (hasattr(self.data, 'empty') and self.data.empty):
            return '#243342', '#7f8c8d', ('Arial', 9)
        if key == self.active_key:
            return '#1abc9c', '#ffffff', ('Arial', 9, 'bold')
        if is_feature_supported(key, self.data):
            return '#34495e', 'white', ('Arial', 9)
        return '#243342', '#95a5a6', ('Arial', 9)

    def _refresh_all_buttons(self):
        for k, (btn, original_text) in self.button_widgets.items():
            bg, fg, fnt = self._get_btn_style(k)
            cursor = 'arrow' if (self.data is None or (hasattr(self.data, 'empty') and self.data.empty)) else 'hand2'
            btn.config(text=original_text, bg=bg, fg=fg, font=fnt, cursor=cursor)

    def set_active(self, key):
        """Đặt nút tính năng đang chọn để giữ sáng liên tục đến khi chọn tính năng khác."""
        self.active_key = key
        self._refresh_all_buttons()

    def _on_enter(self, button, key):
        if self.data is not None and not self.data.empty:
            if key == self.active_key:
                button.config(bg='#16a085')
            elif is_feature_supported(key, self.data):
                button.config(bg='#3f5a7a')
            else:
                button.config(bg='#28394a')

    def _on_leave(self, button, key):
        bg, fg, fnt = self._get_btn_style(key)
        button.config(bg=bg, fg=fg, font=fnt)

    def _handle_click(self, key):
        if self.data is None or (hasattr(self.data, 'empty') and self.data.empty):
            self.show_warning()
        else:
            self.set_active(key)
            self.on_menu_click(key)

    def update_data(self, data):
        """
        Cập nhật trạng thái giao diện của sidebar:
        - Giữ nguyên tên chức năng sạch sẽ, KHÔNG điền thêm chữ 'trống'.
        - Giữ sáng nút đang được chọn cho đến khi người dùng bấm sang tính năng khác.
        """
        self.data = data
        if data is None or (hasattr(data, 'empty') and data.empty):
            self.active_key = None
        self._refresh_all_buttons()

    def show_warning(self):
        """Hiển thị cảnh báo nếu chưa có dữ liệu."""
        from tkinter import messagebox
        messagebox.showwarning("Chưa có dữ liệu", "Vui lòng chọn File CSV hoặc Thư mục dữ liệu trước!")
