import tkinter as tk
from tkinter import messagebox, filedialog, ttk
import os
import threading
from GUI.sidebar import SidebarGUI
from GUI.maincontent import MainContentGUI
from data import data_loader
from FUNCTION.feature_support import is_feature_supported

class TrangChuGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Phân Tích Dữ Liệu Bán Hàng")
        self.root.geometry("1300x800")
        self.root.configure(bg='#f0f2f5')

        # Biến lưu trữ dữ liệu
        self.data = None
        self._data_version = 0

        # =====================================================
        #  Thanh tiêu đề + nút nạp dữ liệu thủ công
        # =====================================================
        header_frame = tk.Frame(self.root, bg='#1a237e')
        header_frame.pack(side="top", fill="x")

        tk.Label(
            header_frame,
            text="📊 Phân Tích Dữ Liệu Bán Hàng",
            font=("Arial", 16, "bold"), fg="white", bg='#1a237e'
        ).pack(side="left", padx=20, pady=10)

        # Frame chứa các nút
        btn_frame = tk.Frame(header_frame, bg='#1a237e')
        btn_frame.pack(side="right", padx=10, pady=5)

        tk.Button(
            btn_frame, text="📁 Chọn Thư Mục",
            command=self.load_folder,
            bg="#27ae60", fg="white", font=("Arial", 10, "bold"),
            relief='flat', padx=10
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame, text="📂 Chọn File CSV",
            command=self.load_file,
            bg="#3498db", fg="white", font=("Arial", 10),
            relief='flat', padx=10
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame, text="💾 Xuất CSV",
            command=self.export_clean_data,
            bg="#8e44ad", fg="white", font=("Arial", 10),
            relief='flat', padx=10
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame, text="🖼️ Lưu Biểu Đồ",
            command=self.save_current_chart,
            bg="#16a085", fg="white", font=("Arial", 10),
            relief='flat', padx=10
        ).pack(side="left", padx=5)

        # Thanh chọn đơn vị tiền tệ (Dropdown có mũi tên)
        tk.Label(
            btn_frame, text="💱 Tiền tệ:",
            font=("Arial", 9, "bold"), fg="white", bg='#1a237e'
        ).pack(side="left", padx=(8, 2))
        self.currency_var = tk.StringVar(value="VNĐ (đ)")
        self.currency_combo = ttk.Combobox(
            btn_frame, textvariable=self.currency_var, state="readonly", width=12,
            values=["VNĐ (đ)", "USD ($)"]
        )
        self.currency_combo.pack(side="left", padx=(0, 5))
        self.currency_combo.bind("<<ComboboxSelected>>", self._on_currency_change)

        # Status bar
        self.status_var = tk.StringVar(value="Chưa có dữ liệu - Vui lòng chọn Thư mục hoặc File CSV để bắt đầu")
        status_bar = tk.Label(
            self.root, textvariable=self.status_var,
            font=("Arial", 9), bg='#ecf0f1', fg='#2c3e50',
            anchor='w', padx=10
        )
        status_bar.pack(side="bottom", fill="x")

        # =====================================================
        #  Sidebar + Content
        # =====================================================
        # Sidebar frame
        self.sidebar_frame = tk.Frame(self.root, bg='#2c3e50', width=210)
        self.sidebar_frame.pack(side="left", fill="y")
        self.sidebar_frame.pack_propagate(False)

        # Content frame
        self.content_frame = tk.Frame(self.root, bg='#e8f5e9')
        self.content_frame.pack(side="right", fill="both", expand=True)

        # Khởi tạo main content và sidebar
        self.main_content = MainContentGUI(self.content_frame)
        self.main_content.pack(fill="both", expand=True)

        self.sidebar = SidebarGUI(self.sidebar_frame, self.handle_sidebar_select)
        self.sidebar.pack(fill="both", expand=True)

        # Ban đầu chưa nạp dữ liệu - để trống và đợi người dùng chọn thủ công
        self.sidebar.update_data(None)
        self.main_content.display_result(None, None)

    def _ask_source_currency(self, detected_currency='VNĐ'):
        """Bắt buộc người dùng chọn đơn vị tiền tệ gốc của dữ liệu trước khi tính toán & hiển thị."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Xác nhận đơn vị tiền tệ")
        dialog.geometry("480x210")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.configure(bg='#f8fafc')

        chosen = {'val': detected_currency}
        tk.Label(
            dialog, text="💱 Xác nhận đơn vị tiền tệ của bộ dữ liệu",
            font=("Arial", 12, "bold"), bg='#f8fafc', fg='#1e293b'
        ).pack(pady=(18, 6))
        tk.Label(
            dialog,
            text=f"Vui lòng chọn đơn vị tiền tệ thực tế của dữ liệu vừa nạp\n(Gợi ý nhận diện: {detected_currency})",
            font=("Arial", 10), bg='#f8fafc', fg='#475569'
        ).pack(pady=(0, 14))

        btn_row = tk.Frame(dialog, bg='#f8fafc')
        btn_row.pack(pady=6)

        def _pick(curr):
            chosen['val'] = curr
            try:
                dialog.grab_release()
            except Exception:
                pass
            dialog.destroy()

        tk.Button(
            btn_row, text="Việt Nam Đồng (VNĐ)", width=21, height=2,
            bg="#2563eb" if detected_currency == 'VNĐ' else "#64748b",
            fg="white", font=("Arial", 10, "bold"), relief='flat', cursor='hand2',
            command=lambda: _pick('VNĐ')
        ).pack(side="left", padx=8)

        tk.Button(
            btn_row, text="Đô la Mỹ (USD - $)", width=21, height=2,
            bg="#059669" if detected_currency == 'USD' else "#64748b",
            fg="white", font=("Arial", 10, "bold"), relief='flat', cursor='hand2',
            command=lambda: _pick('USD')
        ).pack(side="left", padx=8)

        # Căn giữa và đưa cửa sổ lên trên cùng để luôn hiển thị rõ ràng
        self.root.update_idletasks()
        dialog.update_idletasks()
        x = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - 480) // 2)
        y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - 210) // 2)
        dialog.geometry(f"480x210+{x}+{y}")
        dialog.deiconify()
        dialog.lift()
        dialog.attributes('-topmost', True)
        dialog.after(150, lambda: dialog.attributes('-topmost', False) if dialog.winfo_exists() else None)
        dialog.focus_force()
        dialog.grab_set()

        dialog.protocol("WM_DELETE_WINDOW", lambda: _pick(detected_currency))
        self.root.wait_window(dialog)
        return chosen['val']

    def _on_data_loaded(self, df, source_label, success_msg):
        """Callback trên main thread sau khi nạp dữ liệu xong."""
        try:
            if df is None or df.empty:
                raise ValueError("Không tìm thấy hoặc không có dữ liệu hợp lệ.")

            self._data_version += 1

            detected_curr = df.attrs.get('source_currency', 'VNĐ')
            selected_curr = self._ask_source_currency(detected_curr)
            df.attrs['source_currency'] = selected_curr
            df.attrs['data_version'] = self._data_version

            self.data = df
            self.currency_var.set("USD ($)" if selected_curr == 'USD' else "VNĐ (đ)")
            self.sidebar.update_data(self.data)

            default_feature = 'kpi_dashboard' if is_feature_supported('kpi_dashboard', self.data) else None
            self.sidebar.set_active(default_feature)
            display_df = self._get_display_data()
            self.main_content.display_result(default_feature, display_df)

            self.status_var.set(f"✅ Đã nạp {source_label} ({len(self.data):,} dòng | Tiền tệ gốc: {selected_curr})")
            messagebox.showinfo("Thành công", success_msg)
        except Exception as e:
            self._on_data_error(str(e))

    def _on_data_error(self, err_msg):
        """Callback trên main thread khi nạp dữ liệu thất bại."""
        self.data = None
        self.sidebar.update_data(None)
        self.main_content.display_result(None, None)
        self.status_var.set(f"❌ Lỗi: {err_msg}")
        messagebox.showerror("Lỗi", f"Không thể nạp dữ liệu: {err_msg}")

    def _show_loading_state(self, message):
        """Hiển thị thông báo đang nạp rõ ràng ở thanh trạng thái và khung chính."""
        self.status_var.set(message)
        self.main_content.result_text.delete(1.0, tk.END)
        self.main_content.result_text.insert(tk.END, f"\n  {message}\n  Hệ thống đang xử lý dữ liệu, vui lòng đợi trong giây lát...")
        if self.main_content.chart_canvas:
            self.main_content.chart_canvas.get_tk_widget().destroy()
            self.main_content.chart_canvas = None
        self.root.update_idletasks()

    def load_folder(self):
        """Cho phép người dùng chọn một thư mục chứa dữ liệu CSV (chạy nền chống đơ UI)."""
        folder_path = filedialog.askdirectory(title="Chọn thư mục dữ liệu")
        if not folder_path:
            return

        folder_name = os.path.basename(os.path.normpath(folder_path))
        self._show_loading_state(f"⏳ Đang nạp thư mục '{folder_name}'...")

        def worker():
            try:
                from FUNCTION.data_cleaning import full_clean_pipeline
                df = data_loader.load_folder(folder_path)
                if df is not None and not df.empty:
                    src_curr = df.attrs.get('source_currency', 'VNĐ')
                    before_n = len(df)
                    df, rep = full_clean_pipeline(df)
                    df.attrs['source_currency'] = src_curr
                    msg = (
                        f"Đã nạp và tự động làm sạch thư mục '{folder_name}'!\n"
                        f"Số dòng: {before_n:,} → {len(df):,} dòng (trùng: {rep.get('duplicates', 0):,}, ngoại lệ: {rep.get('outliers_count', 0):,})"
                    )
                else:
                    msg = ""
                self.root.after(0, lambda: self._on_data_loaded(df, f"thư mục '{folder_name}'", msg))
            except Exception as e:
                self.root.after(0, lambda err=str(e): self._on_data_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def load_file(self):
        """Cho phép người dùng chọn một hoặc nhiều file CSV (chạy nền chống đơ UI)."""
        file_paths = filedialog.askopenfilenames(
            title="Chọn các file dữ liệu CSV",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
        )

        if not file_paths:
            return

        file_names = ", ".join([os.path.basename(fp) for fp in file_paths])
        self._show_loading_state(f"⏳ Đang nạp {len(file_paths)} file...")

        def worker():
            try:
                from FUNCTION.data_cleaning import full_clean_pipeline
                df = data_loader.load_sales_data(file_paths)
                if df is not None and not df.empty:
                    src_curr = df.attrs.get('source_currency', 'VNĐ')
                    before_n = len(df)
                    df, rep = full_clean_pipeline(df)
                    df.attrs['source_currency'] = src_curr
                    msg = (
                        f"Đã nạp và tự động làm sạch {len(file_paths)} file ({len(df):,} dòng): {file_names}\n"
                        f"Trước → Sau: {before_n:,} → {len(df):,} (trùng: {rep.get('duplicates', 0):,}, ngoại lệ: {rep.get('outliers_count', 0):,})"
                    )
                else:
                    msg = ""
                self.root.after(0, lambda: self._on_data_loaded(df, f"{len(file_paths)} file | {file_names}", msg))
            except Exception as e:
                self.root.after(0, lambda err=str(e): self._on_data_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def export_clean_data(self):
        """Xuất dữ liệu hiện tại ra file CSV (clean_data.csv)."""
        if self.data is None or self.data.empty:
            messagebox.showwarning("Chưa có dữ liệu", "Vui lòng nạp dữ liệu trước khi xuất CSV!")
            return

        save_path = filedialog.asksaveasfilename(
            title="Lưu dữ liệu CSV",
            defaultextension=".csv",
            initialfile="clean_data.csv",
            filetypes=[("CSV Files", "*.csv")]
        )
        if not save_path:
            return

        try:
            self.data.to_csv(save_path, index=False, encoding='utf-8-sig')
            self.status_var.set(f"💾 Đã xuất {len(self.data):,} dòng ra {os.path.basename(save_path)}")
            messagebox.showinfo("Xuất thành công", f"Đã lưu file CSV tại:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể xuất CSV: {str(e)}")

    def save_current_chart(self):
        """Lưu biểu đồ đang hiển thị ra file ảnh PNG."""
        if not hasattr(self.main_content, 'chart_canvas') or self.main_content.chart_canvas is None:
            messagebox.showwarning("Chưa có biểu đồ", "Hiện tại không có biểu đồ nào đang hiển thị!")
            return

        save_path = filedialog.asksaveasfilename(
            title="Lưu biểu đồ PNG",
            defaultextension=".png",
            initialfile="chart.png",
            filetypes=[("PNG Image", "*.png")]
        )
        if not save_path:
            return

        try:
            fig = self.main_content.chart_canvas.figure
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            self.status_var.set(f"🖼️ Đã lưu biểu đồ ra {os.path.basename(save_path)}")
            messagebox.showinfo("Lưu thành công", f"Đã lưu biểu đồ tại:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể lưu biểu đồ: {str(e)}")

    def clean_data(self):
        """Chạy pipeline làm sạch dữ liệu nâng cao."""
        if self.data is None or self.data.empty:
            messagebox.showwarning("Chưa có dữ liệu", "Vui lòng chọn Thư mục hoặc File CSV trước!")
            return

        try:
            from FUNCTION.data_cleaning import full_clean_pipeline
            self._data_version += 1
            src_curr = self.data.attrs.get('source_currency', 'VNĐ')
            before_rows = len(self.data)
            self.data, report = full_clean_pipeline(self.data)
            self.data.attrs['source_currency'] = src_curr
            self.data.attrs['data_version'] = self._data_version
            after_rows = len(self.data)

            self.sidebar.update_data(self.data)

            self.status_var.set(
                f"🧹 Đã làm sạch: {before_rows:,} → {after_rows:,} dòng | "
                f"Xóa {before_rows - after_rows:,} dòng lỗi/trùng"
            )
            messagebox.showinfo("Làm sạch thành công",
                f"Trước: {before_rows:,} dòng\n"
                f"Sau:   {after_rows:,} dòng\n"
                f"Xóa:   {before_rows - after_rows:,} dòng\n\n"
                f"Outliers: {report.get('outliers_count', 0)}\n"
                f"Trùng lặp: {report.get('duplicates', 0)}")

            # Tự động hiển thị báo cáo chất lượng nếu hỗ trợ
            if is_feature_supported('data_quality', self.data):
                self.sidebar.set_active('data_quality')
                self.main_content.display_result('data_quality', self.data)

        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi làm sạch dữ liệu: {str(e)}")

    def _get_display_data(self):
        """Trả về bản sao dữ liệu đã quy đổi đơn vị tiền tệ theo lựa chọn trên Combobox (1 USD = 25,400 VNĐ)."""
        if self.data is None or self.data.empty:
            return self.data

        src_curr = self.data.attrs.get('source_currency', 'VNĐ')
        choice = self.currency_var.get()
        target_curr = "USD" if "USD" in choice else "VNĐ"

        df_out = self.data.copy()
        df_out.attrs['source_currency'] = src_curr
        df_out.attrs['display_currency'] = 'USD ($)' if target_curr == 'USD' else 'VNĐ'
        df_out.attrs['data_version'] = self.data.attrs.get('data_version', self._data_version)

        RATE = 25400.0
        if src_curr == 'USD' and target_curr == 'VNĐ':
            for col in ['Thành tiền', 'Đơn giá']:
                if col in df_out.columns:
                    df_out[col] = df_out[col] * RATE
        elif src_curr == 'VNĐ' and target_curr == 'USD':
            for col in ['Thành tiền', 'Đơn giá']:
                if col in df_out.columns:
                    df_out[col] = df_out[col] / RATE

        return df_out

    def _on_currency_change(self, event=None):
        """Tự động cập nhật lại trang đang xem khi người dùng đổi đơn vị tiền tệ."""
        if self.data is None or self.data.empty:
            return
        active_key = self.sidebar.active_key or 'kpi_dashboard'
        self.main_content.display_result(active_key, self._get_display_data())

    def handle_sidebar_select(self, key):
        self.main_content.display_result(key, self._get_display_data())
