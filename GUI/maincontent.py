import tkinter as tk
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import logging
from data import data_loader
from FUNCTION import analysis_functions
from FUNCTION.feature_support import is_feature_supported
from CHARTS import chart_functions
from CHARTS import advanced_charts

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

class MainContentGUI(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg='#e8f5e9')
        self.chart_canvas = None
        self.current_currency = 'VNĐ'
        self._view_cache = {}  # (data_version, currency, key) -> (formatted_result, fig)

        # Thanh cuộn lớn cho toàn bộ trang nội dung (độc lập với Sidebar)
        self.scroll_canvas = tk.Canvas(self, bg='#e8f5e9', highlightthickness=0)
        self.v_scrollbar = tk.Scrollbar(self, orient='vertical', command=self.scroll_canvas.yview)
        self.scrollable_frame = tk.Frame(self.scroll_canvas, bg='#e8f5e9')

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))
        )
        self._canvas_window = self.scroll_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.scroll_canvas.bind(
            "<Configure>",
            lambda e: self.scroll_canvas.itemconfig(self._canvas_window, width=e.width)
        )
        self.scroll_canvas.configure(yscrollcommand=self.v_scrollbar.set)

        self.scroll_canvas.pack(side='left', fill='both', expand=True)
        self.v_scrollbar.pack(side='right', fill='y')

        # Chỉ cuộn trang nội dung khi con trỏ nằm trong vùng nội dung (trừ hộp văn bản)
        self.scroll_canvas.bind_all("<MouseWheel>", self._on_mousewheel, add="+")

        # Khu vực hiển thị văn bản với thanh cuộn nhỏ bên trong
        text_frame = tk.Frame(self.scrollable_frame, bg='#e8f5e9')
        text_frame.pack(padx=12, pady=(10, 12), fill='x', expand=False)

        self.result_text = tk.Text(
            text_frame, wrap=tk.WORD, width=75, height=11,
            bg='#f1f8e9', font=('Courier', 10), bd=1, relief='solid'
        )
        self.result_text.pack(side='left', fill='both', expand=True)

        scrollbar = tk.Scrollbar(text_frame, orient='vertical', command=self.result_text.yview)
        scrollbar.pack(side='right', fill='y')
        self.result_text.config(yscrollcommand=scrollbar.set)

        # Khung chứa biểu đồ bên dưới (có khoảng cách thoải mái)
        self.chart_frame = tk.Frame(self.scrollable_frame, bg='#e8f5e9')
        self.chart_frame.pack(padx=12, pady=(4, 16), fill='both', expand=True)

        # =====================================================
        #  Ánh xạ chức năng: key -> {analysis, chart, format}
        # =====================================================
        self.function_map = {
            # ---- PHÂN TÍCH CƠ BẢN (giữ nguyên) ----
            "revenue": {
                "analysis": analysis_functions.calculate_total_revenue,
                "chart": chart_functions.plot_total_revenue_bar,
                "format": lambda x: f"Tổng doanh thu: {x:,.0f} VNĐ"
            },
            "monthly": {
                "analysis": analysis_functions.revenue_by_month,
                "chart": chart_functions.plot_monthly_revenue,
                "format": self.format_dataframe
            },
            "predict": {
                "analysis": analysis_functions.predict_revenue,
                "chart": chart_functions.plot_predicted_revenue,
                "format": lambda x: f"Doanh thu dự đoán (trung bình): {x:,.0f} VNĐ"
            },
            "top_products": {
                "analysis": analysis_functions.top_5_best_selling,
                "chart": chart_functions.plot_top_5_products,
                "format": self.format_dataframe
            },
            "bottom_products": {
                "analysis": analysis_functions.bottom_5_worst_selling,
                "chart": chart_functions.plot_bottom_5_products,
                "format": self.format_dataframe
            },
            "by_city": {
                "analysis": analysis_functions.revenue_by_city,
                "chart": chart_functions.plot_revenue_by_city,
                "format": self.format_dataframe
            },
            "by_hour": {
                "analysis": analysis_functions.revenue_by_hour,
                "chart": chart_functions.plot_revenue_by_hour,
                "format": self.format_dataframe
            },
            "top_days": {
                "analysis": analysis_functions.top_revenue_day,
                "chart": chart_functions.plot_top_revenue_days,
                "format": self.format_dataframe
            },
            "top_revenue_products": {
                "analysis": analysis_functions.top_5_highest_revenue_products,
                "chart": chart_functions.plot_top_revenue_products,
                "format": self.format_dataframe
            },
            "bottom_revenue_products": {
                "analysis": analysis_functions.bottom_5_lowest_revenue_products,
                "chart": chart_functions.plot_bottom_revenue_products,
                "format": self.format_dataframe
            },
            "payment_method": {
                "analysis": analysis_functions.most_used_payment_method,
                "chart": advanced_charts.plot_payment_methods,
                "format": self.format_dataframe
            },

            # ---- CHẤT LƯỢNG DỮ LIỆU ----
            "data_quality": {
                "analysis": self._analysis_data_quality,
                "chart": advanced_charts.plot_data_quality_report,
                "format": self._format_data_quality
            },
            "outlier_detection": {
                "analysis": self._analysis_outlier,
                "chart": advanced_charts.plot_outliers,
                "format": self._format_outlier
            },

            # ---- LUẬT KẾT HỢP ----
            "association_rules": {
                "analysis": self._analysis_association_rules,
                "chart": advanced_charts.plot_association_rules,
                "format": self._format_association_rules
            },
            "frequent_items": {
                "analysis": self._analysis_frequent_items,
                "chart": advanced_charts.plot_frequent_itemsets,
                "format": self.format_dataframe
            },
            "product_recommendations": {
                "analysis": self._analysis_product_recommendations,
                "chart": advanced_charts.plot_product_recommendations,
                "format": self.format_dataframe
            },

            # ---- KHÁCH HÀNG ----
            "rfm_analysis": {
                "analysis": self._analysis_rfm,
                "chart": advanced_charts.plot_rfm_analysis,
                "format": self.format_dataframe
            },
            "customer_segments": {
                "analysis": self._analysis_customer_segments,
                "chart": advanced_charts.plot_customer_segments,
                "format": self._format_customer_segments
            },
            "customer_value": {
                "analysis": self._analysis_customer_value,
                "chart": advanced_charts.plot_customer_value,
                "format": self.format_dataframe
            },

            # ---- PHÂN TÍCH VỊ TRÍ ----
            "revenue_region": {
                "analysis": self._analysis_revenue_region,
                "chart": advanced_charts.plot_revenue_by_region,
                "format": self.format_dataframe
            },
            "products_region": {
                "analysis": self._analysis_products_region,
                "chart": advanced_charts.plot_products_by_region,
                "format": self.format_dataframe
            },
            "payment_region": {
                "analysis": self._analysis_payment_region,
                "chart": advanced_charts.plot_payment_by_region,
                "format": self.format_dataframe
            },

            # ---- DỰ ĐOÁN (ML) ----
            "predict_ml": {
                "analysis": self._analysis_predict_ml,
                "chart": advanced_charts.plot_predict_ml,
                "format": self._format_predict_ml
            },
            "product_trends": {
                "analysis": self._analysis_product_trends,
                "chart": advanced_charts.plot_product_trends,
                "format": self.format_dataframe
            },
            "seasonal": {
                "analysis": self._analysis_seasonal,
                "chart": advanced_charts.plot_seasonal_analysis,
                "format": self.format_dataframe
            },
            "anomaly_detection": {
                "analysis": self._analysis_anomaly,
                "chart": advanced_charts.plot_anomaly_detection,
                "format": self.format_dataframe
            },

            # ---- HỖ TRỢ QUYẾT ĐỊNH ----
            "employee_perf": {
                "analysis": self._analysis_employee_perf,
                "chart": advanced_charts.plot_employee_performance,
                "format": self.format_dataframe
            },
            "inventory_alerts": {
                "analysis": self._analysis_inventory,
                "chart": advanced_charts.plot_inventory_alerts,
                "format": self.format_dataframe
            },
            "cross_sell": {
                "analysis": self._analysis_cross_sell,
                "chart": advanced_charts.plot_cross_sell,
                "format": self.format_dataframe
            },
            "kpi_dashboard": {
                "analysis": self._analysis_kpi,
                "chart": advanced_charts.plot_kpi_dashboard,
                "format": self._format_kpi
            },
            "revenue_by_time": {
                "analysis": self._analysis_revenue_by_time,
                "chart": chart_functions.plot_revenue_by_time,
                "format": self._format_revenue_by_time
            },
            "products_by_qty": {
                "analysis": self._analysis_products_by_qty,
                "chart": chart_functions.plot_products_by_qty,
                "format": self._format_products_by_qty
            },
            "products_by_rev": {
                "analysis": self._analysis_products_by_rev,
                "chart": chart_functions.plot_products_by_revenue,
                "format": self._format_products_by_rev
            },
        }

    # =====================================================
    #  Wrapper analysis functions - gọi module tương ứng
    # =====================================================

    def _analysis_data_quality(self, df):
        from FUNCTION.data_cleaning import data_quality_report
        return data_quality_report(df)

    def _analysis_outlier(self, df):
        from FUNCTION.data_cleaning import detect_outliers_iqr
        outliers, lower, upper = detect_outliers_iqr(df, 'Thành tiền')
        return {'outliers': outliers, 'lower': lower, 'upper': upper}

    def _analysis_association_rules(self, df):
        from FUNCTION.association_rules import generate_rules, get_top_product_pairs
        return {
            'rules': generate_rules(df),
            'pairs': get_top_product_pairs(df, top_n=10),
        }

    def _analysis_frequent_items(self, df):
        from FUNCTION.association_rules import get_top_product_pairs
        return get_top_product_pairs(df, top_n=15)

    def _analysis_product_recommendations(self, df):
        from FUNCTION.association_rules import generate_rules
        rules = generate_rules(df)
        if rules is not None and not rules.empty:
            return rules.head(15)
        import pandas as pd
        return pd.DataFrame(columns=['antecedents', 'consequents', 'confidence', 'lift'])

    def _analysis_rfm(self, df):
        from FUNCTION.customer_analysis import calculate_rfm
        return calculate_rfm(df)

    def _analysis_customer_segments(self, df):
        from FUNCTION.customer_analysis import segment_customers
        rfm_seg, summary = segment_customers(df)
        return {'segments': rfm_seg, 'summary': summary}

    def _analysis_customer_value(self, df):
        from FUNCTION.customer_analysis import customer_lifetime_value
        return customer_lifetime_value(df)

    def _analysis_revenue_region(self, df):
        from FUNCTION.location_analysis import revenue_by_region
        return revenue_by_region(df)

    def _analysis_products_region(self, df):
        from FUNCTION.location_analysis import popular_products_by_region
        return popular_products_by_region(df, top_n=5)

    def _analysis_payment_region(self, df):
        from FUNCTION.location_analysis import payment_by_region
        return payment_by_region(df)

    def _analysis_predict_ml(self, df):
        from FUNCTION.prediction import predict_revenue_linear
        predictions, metrics = predict_revenue_linear(df, months_ahead=3)
        return {'predictions': predictions, 'metrics': metrics}

    def _analysis_product_trends(self, df):
        from FUNCTION.prediction import product_trend_analysis
        return product_trend_analysis(df, top_n=10)

    def _analysis_seasonal(self, df):
        from FUNCTION.prediction import seasonal_analysis
        return seasonal_analysis(df)

    def _analysis_anomaly(self, df):
        from FUNCTION.prediction import detect_anomalies
        return detect_anomalies(df)

    def _analysis_employee_perf(self, df):
        from FUNCTION.decision_support import employee_performance
        return employee_performance(df)

    def _analysis_inventory(self, df):
        from FUNCTION.decision_support import inventory_alerts
        return inventory_alerts(df)

    def _analysis_cross_sell(self, df):
        from FUNCTION.decision_support import cross_sell_recommendations
        return cross_sell_recommendations(df, top_n=10)

    def _analysis_kpi(self, df):
        from FUNCTION.decision_support import kpi_summary
        return kpi_summary(df)

    def _analysis_revenue_by_time(self, df):
        return {
            'monthly': analysis_functions.revenue_by_month(df),
            'hourly': analysis_functions.revenue_by_hour(df),
            'top_days': analysis_functions.top_revenue_day(df),
        }

    def _analysis_products_by_qty(self, df):
        return {
            'top': analysis_functions.top_5_best_selling(df),
            'bottom': analysis_functions.bottom_5_worst_selling(df),
        }

    def _analysis_products_by_rev(self, df):
        city_df = analysis_functions.revenue_by_city(df) if 'Thành phố' in df.columns else None
        return {
            'top': analysis_functions.top_5_highest_revenue_products(df),
            'bottom': analysis_functions.bottom_5_lowest_revenue_products(df),
            'by_city': city_df,
        }

    # =====================================================
    #  Format functions
    # =====================================================

    def _format_data_quality(self, report):
        if not report:
            return "Không có dữ liệu"
        lines = [
            "═══════════════════════════════════════════════",
            "           BÁO CÁO CHẤT LƯỢNG DỮ LIỆU",
            "═══════════════════════════════════════════════",
            f"  📊 Tổng số dòng:         {report.get('total_rows', 0):>10,}",
            f"  📋 Tổng số cột:          {report.get('total_columns', 0):>10}",
            f"  🔁 Giao dịch trùng:      {report.get('duplicates', 0):>10,}",
            f"  ⚠️  Giao dịch bất thường (Outlier): {report.get('outliers_count', 0):>10,}",
            "",
            "  📉 Giá trị thiếu theo cột:",
        ]
        for col, count in report.get('missing_values', {}).items():
            pct = report.get('missing_percentage', {}).get(col, 0)
            status = "✅" if count == 0 else "❌"
            lines.append(f"     {status} {col:<25} {count:>5} ({pct:.1f}%)")

        lines.append("")
        lines.append("  🔢 Số giá trị duy nhất:")
        for col, count in report.get('unique_values', {}).items():
            lines.append(f"     • {col:<25} {count:>5}")

        return "\n".join(lines)

    def _format_outlier(self, result):
        if not result:
            return "Không có dữ liệu"
        outliers = result['outliers']
        lower = result['lower']
        upper = result['upper']
        lines = [
            "═══════════════════════════════════════════════",
            "         PHÁT HIỆN GIÁ TRỊ NGOẠI LỆ",
            "═══════════════════════════════════════════════",
            f"  📏 Ngưỡng dưới (IQR): {lower:>15,.2f} {self.current_currency}",
            f"  📏 Ngưỡng trên (IQR): {upper:>15,.2f} {self.current_currency}",
            f"  ⚠️  Số outlier:        {len(outliers):>15,}",
            "",
        ]
        if not outliers.empty:
            lines.append("  Top 10 giao dịch bất thường:")
            top = outliers.nlargest(10, 'Thành tiền')
            for _, row in top.iterrows():
                lines.append(
                    f"    • {row.get('Mã giao dịch', 'N/A')} | "
                    f"{row.get('Tên mặt hàng', 'N/A')} | "
                    f"{row.get('Thành tiền', 0):,.0f} VNĐ"
                )
        else:
            lines.append("  ✅ Không phát hiện outlier nào!")
        return "\n".join(lines)

    def _format_customer_segments(self, result):
        if not result:
            return "Không có dữ liệu"
        segments = result.get('segments')
        summary = result.get('summary')
        lines = [
            "═══════════════════════════════════════════════",
            "         PHÂN KHÚC KHÁCH HÀNG (K-MEANS)",
            "═══════════════════════════════════════════════",
        ]
        if summary is not None and not summary.empty:
            sil = summary.attrs.get('silhouette_score', None)
            best_k = summary.attrs.get('n_clusters', None)
            sil_by_k = summary.attrs.get('silhouette_by_k', None)
            if sil is not None:
                lines.append(f"  🎯 k tối ưu: {best_k}  |  Silhouette Score: {sil:.4f}")
            if sil_by_k:
                k_str = " | ".join([f"k={k}: {v:.4f}" for k, v in sil_by_k.items()])
                lines.append(f"  📊 Thử nghiệm k: {k_str}")
            lines.append("")
            lines.append("  Tổng hợp theo phân khúc:")
            lines.append(self.format_dataframe(summary))
        if segments is not None and not segments.empty:
            lines.append("")
            seg_counts = segments['Phân khúc'].value_counts()
            lines.append("  Phân bổ:")
            for seg, count in seg_counts.items():
                lines.append(f"    • {seg}: {count} khách hàng")
        return "\n".join(lines)

    def _format_predict_ml(self, result):
        if not result:
            return "Không có dữ liệu"
        predictions = result.get('predictions')
        metrics = result.get('metrics', {})
        lines = [
            "═══════════════════════════════════════════════",
            "       DỰ ĐOÁN DOANH THU (LINEAR REGRESSION)",
            "═══════════════════════════════════════════════",
            f"  📊 Độ phù hợp (R² Score):         {metrics.get('r2_score', 0):.4f}",
            f"  📉 Sai số tuyệt đối TB (MAE):     {metrics.get('mae', 0):,.2f} {self.current_currency}  (Baseline: {metrics.get('baseline_mae', 0):,.2f} {self.current_currency})",
            f"  📏 Sai số toàn phương (RMSE):     {metrics.get('rmse', 0):,.2f} {self.current_currency}  (Baseline: {metrics.get('baseline_rmse', 0):,.2f} {self.current_currency})",
            f"  📈 Xu hướng (Trend):              {metrics.get('trend', 'N/A')}",
            "",
        ]
        if metrics.get('model_comparison'):
            import pandas as pd
            lines.append(f"  🏆 Mô hình tốt nhất (MAE thấp nhất): {metrics.get('best_model', 'N/A')}")
            lines.append("  📋 So sánh các mô hình (Tập Test 20% cuối):")
            lines.append(self.format_dataframe(pd.DataFrame(metrics['model_comparison'])))
            lines.append("")
        if predictions is not None and not predictions.empty:
            lines.append("  Dự đoán theo tháng:")
            lines.append(self.format_dataframe(predictions))
        return "\n".join(lines)

    def _format_kpi(self, kpi):
        if not kpi:
            return "Không có dữ liệu"
        lines = [
            "═══════════════════════════════════════════════",
            "              TỔNG HỢP KPI",
            "═══════════════════════════════════════════════",
            f"  💰 Tổng doanh thu:       {kpi.get('tong_doanh_thu', 0):>15,.2f} {self.current_currency}" if 'USD' in self.current_currency else f"  💰 Tổng doanh thu:       {kpi.get('tong_doanh_thu', 0):>15,.0f} {self.current_currency}",
            f"  🧾 Số giao dịch:         {kpi.get('so_giao_dich', 0):>15,}",
            f"  💵 Giá trị TB/GD:        {kpi.get('gia_tri_tb_gd', 0):>15,.2f} {self.current_currency}" if 'USD' in self.current_currency else f"  💵 Giá trị TB/GD:        {kpi.get('gia_tri_tb_gd', 0):>15,.0f} {self.current_currency}",
            f"  👥 Số khách hàng:        {kpi.get('so_khach_hang', 0):>15,}",
            f"  📦 Số sản phẩm:          {kpi.get('so_san_pham', 0):>15}",
            f"  🏆 SP bán chạy nhất:     {kpi.get('sp_ban_chay_nhat', 'N/A')}",
            f"  💎 SP doanh thu cao nhất:{kpi.get('sp_doanh_thu_cao_nhat', 'N/A')}",
            f"  🏙️  TP doanh thu cao nhất:{kpi.get('thanh_pho_dt_cao_nhat', 'N/A')}",
            f"  💳 PT thanh toán phổ biến:{kpi.get('pt_thanh_toan_pho_bien', 'N/A')}",
            f"  🕐 Giờ bán chạy nhất:   {kpi.get('gio_ban_chay_nhat', 'N/A')}",
            f"  📅 Tháng DT cao nhất:    {kpi.get('thang_dt_cao_nhat', 'N/A')}",
            f"  📈 Tăng trưởng DT:       {kpi.get('tang_truong_dt', 0):>+14.1f}%",
            f"  🔄 Tỷ lệ KH quay lại:   {kpi.get('ty_le_kh_quay_lai', 0):>14.1f}%",
        ]
        return "\n".join(lines)

    def _format_association_rules(self, result):
        if not result:
            return "Không có dữ liệu"
        rules = result.get('rules')
        pairs = result.get('pairs')
        lines = [
            "═══════════════════════════════════════════════",
            "     PHÂN TÍCH GIỎ HÀNG & MUA KÈM (APRIORI)",
            "═══════════════════════════════════════════════",
            "",
        ]
        if rules is not None and not rules.empty:
            sup = rules.attrs.get('used_support', 0.01)
            conf = rules.attrs.get('used_confidence', 0.3)
            lines.append(f"🔗 1. LUẬT KẾT HỢP (min_support={sup}, min_confidence={conf}):")
            lines.append(self.format_dataframe(rules.head(20)))
        else:
            lines.append("🔗 1. LUẬT KẾT HỢP: Không tìm thấy luật thỏa ngưỡng kể cả khi đã nới ngưỡng.")
        if pairs is not None and not pairs.empty:
            lines.extend([
                "",
                "🛒 2. TOP 10 CẶP SẢN PHẨM HAY MUA CÙNG NHAU:",
                self.format_dataframe(pairs),
            ])
        return "\n".join(lines)

    def _format_revenue_by_time(self, result):
        if not result:
            return "Không có dữ liệu"
        lines = [
            "═══════════════════════════════════════════════",
            "        PHÂN TÍCH DOANH THU THEO THỜI GIAN",
            "═══════════════════════════════════════════════",
            "",
            "📅 1. DOANH THU THEO THÁNG:",
            self.format_dataframe(result.get('monthly')),
            "",
            "⏰ 2. DOANH THU THEO GIỜ:",
            self.format_dataframe(result.get('hourly')),
            "",
            "🗓️ 3. TOP 5 NGÀY DOANH THU CAO NHẤT:",
            self.format_dataframe(result.get('top_days')),
        ]
        return "\n".join(lines)

    def _format_products_by_qty(self, result):
        if not result:
            return "Không có dữ liệu"
        lines = [
            "═══════════════════════════════════════════════",
            "        SẢN PHẨM THEO SỐ LƯỢNG BÁN",
            "═══════════════════════════════════════════════",
            "",
            "🏆 TOP 5 SẢN PHẨM BÁN CHẠY NHẤT:",
            self.format_dataframe(result.get('top')),
            "",
            "⚠️ TOP 5 SẢN PHẨM BÁN CHẬM NHẤT:",
            self.format_dataframe(result.get('bottom')),
        ]
        return "\n".join(lines)

    def _format_products_by_rev(self, result):
        if not result:
            return "Không có dữ liệu"
        lines = [
            "═══════════════════════════════════════════════",
            "     PHÂN TÍCH DOANH THU SẢN PHẨM & THÀNH PHỐ",
            "═══════════════════════════════════════════════",
            "",
            "💎 TOP 5 SẢN PHẨM DOANH THU CAO NHẤT:",
            self.format_dataframe(result.get('top')),
            "",
            "📉 TOP 5 SẢN PHẨM DOANH THU THẤP NHẤT:",
            self.format_dataframe(result.get('bottom')),
        ]
        if result.get('by_city') is not None and not result.get('by_city').empty:
            lines.extend([
                "",
                "🏙️ DOANH THU THEO THÀNH PHỐ:",
                self.format_dataframe(result.get('by_city')),
            ])
        return "\n".join(lines)

    def format_dataframe(self, df):
        import pandas as pd
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            return "Không có dữ liệu"
        if not isinstance(df, pd.DataFrame):
            return str(df)

        # Thêm định dạng số phù hợp cho từng loại cột
        formatted_df = df.copy()
        decimal_cols = {'support', 'confidence', 'lift', 'R²', 'Tỷ lệ (%)', 'Tỷ lệ mua cùng (%)', 'Độ thay đổi (%)', 'Recency TB', 'Frequency TB'}
        for col in formatted_df.columns:
            if formatted_df[col].dtype in ['int64', 'float64']:
                if col in decimal_cols:
                    formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:,.3f}" if pd.notna(x) else "N/A")
                else:
                    formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A")

        # Đồng nhất tên cột sang tiếng Việt (kèm chú thích kỹ thuật trong ngoặc khi cần)
        col_display_map = {
            'Product': 'Tên mặt hàng',
            'antecedents': 'SP mua trước',
            'consequents': 'SP mua kèm',
            'support': 'Độ phổ biến (Support)',
            'confidence': 'Độ tin cậy (Confidence)',
            'lift': 'Mức liên kết (Lift)',
            'Recency': 'Ngày chưa mua (R)',
            'Frequency': 'Tần suất (F)',
            'Monetary': 'Chi tiêu (M)',
            'R_Score': 'Điểm R',
            'F_Score': 'Điểm F',
            'M_Score': 'Điểm M',
            'RFM_Score': 'Điểm RFM',
            'Recency TB': 'Ngày chưa mua TB',
            'Frequency TB': 'Tần suất TB',
            'Monetary TB': 'Chi tiêu TB',
        }
        formatted_df = formatted_df.rename(columns={k: v for k, v in col_display_map.items() if k in formatted_df.columns})

        COLUMN_PADDING = 4  # Khoảng cách giữa các cột

        # Xác định độ rộng max cho từng cột
        col_widths = {}
        for col in formatted_df.columns:
            max_width = max(
                len(str(col)),
                max(len(str(val)) for val in formatted_df[col]) if not formatted_df.empty else 0
            )
            col_widths[col] = max_width

        # Tạo chuỗi header
        header = []
        for col in formatted_df.columns:
            header.append(str(col).ljust(col_widths[col] + COLUMN_PADDING))
        header_str = ''.join(header)

        # Tạo separator
        sep_str = '-' * len(header_str)

        # Tạo các dòng dữ liệu
        rows = []
        for _, row in formatted_df.iterrows():
            row_str = []
            for col in formatted_df.columns:
                cell_value = str(row[col])
                row_str.append(cell_value.ljust(col_widths[col] + COLUMN_PADDING))
            rows.append(''.join(row_str))

        result = header_str + '\n' + sep_str + '\n' + '\n'.join(rows)
        return result

    def clear_cache(self):
        """Xóa bộ nhớ đệm kết quả/biểu đồ khi nạp dữ liệu mới hoặc làm sạch dữ liệu."""
        self._view_cache.clear()
        import matplotlib.pyplot as plt
        plt.close('all')

    def display_result(self, key, data=None):
        """Hiển thị kết quả văn bản và biểu đồ dựa trên key."""
        logging.info(f"Gọi display_result với key: {key}, data: {'rỗng' if data is None else len(data)} dòng")
        self.result_text.delete(1.0, tk.END)

        # Xóa biểu đồ cũ nếu có
        if self.chart_canvas:
            self.chart_canvas.get_tk_widget().destroy()
            self.chart_canvas = None

        if data is None or (hasattr(data, 'empty') and data.empty):
            self.result_text.insert(tk.END, "Chưa có dữ liệu - Vui lòng chọn '📁 Chọn Thư Mục' hoặc '📂 Chọn File CSV' ở thanh phía trên để bắt đầu.")
            return

        title_map = {
            "kpi_dashboard": "📊 Tổng Hợp KPI Toàn Cảnh Hoạt Động",
            "monthly": "📅 Doanh Thu Theo Tháng",
            "predict": "🔮 Dự Đoán Doanh Thu (Trung Bình)",
            "top_products": "🏆 Top 5 Sản Phẩm Bán Chạy",
            "bottom_products": "⚠️ Top 5 Sản Phẩm Bán Chậm",
            "by_city": "🏙️ Doanh Thu Theo Thành Phố",
            "by_hour": "⏰ Doanh Thu Theo Giờ",
            "top_days": "🗓️ Ngày Doanh Thu Cao Nhất",
            "top_revenue_products": "💎 Top 5 Sản Phẩm Doanh Thu Cao",
            "bottom_revenue_products": "📉 Top 5 Sản Phẩm Doanh Thu Thấp",
            "payment_method": "💳 Phân Tích Phương Thức Thanh Toán",
            "data_quality": "📋 Báo Cáo Chất Lượng Dữ Liệu",
            "outlier_detection": "⚠️ Phát Hiện Giao Dịch Bất Thường (Giá Trị Quá Cao/Thấp)",
            "association_rules": "🔗 Phân Tích Sản Phẩm Mua Kèm (Luật Kết Hợp)",
            "frequent_items": "🛒 Sản Phẩm Hay Mua Cùng Nhau",
            "product_recommendations": "💡 Gợi Ý Sản Phẩm Bán Kèm",
            "rfm_analysis": "👥 Hành Vi Khách Hàng (Mới Mua - Tần Suất - Chi Tiêu)",
            "customer_segments": "🎯 Phân Nhóm Khách Hàng (Gom Cụm)",
            "customer_value": "💰 Giá Trị Khách Hàng Trọn Đời",
            "revenue_region": "🗺️ Doanh Thu Theo Vùng Miền",
            "products_region": "📦 Sản Phẩm Phổ Biến Theo Vùng Miền",
            "payment_region": "💳 Phương Thức Thanh Toán Theo Vùng Miền",
            "predict_ml": "📈 Dự Báo Doanh Thu (Mô Hình Học Máy)",
            "product_trends": "📊 Phân Tích Xu Hướng Mặt Hàng",
            "seasonal": "☀️ Phân Tích Mùa Vụ Kinh Doanh",
            "anomaly_detection": "🚨 Phát Hiện Ngày Doanh Thu Bất Thường",
            "employee_perf": "👨‍💼 Đánh Giá Hiệu Suất Nhân Viên",
            "inventory_alerts": "📦 Báo Cáo Tồn Kho",
            "cross_sell": "🛍️ Gợi Ý Bán Kèm",
        }

        if key is None or key not in self.function_map:
            self.result_text.insert(tk.END, "Vui lòng chọn chức năng phân tích từ thanh bên trái.")
            return

        # Kiểm tra dữ liệu có đáp ứng chức năng hay không
        if not is_feature_supported(key, data):
            # Yêu cầu: Những trang giao diện không hiển thị được dữ liệu thì chỉ để trống trang
            self.result_text.delete(1.0, tk.END)
            return

        try:
            self.current_currency = data.attrs.get('display_currency', data.attrs.get('source_currency', 'VNĐ'))
            data_ver = data.attrs.get('data_version', id(data))
            cache_key = (data_ver, self.current_currency, key)

            if cache_key in self._view_cache:
                formatted_result, fig = self._view_cache[cache_key]
            else:
                # Lấy hàm phân tích và định dạng
                func_info = self.function_map[key]
                result = func_info["analysis"](data)
                logging.info(f"Kết quả phân tích cho {key}: hoàn thành")
                formatted_result = func_info["format"](result)

                chart_func = func_info.get("chart")
                fig = chart_func(data) if chart_func else None
                self._view_cache[cache_key] = (formatted_result, fig)

            # Hiển thị văn bản
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, formatted_result)

            # Hiển thị biểu đồ
            if fig:
                self.display_chart(fig)
            else:
                logging.warning(f"Không tạo được biểu đồ cho key: {key}")

        except Exception as e:
            logging.error(f"Lỗi trong display_result ({key}): {str(e)}")
            import traceback
            traceback.print_exc()
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"Đã xảy ra lỗi khi phân tích: {str(e)}")
            messagebox.showerror("Lỗi", f"Đã xảy ra lỗi: {str(e)}")

    def _on_mousewheel(self, event):
        widget = event.widget.winfo_containing(event.x_root, event.y_root)
        if widget is not None and str(widget).startswith(str(self)) and widget != self.result_text:
            self.scroll_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def display_chart(self, fig):
        """Hiển thị biểu đồ Matplotlib trong khung chart_frame có thể cuộn dọc."""
        if self.chart_canvas:
            self.chart_canvas.get_tk_widget().destroy()

        self.chart_canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        self.chart_canvas.draw()
        widget = self.chart_canvas.get_tk_widget()
        # Đặt chiều cao đúng theo kích thước figure để thanh cuộn dọc cuộn trọn vẹn
        fig_w_px = int(fig.get_figwidth() * fig.dpi)
        fig_h_px = int(fig.get_figheight() * fig.dpi)
        widget.config(width=fig_w_px, height=fig_h_px)
        widget.pack(fill="x", expand=False, padx=8, pady=(4, 16))
        self.scrollable_frame.update_idletasks()
        self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))
        self.scroll_canvas.yview_moveto(0)
