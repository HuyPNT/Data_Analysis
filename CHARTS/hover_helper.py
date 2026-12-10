"""
Hỗ trợ hiển thị tooltip khi di chuột vào các điểm tròn (marker='o' hoặc scatter) trên biểu đồ Matplotlib.
"""
import numpy as np


def _place_annot_inside(annot, ax, event):
    """Tự động lật hướng tooltip (trái/phải, trên/dưới) dùng tọa độ pixel của chuột (hoạt động cả với trục chữ/ngày)."""
    try:
        fx, fy = ax.transAxes.inverted().transform((event.x, event.y))
        ox = -14 if fx > 0.58 else 12
        oy = -16 if fy > 0.70 else 12
        ha = 'right' if fx > 0.58 else 'left'
        va = 'top' if fy > 0.70 else 'bottom'
        annot.set_position((ox, oy))
        annot.set_ha(ha)
        annot.set_va(va)
    except Exception:
        annot.set_position((12, 12))
        annot.set_ha('left')
        annot.set_va('bottom')


def attach_point_hover(fig, ax, x_labels=None, y_prefix="Giá trị", x_prefix="Thời gian", y_fmt=None):
    """
    Gắn sự kiện hover chuột cho các đường có điểm tròn hoặc scatter trên trục `ax`.
    Tooltip hiển thị 2 dòng:
      - Dòng 1: Thông tin theo cột dọc (trục Y)
      - Dòng 2: Thông tin ngày/tháng/năm hoặc thời gian bên dưới
    """
    if fig is None or ax is None:
        return

    annot = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(12, 12),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.45", fc="#1e293b", ec="#38bdf8", lw=1.2, alpha=0.95),
        color="white",
        fontsize=8.5,
        fontweight="bold",
        zorder=100,
    )
    annot.set_visible(False)

    def _format_y(val):
        if y_fmt is not None:
            return y_fmt(val)
        return f"{val:,.0f}"

    def _format_x(x_val, idx=None):
        if isinstance(x_labels, dict):
            key = int(round(float(x_val))) if isinstance(x_val, (int, float, np.integer, np.floating)) else x_val
            if key in x_labels:
                return str(x_labels[key])
        if x_labels is not None:
            try:
                i = int(round(float(x_val)))
                if 0 <= i < len(x_labels):
                    return str(x_labels[i])
            except Exception:
                pass
            if idx is not None and 0 <= idx < len(x_labels):
                return str(x_labels[idx])
        if isinstance(x_val, (int, float, np.integer, np.floating)):
            if float(x_val).is_integer():
                return str(int(x_val))
            return f"{x_val:.2f}"
        return str(x_val)

    def _on_move(event):
        if event.inaxes != ax:
            if annot.get_visible():
                annot.set_visible(False)
                fig.canvas.draw_idle()
            return

        found = False
        # 1. Kiểm tra các đường Line2D có marker
        for line in ax.get_lines():
            marker = line.get_marker()
            if marker in (None, "", "None", " "):
                continue
            cont, ind = line.contains(event)
            if cont and "ind" in ind and len(ind["ind"]) > 0:
                idx = int(ind["ind"][0])
                xdata = line.get_xdata()
                ydata = line.get_ydata()
                x_pos = xdata[idx]
                y_pos = ydata[idx]
                try:
                    y_num = float(y_pos)
                    if np.isnan(y_num):
                        continue
                except Exception:
                    continue

                line_label = line.get_label()
                prefix = y_prefix
                if line_label and not str(line_label).startswith("_"):
                    prefix = f"{line_label}"

                x_str = _format_x(x_pos, idx)
                annot.xy = (x_pos, y_pos)
                _place_annot_inside(annot, ax, event)
                annot.set_text(f"{prefix}: {_format_y(y_num)}\n{x_prefix}: {x_str}")
                annot.set_visible(True)
                fig.canvas.draw_idle()
                found = True
                break

        # 2. Kiểm tra các tập điểm scatter (chỉ PathCollection, bỏ qua PolyCollection của fill_between)
        if not found:
            from matplotlib.collections import PathCollection
            for coll in ax.collections:
                if not isinstance(coll, PathCollection):
                    continue
                cont, ind = coll.contains(event)
                if cont and "ind" in ind and len(ind["ind"]) > 0:
                    idx = int(ind["ind"][0])
                    offsets = coll.get_offsets()
                    if idx < len(offsets):
                        x_pos, y_pos = offsets[idx]
                        coll_label = coll.get_label()
                        prefix = y_prefix
                        if coll_label and not str(coll_label).startswith("_"):
                            prefix = f"{coll_label}"
                        x_str = _format_x(x_pos, idx)
                        annot.xy = (x_pos, y_pos)
                        _place_annot_inside(annot, ax, event)
                        annot.set_text(f"{prefix}: {_format_y(float(y_pos))}\n{x_prefix}: {x_str}")
                        annot.set_visible(True)
                        fig.canvas.draw_idle()
                        found = True
                        break

        if not found and annot.get_visible():
            annot.set_visible(False)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", _on_move)


def attach_bar_hover(fig, ax, labels=None, val_prefix="Giá trị", label_prefix="Mục", val_fmt=None, horizontal=False):
    """
    Gắn sự kiện hover chuột cho biểu đồ cột (bar / barh / histogram) trên trục `ax`.
    """
    if fig is None or ax is None:
        return

    annot = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(10, 10),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.45", fc="#1e293b", ec="#38bdf8", lw=1.2, alpha=0.95),
        color="white",
        fontsize=8.5,
        fontweight="bold",
        zorder=100,
    )
    annot.set_visible(False)

    def _fmt_val(v):
        if val_fmt is not None:
            return val_fmt(v)
        return f"{v:,.0f}"

    def _on_move(event):
        if event.inaxes != ax:
            if annot.get_visible():
                annot.set_visible(False)
                fig.canvas.draw_idle()
            return

        found = False
        for idx, bar in enumerate(ax.patches):
            cont, _ = bar.contains(event)
            if cont:
                if horizontal:
                    val = bar.get_width()
                    x_pos = val
                    y_pos = bar.get_y() + bar.get_height() / 2
                    default_lbl = f"[{bar.get_y():.1f} - {bar.get_y() + bar.get_height():.1f}]"
                else:
                    val = bar.get_height()
                    x_pos = bar.get_x() + bar.get_width() / 2
                    y_pos = val
                    default_lbl = f"[{bar.get_x():.1f} - {bar.get_x() + bar.get_width():.1f}]"

                lbl = str(labels[idx]) if (labels is not None and idx < len(labels)) else default_lbl
                annot.xy = (x_pos, y_pos)
                _place_annot_inside(annot, ax, event)
                annot.set_text(f"{val_prefix}: {_fmt_val(val)}\n{label_prefix}: {lbl}")
                annot.set_visible(True)
                fig.canvas.draw_idle()
                found = True
                break

        if not found and annot.get_visible():
            annot.set_visible(False)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", _on_move)
