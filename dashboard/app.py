from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from data import (
    load_filter_options,
    load_forecast_daily,
    load_inventory_daily,
    summarize_forecast,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLD_PATH = PROJECT_ROOT / "dataset" / "processed" / "gold"

st.set_page_config(
    page_title="Dự báo nhu cầu & tồn kho",
    page_icon="📦",
    layout="wide",
)


@st.cache_data(ttl=300, show_spinner=False)
def cached_filter_options(gold_path: str) -> dict:
    return load_filter_options(Path(gold_path))


@st.cache_data(ttl=300, show_spinner=False)
def cached_inventory_daily(
    gold_path: str,
    start_date: date,
    end_date: date,
    categories: tuple[str, ...],
    states: tuple[str, ...],
    stores: tuple[str, ...],
) -> pd.DataFrame:
    return load_inventory_daily(
        Path(gold_path), start_date, end_date, categories, states, stores
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_forecast_daily(
    gold_path: str,
    start_date: date,
    end_date: date,
    categories: tuple[str, ...],
    states: tuple[str, ...],
    stores: tuple[str, ...],
) -> pd.DataFrame:
    return load_forecast_daily(
        Path(gold_path), start_date, end_date, categories, states, stores
    )


st.title("Dự báo nhu cầu & tồn kho")
st.caption(
    "Phân tích hiệu quả dự báo và rủi ro hết hàng theo thời gian, danh mục "
    "sản phẩm và cửa hàng."
)

try:
    options = cached_filter_options(str(GOLD_PATH))
except FileNotFoundError as error:
    st.error(f"Không tìm thấy dữ liệu Gold cần thiết: {error}")
    st.stop()

with st.sidebar:
    st.header("Bộ lọc")
    default_start = max(
        options["min_date"], options["max_date"] - timedelta(days=27)
    )
    selected_dates = st.date_input(
        "Khoảng ngày",
        value=(default_start, options["max_date"]),
        min_value=options["min_date"],
        max_value=options["max_date"],
    )
    categories = st.multiselect(
        "Danh mục", options["categories"], default=list(options["categories"])
    )
    states = st.multiselect(
        "Bang / khu vực", options["states"], default=list(options["states"])
    )
    stores = st.multiselect(
        "Cửa hàng", options["stores"], default=list(options["stores"])
    )

if isinstance(selected_dates, tuple):
    start_date, end_date = selected_dates
    if start_date is None:
        start_date = options["min_date"]
    if end_date is None:
        end_date = start_date
else:
    start_date = end_date = selected_dates

if start_date > end_date:
    st.error("Ngày bắt đầu phải trước hoặc bằng ngày kết thúc.")
    st.stop()

selection = (
    str(GOLD_PATH),
    start_date,
    end_date,
    tuple(categories),
    tuple(states),
    tuple(stores),
)

with st.spinner("Đang tổng hợp số liệu theo bộ lọc..."):
    inventory_daily = cached_inventory_daily(*selection)
    forecast_daily = cached_forecast_daily(*selection)

if inventory_daily.empty:
    st.warning("Không có dữ liệu tồn kho cho bộ lọc đã chọn.")
    st.stop()

inventory_daily["date"] = pd.to_datetime(inventory_daily["date"])
forecast_daily["date"] = pd.to_datetime(forecast_daily["date"])

total_records = int(inventory_daily["record_count"].sum())
total_stockouts = int(inventory_daily["stockout_count"].sum())
stockout_rate = total_stockouts / total_records * 100 if total_records else 0.0
total_lost_sales = float(inventory_daily["lost_sales"].sum())
mae, wape = summarize_forecast(forecast_daily)

metric_columns = st.columns(3)
metric_columns[0].metric(
    "MAE · baseline Lag 7",
    f"{mae:,.2f}" if mae is not None else "N/A",
    help="Sai số tuyệt đối trung bình giữa nhu cầu thực tế và nhu cầu cùng thứ "
    "trong tuần trước, trên các ngày có đủ dữ liệu.",
)
metric_columns[1].metric(
    "WAPE · baseline Lag 7",
    f"{wape:,.2f}%" if wape is not None else "N/A",
    help="Tổng sai số tuyệt đối / tổng nhu cầu thực tế trong bộ lọc.",
)
metric_columns[2].metric(
    "Tỷ lệ hết hàng",
    f"{stockout_rate:,.2f}%",
    help="Số bản ghi SKU-cửa hàng-ngày có stockout / tổng số bản ghi "
    "SKU-cửa hàng-ngày.",
    delta=f"{total_stockouts:,} / {total_records:,} SKU-ngày",
    delta_color="off",
)

daily = (
    inventory_daily.groupby("date", as_index=False)[
        ["record_count", "stockout_count", "lost_sales"]
    ]
    .sum()
    .sort_values("date")
)
daily["stockout_rate"] = daily["stockout_count"] / daily["record_count"] * 100
daily["week"] = daily["date"].dt.to_period("W").dt.start_time
weekly = (
    daily.groupby("week", as_index=False)[["record_count", "stockout_count"]]
    .sum()
    .sort_values("week")
)
weekly["stockout_rate"] = weekly["stockout_count"] / weekly["record_count"] * 100

category_summary = (
    inventory_daily.groupby("cat_id", as_index=False)[
        ["record_count", "stockout_count", "lost_sales"]
    ]
    .sum()
    .sort_values(["stockout_count", "cat_id"], ascending=[False, True])
)
category_summary["stockout_rate"] = (
    category_summary["stockout_count"] / category_summary["record_count"] * 100
)

st.subheader("Xu hướng vận hành")
chart_columns = st.columns(2)
chart_columns[0].caption("Tỷ lệ hết hàng theo tuần")
chart_columns[0].line_chart(
    weekly.set_index("week")[["stockout_rate"]], y_label="Tỷ lệ (%)"
)
chart_columns[1].caption("Số SKU-ngày hết hàng theo danh mục")
chart_columns[1].bar_chart(
    category_summary.head(10).set_index("cat_id")[["stockout_count"]],
    y_label="Số SKU-ngày",
)

if not forecast_daily.empty:
    st.caption("Nhu cầu thực tế và baseline dự báo Lag 7 theo ngày")
    st.line_chart(
        forecast_daily.set_index("date")[["actual_demand", "predicted_demand"]],
        y_label="Số lượng",
    )

st.subheader("Nhận xét từ dữ liệu đã lọc")
st.markdown(
    f"1. Trong khoảng **{start_date:%d/%m/%Y}–{end_date:%d/%m/%Y}**, "
    f"ghi nhận **{total_stockouts:,}/{total_records:,} SKU-ngày** hết hàng "
    f"({stockout_rate:.2f}%), tương ứng **{total_lost_sales:,.0f}** đơn vị "
    "nhu cầu không được đáp ứng."
)

if total_stockouts:
    top_category = category_summary.iloc[0]
    st.markdown(
        f"2. Danh mục có nhiều SKU-ngày hết hàng nhất là "
        f"**{top_category['cat_id']}** với "
        f"**{int(top_category['stockout_count']):,}** SKU-ngày "
        f"({top_category['stockout_rate']:.2f}% trên "
        f"{int(top_category['record_count']):,} bản ghi của danh mục)."
    )
else:
    st.markdown("2. Không ghi nhận SKU-ngày hết hàng trong bộ lọc hiện tại.")

if not weekly.empty:
    peak_week = weekly.sort_values(
        ["stockout_rate", "week"], ascending=[False, True]
    ).iloc[0]
    st.markdown(
        f"3. Tuần bắt đầu **{peak_week['week']:%d/%m/%Y}** có tỷ lệ hết hàng "
        f"cao nhất trong khoảng đã chọn (**{peak_week['stockout_rate']:.2f}%**)."
    )
else:
    st.markdown("3. Chưa có dữ liệu theo tuần để so sánh trong bộ lọc hiện tại.")

if mae is not None and wape is not None:
    st.markdown(
        f"4. Baseline **Lag 7** đạt **MAE {mae:,.2f}** và **WAPE {wape:.2f}%** "
        f"trên các ngày có đủ giá trị dự báo."
    )
else:
    st.markdown(
        "4. Chưa đủ dữ liệu Lag 7 trong khoảng đã chọn để tính MAE và WAPE."
    )
