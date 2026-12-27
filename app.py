import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from database import connect_database
from datetime import datetime


# ==========================================
# 1. CẤU HÌNH GIAO DIỆN
# ==========================================

st.set_page_config(
    page_title="Big Data Sales Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CẤU HÌNH MÀU SẮC
# ==========================================

st.markdown("""
<style>
    .main-title {
        font-size: 32px;
        font-weight: bold;
        color: #1f2937;
    }

    .section-title {
        font-size: 25px;
        font-weight: bold;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e5e7eb;
    }

    .stButton button {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. ĐỌC DỮ LIỆU MONGODB
# ==========================================

@st.cache_data(
    ttl=600,
    show_spinner="Đang tải dữ liệu từ MongoDB..."
)
def load_sales_data():

    collection = connect_database()

    records = collection.find(
        {},
        {
            "_id": 0,
            "order_id": 1,
            "order_date": 1,
            "customer_id": 1,
            "product": 1,
            "category": 1,
            "quantity": 1,
            "unit_price": 1,
            "discount": 1,
            "total_amount": 1,
            "region": 1,
            "payment_method": 1
        },
        batch_size=10000
    )

    df = pd.DataFrame.from_records(records)

    return df


# ==========================================
# 4. LÀM SẠCH DỮ LIỆU
# ==========================================

def clean_data(df):

    df = df.copy()

    original_count = len(df)

    required_columns = [
        "order_id",
        "order_date",
        "customer_id",
        "product",
        "category",
        "quantity",
        "unit_price",
        "total_amount",
        "region",
        "payment_method"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Thiếu cột dữ liệu: {missing_columns}"
        )

    # Chuyển đổi kiểu ngày tháng

    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="coerce"
    )

    # Chuyển đổi kiểu số

    numeric_columns = [
        "quantity",
        "unit_price",
        "discount",
        "total_amount"
    ]

    for column in numeric_columns:

        if column not in df.columns:
            df[column] = 0

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Xóa dữ liệu thiếu

    df = df.dropna(
        subset=[
            "order_id",
            "order_date",
            "product",
            "quantity",
            "unit_price",
            "total_amount"
        ]
    )

    # Xóa dữ liệu trùng

    df = df.drop_duplicates(
        subset=["order_id", "product"]
    )

    # Loại bỏ dữ liệu không hợp lệ

    df = df[
        (df["quantity"] > 0) &
        (df["unit_price"] >= 0) &
        (df["total_amount"] >= 0)
    ]

    # Chuẩn hóa dữ liệu văn bản

    text_columns = [
        "customer_id",
        "product",
        "category",
        "region",
        "payment_method"
    ]

    for column in text_columns:

        df[column] = (
            df[column]
            .fillna("Không xác định")
            .astype(str)
            .str.strip()
        )

    removed_count = original_count - len(df)

    return df, original_count, removed_count


# ==========================================
# 5. CACHE DỮ LIỆU ĐÃ LÀM SẠCH
# ==========================================

@st.cache_data(ttl=600)
def get_clean_data():

    raw_df = load_sales_data()

    return clean_data(raw_df)


# ==========================================
# 6. CACHE THỐNG KÊ
# ==========================================

@st.cache_data(ttl=600)
def calculate_statistics(df):

    df = df.copy()

    # Doanh thu theo tháng

    monthly = (
        df.assign(
            month=df["order_date"].dt.to_period("M").astype(str)
        )
        .groupby("month", as_index=False)
        .agg(
            revenue=("total_amount", "sum"),
            total_orders=("order_id", "nunique")
        )
        .sort_values("month")
    )

    # Doanh thu theo khu vực

    regional = (
        df.groupby("region", as_index=False)
        .agg(
            revenue=("total_amount", "sum"),
            total_orders=("order_id", "nunique")
        )
        .sort_values("revenue", ascending=False)
    )

    # Doanh thu theo danh mục

    category = (
        df.groupby("category", as_index=False)
        .agg(
            revenue=("total_amount", "sum"),
            quantity=("quantity", "sum")
        )
        .sort_values("revenue", ascending=False)
    )

    # Top sản phẩm

    products = (
        df.groupby("product", as_index=False)
        .agg(
            total_sold=("quantity", "sum"),
            revenue=("total_amount", "sum")
        )
        .sort_values("total_sold", ascending=False)
        .head(10)
    )

    # Phương thức thanh toán

    payment = (
        df.groupby("payment_method", as_index=False)
        .agg(
            revenue=("total_amount", "sum"),
            transactions=("order_id", "nunique")
        )
    )

    return monthly, regional, category, products, payment


# ==========================================
# 7. PHÂN TÍCH KHÁCH HÀNG RFM
# ==========================================

@st.cache_data(ttl=600)
def calculate_rfm(df):

    df = df.copy()

    reference_date = (
        df["order_date"].max() +
        pd.Timedelta(days=1)
    )

    rfm = (
        df.groupby("customer_id")
        .agg(
            Recency=(
                "order_date",
                lambda x: (reference_date - x.max()).days
            ),
            Frequency=("order_id", "nunique"),
            Monetary=("total_amount", "sum")
        )
        .reset_index()
    )

    # Chấm điểm RFM

    rfm["R_Score"] = pd.qcut(
        rfm["Recency"].rank(method="first"),
        5,
        labels=[5, 4, 3, 2, 1]
    ).astype(int)

    rfm["F_Score"] = pd.qcut(
        rfm["Frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["M_Score"] = pd.qcut(
        rfm["Monetary"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["RFM_Score"] = (
        rfm["R_Score"].astype(str) +
        rfm["F_Score"].astype(str) +
        rfm["M_Score"].astype(str)
    )

    def segment_customer(row):

        if row["R_Score"] >= 4 and row["F_Score"] >= 4:
            return "Khách hàng trung thành"

        elif row["R_Score"] >= 4 and row["M_Score"] >= 4:
            return "Khách hàng giá trị cao"

        elif row["R_Score"] >= 4:
            return "Khách hàng mới"

        elif row["R_Score"] <= 2 and row["F_Score"] >= 4:
            return "Khách hàng có nguy cơ rời bỏ"

        else:
            return "Khách hàng tiềm năng"

    rfm["Segment"] = rfm.apply(
        segment_customer,
        axis=1
    )

    return rfm


# ==========================================
# 8. ĐỊNH DẠNG TIỀN
# ==========================================

def format_money(value):

    return f"{value:,.0f} VNĐ"


# ==========================================
# 9. TẢI DỮ LIỆU
# ==========================================

st.markdown(
    '<p class="main-title">📊 BIG DATA SALES ANALYTICS</p>',
    unsafe_allow_html=True
)

st.write(
    "Hệ thống phân tích dữ liệu bán hàng "
    "và dự đoán doanh thu bằng Machine Learning."
)

try:

    df, original_count, removed_count = get_clean_data()

    if df.empty:
        st.warning("Không có dữ liệu hợp lệ để phân tích.")
        st.stop()

except Exception as e:

    st.error(f"Lỗi tải dữ liệu: {e}")
    st.stop()


# ==========================================
# 10. BỘ LỌC DỮ LIỆU
# ==========================================

st.sidebar.title("🔎 BỘ LỌC DỮ LIỆU")

regions = sorted(
    df["region"].dropna().unique().tolist()
)

categories = sorted(
    df["category"].dropna().unique().tolist()
)

selected_regions = st.sidebar.multiselect(
    "Chọn khu vực",
    regions,
    default=regions
)

selected_categories = st.sidebar.multiselect(
    "Chọn danh mục",
    categories,
    default=categories
)

# Lọc theo ngày

min_date = df["order_date"].min().date()
max_date = df["order_date"].max().date()

date_range = st.sidebar.date_input(
    "Chọn khoảng thời gian",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Áp dụng bộ lọc

filtered_df = df[
    df["region"].isin(selected_regions) &
    df["category"].isin(selected_categories)
].copy()

if isinstance(date_range, tuple) and len(date_range) == 2:

    start_date, end_date = date_range

    filtered_df = filtered_df[
        (filtered_df["order_date"].dt.date >= start_date) &
        (filtered_df["order_date"].dt.date <= end_date)
    ]

if filtered_df.empty:

    st.warning("Không có dữ liệu phù hợp với bộ lọc.")

    st.stop()


# ==========================================
# 11. TÍNH TOÁN THỐNG KÊ
# ==========================================

monthly, regional, category, products, payment = (
    calculate_statistics(filtered_df)
)

total_revenue = filtered_df["total_amount"].sum()

total_orders = filtered_df["order_id"].nunique()

total_customers = filtered_df["customer_id"].nunique()

average_order = (
    total_revenue / total_orders
    if total_orders > 0 else 0
)


# ==========================================
# 12. TỔNG QUAN KINH DOANH
# ==========================================

st.markdown(
    '<p class="section-title">📈 TỔNG QUAN KINH DOANH</p>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Tổng doanh thu",
    format_money(total_revenue)
)

c2.metric(
    "Tổng đơn hàng",
    f"{total_orders:,}"
)

c3.metric(
    "Khách hàng",
    f"{total_customers:,}"
)

c4.metric(
    "Giá trị đơn hàng TB",
    format_money(average_order)
)


# ==========================================
# 13. DOANH THU THEO THÁNG
# ==========================================

st.markdown(
    '<p class="section-title">📅 PHÂN TÍCH DOANH THU THEO THỜI GIAN</p>',
    unsafe_allow_html=True
)

fig_monthly = px.line(
    monthly,
    x="month",
    y="revenue",
    markers=True,
    title="Doanh thu theo tháng",
    labels={
        "month": "Tháng",
        "revenue": "Doanh thu (VNĐ)"
    }
)

fig_monthly.update_layout(
    hovermode="x unified",
    xaxis_title="Thời gian",
    yaxis_title="Doanh thu (VNĐ)"
)

st.plotly_chart(
    fig_monthly,
    use_container_width=True
)


# ==========================================
# 14. PHÂN TÍCH SẢN PHẨM
# ==========================================

st.markdown(
    '<p class="section-title">🛒 PHÂN TÍCH SẢN PHẨM</p>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    fig_products = px.bar(
        products.sort_values("total_sold"),
        x="total_sold",
        y="product",
        orientation="h",
        title="Top 10 sản phẩm bán chạy",
        labels={
            "total_sold": "Số lượng bán",
            "product": "Sản phẩm"
        }
    )

    st.plotly_chart(
        fig_products,
        use_container_width=True
    )

with col2:

    fig_category = px.pie(
        category,
        names="category",
        values="revenue",
        hole=0.4,
        title="Tỷ trọng doanh thu theo danh mục"
    )

    st.plotly_chart(
        fig_category,
        use_container_width=True
    )


# ==========================================
# 15. PHÂN TÍCH KHU VỰC
# ==========================================

st.markdown(
    '<p class="section-title">🌍 PHÂN TÍCH KHU VỰC</p>',
    unsafe_allow_html=True
)

fig_region = px.bar(
    regional,
    x="region",
    y="revenue",
    color="region",
    text_auto=".3s",
    title="Doanh thu theo khu vực",
    labels={
        "region": "Khu vực",
        "revenue": "Doanh thu (VNĐ)"
    }
)

st.plotly_chart(
    fig_region,
    use_container_width=True
)


# ==========================================
# 16. PHÂN TÍCH THANH TOÁN
# ==========================================

st.markdown(
    '<p class="section-title">💳 PHÂN TÍCH THANH TOÁN</p>',
    unsafe_allow_html=True
)

fig_payment = px.pie(
    payment,
    names="payment_method",
    values="revenue",
    hole=0.4,
    title="Doanh thu theo phương thức thanh toán"
)

st.plotly_chart(
    fig_payment,
    use_container_width=True
)


# ==========================================
# 17. PHÂN TÍCH KHÁCH HÀNG RFM
# ==========================================

st.markdown(
    '<p class="section-title">👥 PHÂN TÍCH KHÁCH HÀNG RFM</p>',
    unsafe_allow_html=True
)

try:

    rfm = calculate_rfm(filtered_df)

    rfm_summary = (
        rfm.groupby("Segment")
        .size()
        .reset_index(name="total_customers")
    )

    col1, col2 = st.columns(2)

    with col1:

        fig_rfm = px.pie(
            rfm_summary,
            names="Segment",
            values="total_customers",
            hole=0.4,
            title="Phân khúc khách hàng"
        )

        st.plotly_chart(
            fig_rfm,
            use_container_width=True
        )

    with col2:

        fig_rfm_bar = px.bar(
            rfm_summary,
            x="Segment",
            y="total_customers",
            title="Số lượng khách hàng theo phân khúc",
            labels={
                "Segment": "Phân khúc",
                "total_customers": "Số khách hàng"
            }
        )

        st.plotly_chart(
            fig_rfm_bar,
            use_container_width=True
        )

    st.subheader("Chi tiết RFM")

    st.dataframe(
        rfm,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Tải dữ liệu RFM CSV",
        data=rfm.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="rfm_analysis.csv",
        mime="text/csv"
    )

except Exception as e:

    st.warning(f"Không thể phân tích RFM: {e}")


# ==========================================
# 18. KIỂM TRA CHẤT LƯỢNG DỮ LIỆU
# ==========================================

st.markdown(
    '<p class="section-title">🧹 KIỂM TRA CHẤT LƯỢNG DỮ LIỆU</p>',
    unsafe_allow_html=True
)

quality1, quality2, quality3 = st.columns(3)

quality1.metric(
    "Dữ liệu ban đầu",
    f"{original_count:,}"
)

quality2.metric(
    "Dữ liệu sau làm sạch",
    f"{len(df):,}"
)

quality3.metric(
    "Bản ghi bị loại",
    f"{removed_count:,}"
)

st.write("Kiểm tra dữ liệu thiếu:")

missing_data = (
    df.isnull()
    .sum()
    .reset_index()
)

missing_data.columns = [
    "Tên cột",
    "Số dữ liệu thiếu"
]

st.dataframe(
    missing_data,
    use_container_width=True,
    hide_index=True
)

st.write("Kiểm tra dữ liệu trùng lặp:")

duplicate_count = df.duplicated(
    subset=["order_id", "product"]
).sum()

st.metric(
    "Số bản ghi trùng còn lại",
    f"{duplicate_count:,}"
)


# ==========================================
# 19. XEM DỮ LIỆU
# ==========================================

st.markdown(
    '<p class="section-title">📋 DỮ LIỆU BÁN HÀNG</p>',
    unsafe_allow_html=True
)

st.dataframe(
    filtered_df.head(1000),
    use_container_width=True,
    hide_index=True
)

st.caption(
    f"Đang hiển thị tối đa 1.000 / {len(filtered_df):,} bản ghi."
)

st.download_button(
    "📥 Xuất dữ liệu CSV",
    data=filtered_df.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="sales_data.csv",
    mime="text/csv"
)


# ==========================================
# 20. DỰ ĐOÁN DOANH THU MACHINE LEARNING
# ==========================================

st.markdown(
    '<p class="section-title">🤖 DỰ ĐOÁN DOANH THU BẰNG MACHINE LEARNING</p>',
    unsafe_allow_html=True
)

st.write(
    "Sử dụng thuật toán Linear Regression "
    "để dự đoán doanh thu trong các tháng tiếp theo."
)

forecast_months = st.selectbox(
    "Chọn số tháng muốn dự đoán",
    [3, 6, 9, 12],
    index=0
)

if st.button(
    "🚀 BẮT ĐẦU DỰ ĐOÁN DOANH THU",
    type="primary"
):
    try:
        # Reload module de Streamlit nap dung prediction.py moi nhat.
        import importlib
        import prediction as prediction_module

        importlib.reload(prediction_module)

        with st.spinner("Đang huấn luyện mô hình và dự đoán..."):
            prediction_result = prediction_module.predict_revenue(
                filtered_df[["order_date", "total_amount"]],
                forecast_months=forecast_months
            )

        # Kiem tra ket qua truoc khi luu vao session_state.
        if not isinstance(prediction_result, dict):
            raise TypeError(
                "predict_revenue() không trả về dict. "
                f"Kiểu nhận được: {type(prediction_result).__name__}. "
                f"File đang được nạp: {prediction_module.__file__}"
            )

        required_keys = {"monthly_data", "forecast", "metrics"}
        missing_keys = required_keys.difference(prediction_result.keys())
        if missing_keys:
            raise KeyError(
                "Kết quả dự đoán thiếu khóa: " + ", ".join(sorted(missing_keys))
            )
        if not isinstance(prediction_result["metrics"], dict):
            raise TypeError("prediction_result['metrics'] phải là dict.")

        st.session_state["prediction_result"] = prediction_result
        st.success("Dự đoán doanh thu thành công!")

    except Exception as e:
        # Xoa ket qua khong hop le de khong loi khi hien thi dashboard.
        st.session_state.pop("prediction_result", None)
        st.error(f"Lỗi dự đoán: {e}")


# Chỉ hiển thị kết quả dự đoán hợp lệ.
if isinstance(st.session_state.get("prediction_result"), dict):
    result = st.session_state["prediction_result"]

    # Kiểm tra cấu trúc kết quả trước khi hiển thị.
    required_result_keys = {"monthly_data", "forecast", "metrics"}
    missing_result_keys = required_result_keys.difference(result.keys())

    if missing_result_keys:
        st.error(
            "Kết quả dự đoán không đầy đủ. Thiếu: "
            + ", ".join(sorted(missing_result_keys))
        )
    elif not isinstance(result["metrics"], dict):
        st.error("Dữ liệu đánh giá mô hình không hợp lệ.")
    else:
        metrics = result["metrics"]

        # Lấy tên mô hình do prediction.py trả về.
        # Không mặc định Linear Regression để tránh hiển thị sai thuật toán.
        model_name = (
            result.get("model_name")
            or result.get("best_model")
            or result.get("algorithm")
            or result.get("model")
            or "Mô hình dự báo"
        )

        st.subheader("📊 Đánh giá mô hình")
        st.caption(f"Thuật toán đang sử dụng: **{model_name}**")

        m1, m2, m3, m4 = st.columns(4)

        mae_value = metrics.get("MAE")
        mse_value = metrics.get("MSE")
        rmse_value = metrics.get("RMSE")
        r2_value = metrics.get("R2", metrics.get("R²"))

        m1.metric(
            "MAE",
            format_money(mae_value) if mae_value is not None else "N/A"
        )

        m2.metric(
            "MSE",
            f"{float(mse_value):,.0f}" if mse_value is not None else "N/A"
        )

        m3.metric(
            "RMSE",
            format_money(rmse_value) if rmse_value is not None else "N/A"
        )

        m4.metric(
            "R² Score",
            f"{float(r2_value):.4f}" if r2_value is not None else "N/A"
        )

        # Chuẩn bị dữ liệu thực tế và dữ liệu dự báo.
        actual = result["monthly_data"].copy()
        forecast = result["forecast"].copy()

        actual = actual.rename(
            columns={
                "month": "Thời gian",
                "actual_revenue": "Doanh thu"
            }
        )

        forecast = forecast.rename(
            columns={
                "month": "Thời gian",
                "predicted_revenue": "Doanh thu"
            }
        )

        # Kiểm tra các cột cần thiết.
        if not {"Thời gian", "Doanh thu"}.issubset(actual.columns):
            st.error("Dữ liệu doanh thu thực tế thiếu cột thời gian hoặc doanh thu.")
        elif not {"Thời gian", "Doanh thu"}.issubset(forecast.columns):
            st.error("Dữ liệu dự báo thiếu cột thời gian hoặc doanh thu.")
        else:
            actual["Thời gian"] = pd.to_datetime(
                actual["Thời gian"], errors="coerce"
            )
            forecast["Thời gian"] = pd.to_datetime(
                forecast["Thời gian"], errors="coerce"
            )

            actual["Doanh thu"] = pd.to_numeric(
                actual["Doanh thu"], errors="coerce"
            )
            forecast["Doanh thu"] = pd.to_numeric(
                forecast["Doanh thu"], errors="coerce"
            )

            actual = actual.dropna(subset=["Thời gian", "Doanh thu"])
            forecast = forecast.dropna(subset=["Thời gian", "Doanh thu"])

            actual["Loại"] = "Thực tế"
            forecast["Loại"] = "Dự đoán"

            chart_data = pd.concat(
                [
                    actual[["Thời gian", "Doanh thu", "Loại"]],
                    forecast[["Thời gian", "Doanh thu", "Loại"]]
                ],
                ignore_index=True
            ).sort_values("Thời gian")

            st.subheader("📈 Doanh thu thực tế và dự đoán")

            fig_forecast = px.line(
                chart_data,
                x="Thời gian",
                y="Doanh thu",
                color="Loại",
                markers=True,
                title="So sánh doanh thu thực tế và dự đoán",
                labels={
                    "Thời gian": "Thời gian",
                    "Doanh thu": "Doanh thu (VNĐ)",
                    "Loại": "Loại dữ liệu"
                }
            )

            fig_forecast.update_layout(
                hovermode="x unified",
                yaxis=dict(tickformat=",.0f", title="Doanh thu (VNĐ)"),
                xaxis_title="Thời gian"
            )
            fig_forecast.update_traces(
                hovertemplate="%{x|%m/%Y}<br>Doanh thu: %{y:,.0f} VNĐ<extra></extra>"
            )

            st.plotly_chart(
                fig_forecast,
                use_container_width=True
            )

            st.subheader("📋 Chi tiết doanh thu dự đoán")

            display_forecast = forecast[
                ["Thời gian", "Doanh thu"]
            ].copy()

            display_forecast["Thời gian"] = (
                display_forecast["Thời gian"].dt.strftime("%m/%Y")
            )
            display_forecast["Doanh thu"] = (
                display_forecast["Doanh thu"].map(format_money)
            )

            st.dataframe(
                display_forecast,
                use_container_width=True,
                hide_index=True
            )

            total_forecast = forecast["Doanh thu"].sum()

            st.metric(
                "Tổng doanh thu dự kiến",
                format_money(total_forecast)
            )

            st.info(
                f"Mô hình đang sử dụng: {model_name}. "
                "Kết quả dự báo được tính toán dựa trên dữ liệu lịch sử; "
                "đây là giá trị ước lượng và không đảm bảo doanh thu thực tế."
            )

        # Hiển thị bảng so sánh nếu prediction.py có trả về dữ liệu.
        # Khóa được hỗ trợ: model_comparison hoặc comparison.
        comparison_data = (
            result.get("model_comparison")
            if result.get("model_comparison") is not None
            else result.get("comparison")
        )

        if comparison_data is not None:
            st.subheader("🧪 So sánh các mô hình")

            if isinstance(comparison_data, pd.DataFrame):
                comparison_df = comparison_data.copy()
            elif isinstance(comparison_data, list):
                comparison_df = pd.DataFrame(comparison_data)
            elif isinstance(comparison_data, dict):
                # Hỗ trợ cả dict dạng {tên_mô_hình: {MAE: ..., RMSE: ...}}
                comparison_df = (
                    pd.DataFrame.from_dict(comparison_data, orient="index")
                    .reset_index()
                    .rename(columns={"index": "Mô hình"})
                )
            else:
                comparison_df = pd.DataFrame()

            if not comparison_df.empty:
                st.dataframe(
                    comparison_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.caption(
                    "prediction.py có trả về trường so sánh nhưng chưa có "
                    "dữ liệu ở định dạng bảng hợp lệ."
                )


# ==========================================
# 21. KẾT THÚC DASHBOARD
# ==========================================

st.divider()

st.caption(
    "BIG DATA SALES ANALYTICS | "
    "MongoDB • PySpark • Machine Learning • Streamlit"
)
