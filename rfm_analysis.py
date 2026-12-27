
import pandas as pd


def analyze_rfm(df):

    # Kiểm tra dữ liệu đầu vào
    required_columns = [
        "customer_id",
        "order_id",
        "order_date",
        "total_amount"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Thieu cot du lieu: {col}")

    data = df.copy()

    data["order_date"] = pd.to_datetime(
        data["order_date"],
        errors="coerce"
    )

    data["total_amount"] = pd.to_numeric(
        data["total_amount"],
        errors="coerce"
    )

    data = data.dropna(
        subset=required_columns
    )

    if data.empty:
        return pd.DataFrame()

    # Ngày phân tích: ngày lớn nhất trong dữ liệu + 1 ngày
    snapshot_date = (
        data["order_date"].max()
        + pd.Timedelta(days=1)
    )

    # Tính toán RFM
    rfm = data.groupby(
        "customer_id"
    ).agg(
        Recency=(
            "order_date",
            lambda x: (snapshot_date - x.max()).days
        ),

        Frequency=(
            "order_id",
            "nunique"
        ),

        Monetary=(
            "total_amount",
            "sum"
        )
    ).reset_index()

    # Chấm điểm từ 1 đến 5
    # Recency thấp là tốt
    rfm["R_Score"] = pd.qcut(
        rfm["Recency"].rank(
            method="first",
            ascending=False
        ),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    # Frequency cao là tốt
    rfm["F_Score"] = pd.qcut(
        rfm["Frequency"].rank(
            method="first"
        ),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    # Monetary cao là tốt
    rfm["M_Score"] = pd.qcut(
        rfm["Monetary"].rank(
            method="first"
        ),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    # Điểm RFM tổng hợp
    rfm["RFM_Score"] = (
        rfm["R_Score"].astype(str)
        + rfm["F_Score"].astype(str)
        + rfm["M_Score"].astype(str)
    )

    # Phân nhóm khách hàng
    def classify_customer(row):

        r = row["R_Score"]
        f = row["F_Score"]
        m = row["M_Score"]

        if r >= 4 and f >= 4 and m >= 4:
            return "Khách hàng VIP"

        elif r >= 3 and f >= 4:
            return "Khách hàng trung thành"

        elif r >= 4 and f >= 2:
            return "Khách hàng tiềm năng"

        elif r <= 2 and f >= 3:
            return "Có nguy cơ rời bỏ"

        else:
            return "Khách hàng cần quan tâm"

    rfm["Segment"] = rfm.apply(
        classify_customer,
        axis=1
    )

    return rfm


if __name__ == "__main__":

    print("RFM Analysis module ready!")
