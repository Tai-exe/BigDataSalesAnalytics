
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    sum as spark_sum,
    count,
    avg,
    desc,
    date_format
)
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType,
    TimestampType
)

from database import connect_database
from datetime import datetime


# ==========================================
# 1. CHUẨN HÓA DỮ LIỆU MONGODB
# ==========================================

def to_float(value):
    if value is None:
        return None

    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def to_int(value):
    if value is None:
        return None

    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def to_datetime(value):
    if value is None:
        return None

    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value

    try:
        result = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
        return result.replace(tzinfo=None) if result.tzinfo else result
    except (ValueError, TypeError):
        return None


def normalize_record(record):
    return {
        "order_id": str(record.get("order_id") or ""),
        "order_date": to_datetime(record.get("order_date")),
        "customer_id": str(record.get("customer_id") or ""),
        "product": str(record.get("product") or ""),
        "category": str(record.get("category") or ""),
        "quantity": to_int(record.get("quantity")),
        "unit_price": to_float(record.get("unit_price")),
        "discount": to_float(record.get("discount")),
        "total_amount": to_float(record.get("total_amount")),
        "region": str(record.get("region") or ""),
        "payment_method": str(record.get("payment_method") or "")
    }


# ==========================================
# 2. SCHEMA CHO SPARK
# ==========================================

schema = StructType([
    StructField("order_id", StringType(), True),
    StructField("order_date", TimestampType(), True),
    StructField("customer_id", StringType(), True),
    StructField("product", StringType(), True),
    StructField("category", StringType(), True),
    StructField("quantity", IntegerType(), True),
    StructField("unit_price", DoubleType(), True),
    StructField("discount", DoubleType(), True),
    StructField("total_amount", DoubleType(), True),
    StructField("region", StringType(), True),
    StructField("payment_method", StringType(), True)
])


# ==========================================
# 3. CHẠY PHÂN TÍCH BIG DATA
# ==========================================

def run_spark_analysis():

    print("\n========== BIG DATA SPARK ==========")

    spark = (
        SparkSession.builder
        .appName("BigDataSalesAnalytics")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        # ==================================
        # 4. KẾT NỐI VÀ ĐỌC MONGODB
        # ==================================

        print("\n========== KẾT NỐI MONGODB ==========")

        # QUAN TRỌNG:
        # connect_database() trả về collection sales,
        # không phải database.

        collection = connect_database()

        cursor = collection.find(
            {},
            {"_id": 0}
        ).batch_size(5000)

        records = list(cursor)

        print("Tổng bản ghi đọc được:", len(records))

        if not records:
            print("Không có dữ liệu trong MongoDB!")
            return

        # ==================================
        # 5. CHUẨN HÓA DỮ LIỆU
        # ==================================

        print("\n========== CHUẨN HÓA DỮ LIỆU ==========")

        normalized_records = [
            normalize_record(record)
            for record in records
        ]

        df = spark.createDataFrame(
            normalized_records,
            schema=schema
        )

        print("Tổng số bản ghi:", df.count())

        print("\nCẤU TRÚC DỮ LIỆU:")

        df.printSchema()

        # ==================================
        # 6. LÀM SẠCH DỮ LIỆU
        # ==================================

        print("\n========== LÀM SẠCH DỮ LIỆU ==========")

        initial_count = df.count()

        # Loại bỏ bản ghi trùng theo đơn hàng và sản phẩm
        clean_df = df.dropDuplicates(
            ["order_id", "product"]
        )

        after_duplicate = clean_df.count()

        # Loại bỏ dữ liệu thiếu
        clean_df = clean_df.dropna(
            subset=[
                "order_id",
                "order_date",
                "product",
                "quantity",
                "unit_price",
                "total_amount"
            ]
        )

        # Loại bỏ dữ liệu không hợp lệ
        clean_df = clean_df.filter(
            (col("order_id") != "") &
            (col("product") != "") &
            (col("quantity") > 0) &
            (col("unit_price") >= 0) &
            (col("total_amount") >= 0)
        ).cache()

        final_count = clean_df.count()

        print("Dữ liệu ban đầu:", initial_count)
        print("Sau khi loại trùng:", after_duplicate)
        print("Sau khi làm sạch:", final_count)
        print("Số bản ghi bị loại:", initial_count - final_count)

        if final_count == 0:
            print("Không còn dữ liệu hợp lệ để phân tích!")
            return

        # ==================================
        # 7. THỐNG KÊ DOANH THU
        # ==================================

        print("\n========== THỐNG KÊ DOANH THU ==========")

        revenue = clean_df.agg(
            spark_sum("total_amount").alias("total_revenue"),
            avg("total_amount").alias("average_revenue"),
            count("*").alias("total_records")
        )

        revenue.show(truncate=False)

        # ==================================
        # 8. DOANH THU THEO THÁNG
        # ==================================

        print("\n========== DOANH THU THEO THÁNG ==========")

        monthly_revenue = (
            clean_df
            .withColumn(
                "month",
                date_format(col("order_date"), "yyyy-MM")
            )
            .groupBy("month")
            .agg(
                spark_sum("total_amount").alias("revenue"),
                count("*").alias("total_orders")
            )
            .orderBy("month")
        )

        monthly_revenue.show(100, truncate=False)

        # ==================================
        # 9. DOANH THU THEO KHU VỰC
        # ==================================

        print("\n========== DOANH THU THEO KHU VỰC ==========")

        regional_revenue = (
            clean_df
            .groupBy("region")
            .agg(
                spark_sum("total_amount").alias("revenue"),
                count("*").alias("total_orders"),
                avg("total_amount").alias("average_order")
            )
            .orderBy(desc("revenue"))
        )

        regional_revenue.show(truncate=False)

        # ==================================
        # 10. PHÂN TÍCH DANH MỤC
        # ==================================

        print("\n========== DOANH THU THEO DANH MỤC ==========")

        category_analysis = (
            clean_df
            .groupBy("category")
            .agg(
                spark_sum("total_amount").alias("revenue"),
                spark_sum("quantity").alias("total_quantity")
            )
            .orderBy(desc("revenue"))
        )

        category_analysis.show(truncate=False)

        # ==================================
        # 11. TOP 10 SẢN PHẨM BÁN CHẠY
        # ==================================

        print("\n========== TOP 10 SẢN PHẨM BÁN CHẠY ==========")

        products = (
            clean_df
            .groupBy("product")
            .agg(
                spark_sum("quantity").alias("total_sold"),
                spark_sum("total_amount").alias("revenue")
            )
            .orderBy(desc("total_sold"))
        )

        products.show(10, truncate=False)

        # ==================================
        # 12. PHÂN TÍCH PHƯƠNG THỨC THANH TOÁN
        # ==================================

        print("\n========== PHƯƠNG THỨC THANH TOÁN ==========")

        payment_analysis = (
            clean_df
            .groupBy("payment_method")
            .agg(
                count("*").alias("total_transactions"),
                spark_sum("total_amount").alias("revenue")
            )
            .orderBy(desc("total_transactions"))
        )

        payment_analysis.show(truncate=False)

        # ==================================
        # 13. KẾT QUẢ
        # ==================================

        print("\n========== HOÀN THÀNH SPARK ==========")

        print("Tổng dữ liệu ban đầu:", initial_count)
        print("Tổng dữ liệu sau làm sạch:", final_count)
        print("Tổng dữ liệu bị loại:", initial_count - final_count)

        clean_df.unpersist()

    except Exception as e:

        print("\nLỖI SPARK:", str(e))
        raise

    finally:

        spark.stop()
        print("\nĐã đóng SparkSession!")


# ==========================================
# 14. MAIN
# ==========================================

if __name__ == "__main__":
    run_spark_analysis()
