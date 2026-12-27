
import random
from datetime import datetime, timedelta

from database import connect_database


products = [
    ("Laptop", "Điện tử", 18000000),
    ("Điện thoại", "Điện tử", 12000000),
    ("Tai nghe", "Phụ kiện", 850000),
    ("Áo thun", "Thời trang", 250000),
    ("Giày", "Thời trang", 1200000),
    ("Bàn", "Nội thất", 2200000),
    ("Ghế", "Nội thất", 1500000),
    ("Nồi chiên", "Gia dụng", 1900000),
    ("Máy xay", "Gia dụng", 900000),
    ("Đồng hồ", "Phụ kiện", 2700000)
]

regions = [
    "Miền Bắc",
    "Miền Trung",
    "Miền Nam",
    "Tây Nguyên"
]

payments = [
    "Tiền mặt",
    "Chuyển khoản",
    "Thẻ ngân hàng",
    "Ví điện tử"
]


def generate_sales(target_total=1_000_000, batch_size=5000):

    collection = connect_database()

    current_count = collection.count_documents({})

    print("Số dữ liệu hiện tại:", current_count)

    if current_count >= target_total:
        print("Đã đạt số lượng dữ liệu yêu cầu!")
        return

    # Tìm mã đơn hàng lớn nhất đã tồn tại
    last_record = collection.find_one(
        {"order_id": {"$regex": "^DH[0-9]+$"}},
        {"order_id": 1},
        sort=[("order_id", -1)]
    )

    if last_record:
        start_id = int(last_record["order_id"][2:]) + 1
    else:
        start_id = 1

    remaining = target_total - current_count

    rng = random.Random(42)

    start_date = datetime(2023, 1, 1)

    batch = []
    generated = 0

    while generated < remaining:

        product, category, price = rng.choice(products)

        quantity = rng.randint(1, 5)

        discount = rng.choice([
            0, 0.05, 0.10, 0.15
        ])

        order_date = start_date + timedelta(
            days=rng.randint(0, 1095)
        )

        record = {
            "order_id": f"DH{start_id:07d}",
            "order_date": order_date,
            "customer_id": f"KH{rng.randint(1, 2500):05d}",
            "product": product,
            "category": category,
            "quantity": quantity,
            "unit_price": price,
            "discount": discount,
            "total_amount": round(
                quantity * price * (1 - discount), 2
            ),
            "region": rng.choice(regions),
            "payment_method": rng.choice(payments)
        }

        batch.append(record)

        start_id += 1
        generated += 1

        if len(batch) >= batch_size:

            collection.insert_many(batch)

            print(
                f"Đã tạo {generated:,}/{remaining:,} bản ghi mới"
            )

            batch = []

    if batch:
        collection.insert_many(batch)

    final_count = collection.count_documents({})

    print("\n========== HOÀN THÀNH ==========")
    print("Dữ liệu ban đầu:", current_count)
    print("Dữ liệu mới tạo:", generated)
    print("Tổng dữ liệu hiện tại:", final_count)
    print("================================")


if __name__ == "__main__":

    
    generate_sales(target_total=1_000_000)
