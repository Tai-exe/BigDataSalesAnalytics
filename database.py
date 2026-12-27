
from pymongo import MongoClient
from pymongo.errors import PyMongoError
import streamlit as st


# ==========================================
# 1. CẤU HÌNH MONGODB
# ==========================================

MONGO_URI = "mongodb://localhost:27017"

DATABASE_NAME = "big_data_sales"
COLLECTION_NAME = "sales"


# ==========================================
# 2. CACHE KẾT NỐI MONGODB
# ==========================================

@st.cache_resource
def get_mongo_client():

    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=5000,
        maxPoolSize=50,
        minPoolSize=5,
        connectTimeoutMS=5000,
        socketTimeoutMS=30000
    )

    # Kiểm tra kết nối
    client.admin.command("ping")

    return client


# ==========================================
# 3. KẾT NỐI COLLECTION
# ==========================================

def connect_database():

    try:
        client = get_mongo_client()

        db = client[DATABASE_NAME]

        collection = db[COLLECTION_NAME]

        return collection

    except PyMongoError as e:

        raise ConnectionError(
            f"Không thể kết nối MongoDB: {e}"
        )


# ==========================================
# 4. KIỂM TRA KẾT NỐI
# ==========================================

def check_database():

    collection = connect_database()

    return {
        "database": DATABASE_NAME,
        "collection": COLLECTION_NAME,
        "total_records": collection.count_documents({})
    }
