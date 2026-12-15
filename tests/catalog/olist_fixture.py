"""Tiny synthetic Olist-shaped CSVs (invented values, FK-consistent) for tests."""

from __future__ import annotations

from pathlib import Path

FILES: dict[str, str] = {
    "olist_customers_dataset.csv": (
        "customer_id,customer_unique_id,customer_zip_code_prefix,customer_city,customer_state\n"
        "c1,u1,01037,sao paulo,SP\n"
        "c2,u2,20000,rio,RJ\n"
    ),
    "olist_sellers_dataset.csv": (
        "seller_id,seller_zip_code_prefix,seller_city,seller_state\ns1,13023,campinas,SP\n"
    ),
    "olist_geolocation_dataset.csv": (
        "geolocation_zip_code_prefix,geolocation_lat,geolocation_lng,geolocation_city,"
        "geolocation_state\n"
        "01037,-23.5,-46.6,sao paulo,SP\n"
        "01037,-23.6,-46.7,sao paulo,SP\n"
    ),
    "product_category_name_translation.csv": (
        "product_category_name,product_category_name_english\nbeleza,beauty\n"
    ),
    "olist_products_dataset.csv": (
        "product_id,product_category_name,product_name_lenght,product_description_lenght,"
        "product_photos_qty,product_weight_g,product_length_cm,product_height_cm,"
        "product_width_cm\n"
        "p1,beleza,40,200,2,500,20,10,15\n"
        "p2,,,,,,,,\n"
    ),
    "olist_orders_dataset.csv": (
        "order_id,customer_id,order_status,order_purchase_timestamp,order_approved_at,"
        "order_delivered_carrier_date,order_delivered_customer_date,"
        "order_estimated_delivery_date\n"
        "o1,c1,delivered,2017-10-02 10:56:33,2017-10-02 11:07:15,2017-10-04 19:55:00,"
        "2017-10-10 21:25:13,2017-10-18 00:00:00\n"
        "o2,c2,canceled,2018-01-05 08:00:00,,,,2018-02-01 00:00:00\n"
    ),
    "olist_order_items_dataset.csv": (
        "order_id,order_item_id,product_id,seller_id,shipping_limit_date,price,freight_value\n"
        "o1,1,p1,s1,2017-10-06 11:07:15,29.99,8.72\n"
        "o1,2,p2,s1,2017-10-06 11:07:15,10.50,8.72\n"
    ),
    "olist_order_payments_dataset.csv": (
        "order_id,payment_sequential,payment_type,payment_installments,payment_value\n"
        "o1,1,credit_card,2,58.93\n"
    ),
    # review_id repeats and the comment holds a quoted newline: row count != line count.
    "olist_order_reviews_dataset.csv": (
        "review_id,order_id,review_score,review_comment_title,review_comment_message,"
        "review_creation_date,review_answer_timestamp\n"
        'r1,o1,5,,"great\nproduct",2017-10-11 00:00:00,2017-10-12 03:43:48\n'
        "r1,o2,1,,,2018-01-06 00:00:00,2018-01-07 00:00:00\n"
    ),
}

# Records per table in the fixture above (reviews: 2 records over 4 physical lines).
EXPECTED_COUNTS: dict[str, int] = {
    "customers": 2,
    "sellers": 1,
    "geolocation": 2,
    "product_category_translation": 1,
    "products": 2,
    "orders": 2,
    "order_items": 2,
    "order_payments": 1,
    "order_reviews": 2,
}


def write_fixture(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in FILES.items():
        (directory / name).write_text(text, encoding="utf-8")
    return directory
