-- Typed schema for the Olist Brazilian e-commerce dataset (idempotent).
-- Column names match the CSV headers, including Olist's own typos
-- (product_name_lenght, product_description_lenght), so COPY can use the header as column list.
-- Deliberate gaps: no FK products -> product_category_translation (some categories are
-- untranslated in the source), none from customers/sellers to geolocation (zip prefixes are
-- not all present), and geolocation has no key (it is a many-rows-per-zip lookup).

CREATE SCHEMA IF NOT EXISTS olist;

CREATE TABLE IF NOT EXISTS olist.customers (
    customer_id              text PRIMARY KEY,
    customer_unique_id       text NOT NULL,
    customer_zip_code_prefix text NOT NULL,
    customer_city            text,
    customer_state           char(2)
);

CREATE TABLE IF NOT EXISTS olist.sellers (
    seller_id              text PRIMARY KEY,
    seller_zip_code_prefix text NOT NULL,
    seller_city            text,
    seller_state           char(2)
);

CREATE TABLE IF NOT EXISTS olist.geolocation (
    geolocation_zip_code_prefix text NOT NULL,
    geolocation_lat             double precision,
    geolocation_lng             double precision,
    geolocation_city            text,
    geolocation_state           char(2)
);

CREATE TABLE IF NOT EXISTS olist.product_category_translation (
    product_category_name         text PRIMARY KEY,
    product_category_name_english text NOT NULL
);

CREATE TABLE IF NOT EXISTS olist.products (
    product_id                 text PRIMARY KEY,
    product_category_name      text,
    product_name_lenght        integer,
    product_description_lenght integer,
    product_photos_qty         integer,
    product_weight_g           integer,
    product_length_cm          integer,
    product_height_cm          integer,
    product_width_cm           integer
);

CREATE TABLE IF NOT EXISTS olist.orders (
    order_id                      text PRIMARY KEY,
    customer_id                   text NOT NULL REFERENCES olist.customers (customer_id),
    order_status                  text NOT NULL,
    order_purchase_timestamp      timestamp,
    order_approved_at             timestamp,
    order_delivered_carrier_date  timestamp,
    order_delivered_customer_date timestamp,
    order_estimated_delivery_date timestamp
);

CREATE TABLE IF NOT EXISTS olist.order_items (
    order_id            text NOT NULL REFERENCES olist.orders (order_id),
    order_item_id       integer NOT NULL,
    product_id          text NOT NULL REFERENCES olist.products (product_id),
    seller_id           text NOT NULL REFERENCES olist.sellers (seller_id),
    shipping_limit_date timestamp,
    price               numeric(12, 2) NOT NULL,
    freight_value       numeric(12, 2) NOT NULL,
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE IF NOT EXISTS olist.order_payments (
    order_id             text NOT NULL REFERENCES olist.orders (order_id),
    payment_sequential   integer NOT NULL,
    payment_type         text NOT NULL,
    payment_installments integer,
    payment_value        numeric(12, 2) NOT NULL,
    PRIMARY KEY (order_id, payment_sequential)
);

-- review_id is not unique in the source data, so a surrogate key is the primary key.
CREATE TABLE IF NOT EXISTS olist.order_reviews (
    review_pk               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    review_id               text NOT NULL,
    order_id                text NOT NULL REFERENCES olist.orders (order_id),
    review_score            smallint CHECK (review_score BETWEEN 1 AND 5),
    review_comment_title    text,
    review_comment_message  text,
    review_creation_date    timestamp,
    review_answer_timestamp timestamp
);

CREATE INDEX IF NOT EXISTS order_reviews_review_id_idx ON olist.order_reviews (review_id);
CREATE INDEX IF NOT EXISTS order_reviews_order_id_idx ON olist.order_reviews (order_id);
CREATE INDEX IF NOT EXISTS order_items_product_id_idx ON olist.order_items (product_id);
CREATE INDEX IF NOT EXISTS order_items_seller_id_idx ON olist.order_items (seller_id);
CREATE INDEX IF NOT EXISTS orders_customer_id_idx ON olist.orders (customer_id);
