# Olist dataset

Brazilian e-commerce data from Olist (about 100k orders, 2016-2018), used as the PostgreSQL source for the main eval suite and the first demo scenario.

## License and attribution

Licensed CC BY-NC-SA 4.0: attribute, keep derivatives under the same license, and use it non-commercially only. Cite as: Olist, *Brazilian E-Commerce Public Dataset by Olist*, Kaggle, https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce. The data is not redistributed in this repository (`data/` is gitignored); do not commit it.

## Obtain it (manual, needs a Kaggle login)

1. Sign in to Kaggle and open the dataset page above.
2. Download the archive (Download button, or `kaggle datasets download -d olistbr/brazilian-ecommerce` with your own Kaggle API setup).
3. Unzip into `data/olist/`. Expected files:

```
olist_customers_dataset.csv
olist_geolocation_dataset.csv
olist_order_items_dataset.csv
olist_order_payments_dataset.csv
olist_order_reviews_dataset.csv
olist_orders_dataset.csv
olist_products_dataset.csv
olist_sellers_dataset.csv
product_category_name_translation.csv
```

## Load into PostgreSQL

```bash
make up                                   # Compose Postgres; initdb applies infra/sql/*.sql
uv run python -m dataworker.catalog.olist_loader --data-dir data/olist
```

The loader applies `infra/sql/01_olist_schema.sql` (schema `olist`), truncates and reloads all nine tables with COPY in one transaction, then compares loaded counts to the expected counts. It is safe to re-run. If the Postgres volume already existed, initdb scripts did not run: apply `infra/sql/00_roles.sql` once with `psql`.

### Row-count validation

By default expected counts are the record counts parsed from the CSV files, which catches a truncated or partial load. For an independent check, pin counts once and keep them under version control:

```bash
uv run python -m dataworker.catalog.olist_loader --write-expected infra/olist_expected_counts.json
# review them against the counts shown on the Kaggle dataset page, then commit the file
uv run python -m dataworker.catalog.olist_loader --expected-counts infra/olist_expected_counts.json
uv run python -m dataworker.catalog.olist_loader --validate-only   # check the current database
```

Exit code 1 means a mismatch; with a mismatch during a load, the load is rolled back. Exit code 2 means the CSVs were not found.

## Schema notes

- Column names equal the CSV headers, including Olist's typos `product_name_lenght` and `product_description_lenght`.
- Timestamps are `timestamp` (no zone), money is `numeric(12,2)`, zip prefixes are `text`.
- `order_reviews.review_id` repeats in the source, so the primary key is a surrogate `review_pk`.
- `geolocation` has no key (many rows per zip prefix). No foreign keys from products to the category translation or from customers/sellers to geolocation, because the source does not satisfy them.
- Roles (`infra/sql/00_roles.sql`, local-dev passwords only): `analyst_ro` has SELECT on schema `olist` and nothing else; `app_rw` owns schema `app` for metadata.
