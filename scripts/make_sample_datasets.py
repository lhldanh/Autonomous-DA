"""Generate the small synthetic sample files in ``samples/`` (deterministic, no licences).

    uv run python scripts/make_sample_datasets.py

* ``shop_demo.sqlite``   declared foreign keys (customers, products, orders, order_items)
* ``no_fk_demo.sqlite``  the same shape with NO foreign keys and `cust_id`/`ord_id` style names,
                         to exercise relationship inference
* ``messy_demo.sqlite``  NULLs, duplicate rows, mixed date formats and a text amount column
* ``sales_demo.xlsx`` / ``sales_demo.csv``  a flat sales table (two sheets in the workbook)
"""

from __future__ import annotations

import csv
import datetime as dt
import random
import sqlite3
from pathlib import Path

from openpyxl import Workbook

OUT = Path(__file__).resolve().parents[1] / "samples"
CITIES = ["Hanoi", "Da Nang", "Hue", "Can Tho", "Hai Phong", "Nha Trang"]
CATEGORIES = ["books", "toys", "kitchen", "garden", "audio"]
STATUSES = ["delivered"] * 8 + ["shipped", "canceled"]


def _fresh(name: str) -> sqlite3.Connection:
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    path.unlink(missing_ok=True)
    return sqlite3.connect(path)


def _shop(rng: random.Random):
    customers = [(i, f"Customer {i:03d}", rng.choice(CITIES)) for i in range(1, 201)]
    products = [
        (i, f"Product {i:03d}", rng.choice(CATEGORIES), round(rng.uniform(3, 120), 2))
        for i in range(1, 61)
    ]
    start = dt.date(2023, 1, 1)
    orders, items = [], []
    for oid in range(1, 1201):
        placed = start + dt.timedelta(days=rng.randrange(0, 540))
        orders.append((oid, rng.choice(customers)[0], placed.isoformat(), rng.choice(STATUSES)))
        for _ in range(rng.randint(1, 4)):
            p = rng.choice(products)
            items.append((oid, p[0], rng.randint(1, 5), p[3]))
    return customers, products, orders, items


def shop_demo() -> None:
    customers, products, orders, items = _shop(random.Random(7))
    c = _fresh("shop_demo.sqlite")
    c.executescript(
        """
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE products (product_id INTEGER PRIMARY KEY, name TEXT, category TEXT,
                               unit_price REAL);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY,
                             customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
                             placed_at TEXT, status TEXT);
        CREATE TABLE order_items (order_id INTEGER NOT NULL REFERENCES orders(order_id),
                                  product_id INTEGER NOT NULL REFERENCES products(product_id),
                                  quantity INTEGER, unit_price REAL);
        """
    )
    c.executemany("INSERT INTO customers VALUES (?,?,?)", customers)
    c.executemany("INSERT INTO products VALUES (?,?,?,?)", products)
    c.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    c.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
    c.commit()
    c.close()


def no_fk_demo() -> None:
    customers, products, orders, items = _shop(random.Random(11))
    c = _fresh("no_fk_demo.sqlite")
    c.executescript(
        """
        CREATE TABLE cust (cust_id INTEGER, cust_name TEXT, home_city TEXT);
        CREATE TABLE prod (prod_id INTEGER, prod_name TEXT, cat TEXT, list_price REAL);
        CREATE TABLE ord (ord_id INTEGER, cust_id INTEGER, ord_date TEXT, ord_status TEXT);
        CREATE TABLE ord_line (ord_id INTEGER, prod_id INTEGER, qty INTEGER, price REAL);
        """
    )
    c.executemany("INSERT INTO cust VALUES (?,?,?)", customers)
    c.executemany("INSERT INTO prod VALUES (?,?,?,?)", products)
    c.executemany("INSERT INTO ord VALUES (?,?,?,?)", orders)
    c.executemany("INSERT INTO ord_line VALUES (?,?,?,?)", items)
    c.commit()
    c.close()


def messy_demo() -> None:
    rng = random.Random(3)
    c = _fresh("messy_demo.sqlite")
    c.executescript(
        """
        CREATE TABLE tickets (ticket_id INTEGER, opened TEXT, closed TEXT, team TEXT,
                              priority TEXT, cost TEXT);
        """
    )
    rows = []
    for i in range(1, 401):
        opened = dt.date(2024, 1, 1) + dt.timedelta(days=rng.randrange(0, 300))
        closed = opened + dt.timedelta(days=rng.randrange(0, 20))
        fmt = rng.choice(["%Y-%m-%d", "%d/%m/%Y", "%Y-%m-%d"])
        rows.append(
            (
                i,
                opened.strftime(fmt),
                None if rng.random() < 0.15 else closed.strftime(fmt),
                rng.choice(["billing", "platform", "support", None]),
                rng.choice(["low", "medium", "high", "HIGH", "High"]),
                rng.choice([f"{rng.uniform(5, 500):.2f}", f"${rng.uniform(5, 500):.2f}", ""]),
            )
        )
    rows += rows[:15]  # exact duplicates
    c.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?)", rows)
    c.commit()
    c.close()


def sales_files() -> None:
    rng = random.Random(5)
    header = ["order_date", "region", "channel", "units", "revenue"]
    rows = []
    for _ in range(500):
        d = dt.date(2024, 1, 1) + dt.timedelta(days=rng.randrange(0, 365))
        units = rng.randint(1, 30)
        rows.append(
            [
                d.isoformat(),
                rng.choice(["north", "south", "central"]),
                rng.choice(["web", "store"]),
                units,
                round(units * rng.uniform(5, 40), 2),
            ]
        )
    with (OUT / "sales_demo.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "sales"
    ws.append(header)
    for r in rows:
        ws.append(r)
    targets = wb.create_sheet("targets")
    targets.append(["region", "target_revenue"])
    for region, t in [("north", 90000), ("south", 70000), ("central", 80000)]:
        targets.append([region, t])
    wb.save(OUT / "sales_demo.xlsx")


if __name__ == "__main__":
    shop_demo()
    no_fk_demo()
    messy_demo()
    sales_files()
    for p in sorted(OUT.iterdir()):
        print(f"{p.name}: {p.stat().st_size:,} bytes")
