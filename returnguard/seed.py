import csv
import sqlite3

from . import DATA, DB


def seed(path=DB):
    with path.with_suffix(".tmp").open("wb"):
        pass
    tmp = path.with_suffix(".tmp")
    with sqlite3.connect(tmp) as db, (DATA / "orders.csv").open() as src:
        db.executescript("""
        CREATE TABLE orders(order_id TEXT PRIMARY KEY, item TEXT, category TEXT, opened INTEGER, quantity INTEGER);
        CREATE TABLE deliveries(order_id TEXT PRIMARY KEY, delivered TEXT);
        CREATE TABLE payments(order_id TEXT PRIMARY KEY, payment TEXT);
        """)
        for key, item, category, opened, qty, delivered, status in list(
            csv.reader(src)
        )[1:]:
            db.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?)",
                (key, item, category, opened or None, qty),
            )
            db.execute("INSERT INTO deliveries VALUES (?,?)", (key, delivered or None))
            if status:
                db.execute("INSERT INTO payments VALUES (?,?)", (key, status))
    db.close()
    tmp.replace(path)


if __name__ == "__main__":
    seed()
    from .search import build

    build()
    print("Seeded shop and policy index.")
