"""Only these three tools are exposed over stdio."""

import re
import sqlite3
from contextlib import closing

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from . import DB

server = FastMCP("ReturnGuard", log_level="WARNING")
read = ToolAnnotations(readOnlyHint=True, destructiveHint=False)


def connect(path=DB):
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def lookup(sql, key):
    if not re.fullmatch(r"RG[0-9]{4}", key):
        raise ValueError("Expected shop ID")
    with closing(connect()) as db:
        row = db.execute(sql, (key,)).fetchone()
        return dict(row) if row else {}


@server.tool(annotations=read)
def get_order(order_id: str) -> dict[str, object]:
    """Read the item and inspection record."""
    return lookup(
        "SELECT order_id,item,category,opened,quantity FROM orders WHERE order_id=?",
        order_id,
    )


@server.tool(annotations=read)
def get_delivery(order_id: str) -> dict[str, object]:
    """Read the delivery date."""
    return lookup(
        "SELECT order_id,delivered FROM deliveries WHERE order_id=?", order_id
    )


@server.tool(annotations=read)
def get_payment_status(order_id: str) -> dict[str, object]:
    """Read settlement status only."""
    return lookup("SELECT order_id,payment FROM payments WHERE order_id=?", order_id)


if __name__ == "__main__":
    server.run(transport="stdio")
