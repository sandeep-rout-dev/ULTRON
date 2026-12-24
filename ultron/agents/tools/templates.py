"""The files of each kind of project ULTRON can start. They are templates, not programs ULTRON designed:
each is a small working start with its own tests, using Python's standard library only, so nothing has to be
downloaded to run or test it.

{name} in a file is replaced by the project's name; nothing else in the files is touched.
"""
from __future__ import annotations

GITIGNORE = ".venv/\n__pycache__/\n*.log\n*.db\n"

PYTHON = {
    "main.py": '''def add(a, b):
    return a + b


if __name__ == "__main__":
    print("Hello from {name}! 2 + 3 =", add(2, 3))
''',
    "test_main.py": '''import unittest

from main import add


class TestMain(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)


if __name__ == "__main__":
    unittest.main()
''',
    "requirements.txt": "",
    "README.md": "# {name}\n\nMade by ULTRON. Run: `python main.py`. Test: `python -m unittest -v`.\n",
    ".gitignore": GITIGNORE,
}

WEB = {
    "index.html": '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{name}</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <h1>{name}</h1>
  <p>Made by ULTRON.</p>
</body>
</html>
''',
    "style.css": "body { font-family: sans-serif; margin: 3rem; }\n",
    "test_site.py": '''import unittest
from pathlib import Path


class TestSite(unittest.TestCase):
    def test_page_has_a_title(self):
        self.assertIn("<title>", Path(__file__).with_name("index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
''',
    "requirements.txt": "",
    "README.md": "# {name}\n\nMade by ULTRON. A web page; ULTRON can serve it on this computer only.\n",
    ".gitignore": GITIGNORE,
}

API = {
    "app.py": '''"""{name}: a small JSON API for a list of items, kept in SQLite.

Start it: python app.py 8000, then use http://127.0.0.1:8000/items
  GET    /items           all items
  POST   /items           {"name": "milk"} adds one
  GET    /items/1         one item
  PATCH  /items/1         {"done": true} changes it
  DELETE /items/1         removes it
"""
import json
import sqlite3
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DB = Path(__file__).with_name("data.db")


class Store:
    def __init__(self, path=DB):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, name TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0)")
        self.db.commit()

    @staticmethod
    def _item(row):
        return {"id": row[0], "name": row[1], "done": bool(row[2])}

    def all(self):
        with self.lock:
            return [self._item(r) for r in self.db.execute("SELECT id, name, done FROM items ORDER BY id")]

    def get(self, item_id):
        with self.lock:
            row = self.db.execute("SELECT id, name, done FROM items WHERE id = ?", (item_id,)).fetchone()
        return self._item(row) if row else None

    def add(self, name):
        with self.lock:
            cur = self.db.execute("INSERT INTO items (name) VALUES (?)", (name,))
            self.db.commit()
        return self.get(cur.lastrowid)

    def update(self, item_id, done):
        with self.lock:
            changed = self.db.execute("UPDATE items SET done = ? WHERE id = ?", (int(bool(done)), item_id)).rowcount
            self.db.commit()
        return self.get(item_id) if changed else None

    def delete(self, item_id):
        with self.lock:
            gone = self.db.execute("DELETE FROM items WHERE id = ?", (item_id,)).rowcount
            self.db.commit()
        return bool(gone)

    def close(self):
        self.db.close()


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else b""
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                return json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return None

        def _id(self):
            parts = self.path.strip("/").split("/")
            if len(parts) == 2 and parts[0] == "items" and parts[1].isdigit():
                return int(parts[1])
            return None

        def do_GET(self):
            if self.path.rstrip("/") == "/items":
                return self._send(200, store.all())
            item_id = self._id()
            item = store.get(item_id) if item_id is not None else None
            self._send(200, item) if item else self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/items":
                return self._send(404, {"error": "not found"})
            body = self._json()
            name = body.get("name") if isinstance(body, dict) else None
            if not isinstance(name, str) or not name.strip():
                return self._send(400, {"error": "send a name"})
            self._send(201, store.add(name.strip()))

        def do_PATCH(self):
            item_id, body = self._id(), self._json()
            if item_id is None or not isinstance(body, dict) or "done" not in body:
                return self._send(400, {"error": "send done for an item"})
            item = store.update(item_id, body["done"])
            self._send(200, item) if item else self._send(404, {"error": "not found"})

        def do_DELETE(self):
            item_id = self._id()
            if item_id is not None and store.delete(item_id):
                return self._send(204)
            self._send(404, {"error": "not found"})

        def log_message(self, *args):
            pass

    return Handler


def serve(port=8000, path=DB):
    store = Store(path)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(store))
    server.store = store
    return server


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print("{name} is at http://127.0.0.1:%d/items" % port, flush=True)
    serve(port).serve_forever()
''',
    "test_app.py": '''import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from app import serve


class TestApi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.server = serve(0, Path(self.tmp.name) / "test.db")
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.server.store.close()
        self.tmp.cleanup()

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                text = r.read()
                return r.status, json.loads(text) if text else None
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"null")

    def test_add_list_change_delete(self):
        self.assertEqual(self.call("GET", "/items"), (200, []))
        status, item = self.call("POST", "/items", {"name": "milk"})
        self.assertEqual((status, item["name"], item["done"]), (201, "milk", False))
        self.assertEqual(self.call("PATCH", "/items/%d" % item["id"], {"done": True})[1]["done"], True)
        self.assertEqual(len(self.call("GET", "/items")[1]), 1)
        self.assertEqual(self.call("DELETE", "/items/%d" % item["id"])[0], 204)
        self.assertEqual(self.call("GET", "/items/%d" % item["id"])[0], 404)

    def test_bad_requests(self):
        self.assertEqual(self.call("POST", "/items", {"name": "  "})[0], 400)
        self.assertEqual(self.call("PATCH", "/items/1", {})[0], 400)
        self.assertEqual(self.call("DELETE", "/items/99")[0], 404)


if __name__ == "__main__":
    unittest.main()
''',
    "requirements.txt": "",
    "README.md": "# {name}\n\nMade by ULTRON from its API template: a JSON API for a list of items, kept in SQLite.\n"
                 "Start: `python app.py 8000`, then open http://127.0.0.1:8000/items. Test: `python -m unittest -v`.\n",
    ".gitignore": GITIGNORE,
}

DESKTOP = {
    "todo.py": '''"""The to-do list behind {name}'s window, kept in todo.json next to it."""
import json
from pathlib import Path


class TodoList:
    def __init__(self, path=None):
        self.path = Path(path) if path else Path(__file__).with_name("todo.json")
        self.items = []
        if self.path.is_file():
            self.items = json.loads(self.path.read_text(encoding="utf-8"))

    def add(self, text):
        text = text.strip()
        if not text:
            return False
        self.items.append({"text": text, "done": False})
        self.save()
        return True

    def toggle(self, index):
        self.items[index]["done"] = not self.items[index]["done"]
        self.save()

    def remove(self, index):
        del self.items[index]
        self.save()

    def lines(self):
        return [("[x] " if item["done"] else "[ ] ") + item["text"] for item in self.items]

    def save(self):
        self.path.write_text(json.dumps(self.items, indent=1), encoding="utf-8")
''',
    "main.py": '''"""{name}: a desktop to-do list. Run: python main.py"""
import sys
import tkinter as tk

from todo import TodoList


class App:
    def __init__(self, root, todo):
        self.root, self.todo = root, todo
        root.title("{name}")
        self.entry = tk.Entry(root, width=40)
        self.entry.grid(row=0, column=0, padx=8, pady=8)
        self.entry.bind("<Return>", lambda event: self.add())
        tk.Button(root, text="Add", command=self.add).grid(row=0, column=1, padx=8)
        self.box = tk.Listbox(root, width=50, height=12)
        self.box.grid(row=1, column=0, columnspan=2, padx=8)
        tk.Button(root, text="Done / not done", command=self.toggle).grid(row=2, column=0, sticky="w", padx=8, pady=8)
        tk.Button(root, text="Remove", command=self.remove).grid(row=2, column=1, padx=8, pady=8)
        self.show()

    def show(self):
        self.box.delete(0, tk.END)
        for line in self.todo.lines():
            self.box.insert(tk.END, line)

    def chosen(self):
        picked = self.box.curselection()
        return picked[0] if picked else None

    def add(self):
        if self.todo.add(self.entry.get()):
            self.entry.delete(0, tk.END)
            self.show()

    def toggle(self):
        if self.chosen() is not None:
            self.todo.toggle(self.chosen())
            self.show()

    def remove(self):
        if self.chosen() is not None:
            self.todo.remove(self.chosen())
            self.show()


if __name__ == "__main__":
    root = tk.Tk()
    App(root, TodoList())
    if "--check" in sys.argv:          # build the window once and close it: shows it starts
        root.update()
        root.destroy()
        print("the window opens")
    else:
        root.mainloop()
''',
    "test_todo.py": '''import tempfile
import unittest
from pathlib import Path

from todo import TodoList


class TestTodo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "todo.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_add_toggle_remove(self):
        todo = TodoList(self.path)
        self.assertTrue(todo.add(" buy milk "))
        self.assertFalse(todo.add("   "))
        todo.toggle(0)
        self.assertEqual(todo.lines(), ["[x] buy milk"])
        todo.remove(0)
        self.assertEqual(todo.lines(), [])

    def test_kept_between_runs(self):
        TodoList(self.path).add("call mum")
        self.assertEqual(TodoList(self.path).lines(), ["[ ] call mum"])


if __name__ == "__main__":
    unittest.main()
''',
    "requirements.txt": "",
    "README.md": "# {name}\n\nMade by ULTRON from its desktop template: a to-do list in a window (tkinter).\n"
                 "Run: `python main.py`. Test: `python -m unittest -v`.\n",
    ".gitignore": GITIGNORE + "todo.json\n",
}

SHOP = {
    "shop.py": '''"""{name}'s shop: products, stock and orders, kept in SQLite. Prices are whole cents."""
import sqlite3
import threading
import time
from pathlib import Path

DB = Path(__file__).with_name("shop.db")
SAMPLE = [("Notebook", 350, 20), ("Pen", 120, 50), ("Mug", 899, 8)]


def money(cents):
    return "%d.%02d" % divmod(cents, 100)


class Shop:
    def __init__(self, path=DB, sample=True):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, price INTEGER NOT NULL, stock INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY, placed REAL NOT NULL, total INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS order_lines (order_id INTEGER NOT NULL, product_id INTEGER NOT NULL, count INTEGER NOT NULL, price INTEGER NOT NULL);
        """)
        if sample and not self.products():
            for name, price, stock in SAMPLE:
                self.add_product(name, price, stock)

    def products(self):
        with self.lock:
            rows = self.db.execute("SELECT id, name, price, stock FROM products ORDER BY id").fetchall()
        return [{"id": r[0], "name": r[1], "price": r[2], "stock": r[3]} for r in rows]

    def product(self, product_id):
        return next((p for p in self.products() if p["id"] == product_id), None)

    def add_product(self, name, price, stock):
        if not name.strip() or price < 0 or stock < 0:
            raise ValueError("a product needs a name, a price and a stock of 0 or more")
        with self.lock:
            cur = self.db.execute("INSERT INTO products (name, price, stock) VALUES (?, ?, ?)", (name.strip(), price, stock))
            self.db.commit()
        return cur.lastrowid

    def total(self, cart):
        """cart: {product id: count}"""
        return sum(self.product(pid)["price"] * count for pid, count in cart.items() if self.product(pid))

    def order(self, cart):
        """Places the order if everything is in stock; returns its id. Raises ValueError otherwise."""
        cart = {pid: count for pid, count in cart.items() if count > 0}
        if not cart:
            raise ValueError("the cart is empty")
        with self.lock:
            for pid, count in cart.items():
                row = self.db.execute("SELECT stock FROM products WHERE id = ?", (pid,)).fetchone()
                if row is None or row[0] < count:
                    raise ValueError("not enough in stock")
            total = 0
            cur = self.db.execute("INSERT INTO orders (placed, total) VALUES (?, 0)", (time.time(),))
            for pid, count in cart.items():
                price = self.db.execute("SELECT price FROM products WHERE id = ?", (pid,)).fetchone()[0]
                self.db.execute("UPDATE products SET stock = stock - ? WHERE id = ?", (count, pid))
                self.db.execute("INSERT INTO order_lines VALUES (?, ?, ?, ?)", (cur.lastrowid, pid, count, price))
                total += price * count
            self.db.execute("UPDATE orders SET total = ? WHERE id = ?", (total, cur.lastrowid))
            self.db.commit()
        return cur.lastrowid

    def orders(self):
        with self.lock:
            return [{"id": r[0], "total": r[1]} for r in self.db.execute("SELECT id, total FROM orders ORDER BY id")]

    def close(self):
        self.db.close()
''',
    "app.py": '''"""{name}: a small shop on this computer. Start it: python app.py 8000, then open http://127.0.0.1:8000

The cart is kept in a cookie; products, stock and orders in shop.db.
"""
import html
import json
import sys
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from shop import DB, Shop, money

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{name}</title>
<style>body{font-family:sans-serif;margin:2rem;max-width:40rem}td,th{padding:.3rem .8rem;text-align:left}</style>
</head><body><h1><a href="/">{name}</a></h1><p><a href="/cart">Cart</a></p>%s</body></html>"""


def read_cart(text):
    cart = {}
    for part in (text or "").split("."):
        pid, _, count = part.partition("x")
        if pid.isdigit() and count.isdigit():
            cart[int(pid)] = int(count)
    return cart


def write_cart(cart):
    return ".".join("%dx%d" % (pid, count) for pid, count in cart.items() if count > 0)


def make_handler(shop):
    class Handler(BaseHTTPRequestHandler):
        def cart(self):
            cookie = SimpleCookie(self.headers.get("Cookie") or "")
            return read_cart(cookie["cart"].value if "cart" in cookie else "")

        def page(self, body, code=200, cart=None):
            data = (PAGE % body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if cart is not None:
                self.send_header("Set-Cookie", "cart=%s; Path=/; SameSite=Strict" % write_cart(cart))
            self.end_headers()
            self.wfile.write(data)

        def go(self, where, cart=None):
            self.send_response(303)
            self.send_header("Location", where)
            if cart is not None:
                self.send_header("Set-Cookie", "cart=%s; Path=/; SameSite=Strict" % write_cart(cart))
            self.send_header("Content-Length", "0")
            self.end_headers()

        def form(self):
            length = int(self.headers.get("Content-Length") or 0)
            return {k: v[0] for k, v in parse_qs(self.rfile.read(length).decode("utf-8")).items()}

        def do_GET(self):
            if self.path == "/":
                rows = "".join(
                    "<tr><td>%s</td><td>%s</td><td>%d left</td><td><form method=post action=/add>"
                    "<input type=hidden name=id value=%d><button>Add to cart</button></form></td></tr>"
                    % (html.escape(p["name"]), money(p["price"]), p["stock"], p["id"]) for p in shop.products())
                return self.page("<table><tr><th>Product</th><th>Price</th><th>Stock</th><th></th></tr>%s</table>" % rows)
            if self.path == "/cart":
                cart = self.cart()
                rows = "".join("<tr><td>%s</td><td>%d</td></tr>" % (html.escape(shop.product(pid)["name"]), count)
                               for pid, count in cart.items() if shop.product(pid))
                if not rows:
                    return self.page("<p>Your cart is empty.</p>")
                return self.page("<table>%s</table><p>Total: %s</p><form method=post action=/order><button>Order</button></form>"
                                 % (rows, money(shop.total(cart))))
            if self.path == "/api/products":
                data = json.dumps(shop.products()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            self.page("<p>There is no such page.</p>", 404)

        def do_POST(self):
            if self.path == "/add":
                pid = self.form().get("id", "")
                cart = self.cart()
                if pid.isdigit() and shop.product(int(pid)):
                    cart[int(pid)] = cart.get(int(pid), 0) + 1
                return self.go("/cart", cart)
            if self.path == "/order":
                try:
                    number = shop.order(self.cart())
                except ValueError as e:
                    return self.page("<p>%s.</p>" % html.escape(str(e).capitalize()), 400)
                return self.page("<p>Thank you! Order %d is placed.</p>" % number, cart={})
            self.page("<p>There is no such page.</p>", 404)

        def log_message(self, *args):
            pass

    return Handler


def serve(port=8000, path=DB):
    shop = Shop(path)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(shop))
    server.shop = shop
    return server


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print("{name} is at http://127.0.0.1:%d" % port, flush=True)
    serve(port).serve_forever()
''',
    "test_shop.py": '''import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from app import read_cart, serve, write_cart
from shop import Shop, money


class TestShop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "shop.db"

    def tearDown(self):
        self.tmp.cleanup()

    def test_order_takes_stock_and_totals(self):
        shop = Shop(self.path, sample=False)
        pen = shop.add_product("Pen", 120, 3)
        mug = shop.add_product("Mug", 899, 1)
        self.assertEqual(shop.total({pen: 2, mug: 1}), 1139)
        number = shop.order({pen: 2, mug: 1})
        self.assertEqual(shop.orders(), [{"id": number, "total": 1139}])
        self.assertEqual([p["stock"] for p in shop.products()], [1, 0])
        with self.assertRaises(ValueError):
            shop.order({mug: 1})
        with self.assertRaises(ValueError):
            shop.order({})
        shop.close()

    def test_money_and_cart_cookie(self):
        self.assertEqual(money(1139), "11.39")
        self.assertEqual(read_cart(write_cart({1: 2, 3: 1})), {1: 2, 3: 1})
        self.assertEqual(read_cart("junk.1x.2xx"), {})

    def test_pages(self):
        server = serve(0, self.path)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d" % server.server_address[1]
        try:
            with urllib.request.urlopen(url + "/") as r:
                self.assertIn("Notebook", r.read().decode())
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(url + "/nothing")
            req = urllib.request.Request(url + "/order", data=b"", method="POST", headers={"Cookie": "cart=1x2"})
            with urllib.request.urlopen(req) as r:
                self.assertIn("Order 1 is placed", r.read().decode())
        finally:
            server.shutdown()
            server.server_close()
            server.shop.close()


if __name__ == "__main__":
    unittest.main()
''',
    "requirements.txt": "",
    "README.md": "# {name}\n\nMade by ULTRON from its shop template: products, a cart and orders, on this computer only.\n"
                 "It is a starting point, not a real shop: there are no payments, accounts or delivery.\n"
                 "Start: `python app.py 8000`, then open http://127.0.0.1:8000. Test: `python -m unittest -v`.\n",
    ".gitignore": GITIGNORE,
}

KINDS = {"python": PYTHON, "web": WEB, "api": API, "desktop": DESKTOP, "shop": SHOP}
# other words for the kinds
ALSO = {"py": "python", "python app": "python", "python program": "python",
        "website": "web", "site": "web", "web page": "web", "webpage": "web", "html": "web",
        "rest api": "api", "json api": "api", "web api": "api", "backend": "api", "back end": "api",
        "desktop": "desktop", "desktop app": "desktop", "desktop program": "desktop", "window program": "desktop",
        "gui": "desktop", "windows app": "desktop", "tkinter": "desktop",
        "store": "shop", "small shop": "shop", "online shop": "shop", "web shop": "shop", "e-commerce": "shop",
        "ecommerce": "shop"}
SERVED = {"web", "api", "shop"}        # started with the server tool, not run
WINDOWED = {"desktop"}                 # run opens a window and returns at once


def fill(body: str, name: str) -> str:
    return body.replace("{name}", name)


__all__ = ["KINDS", "ALSO", "SERVED", "WINDOWED", "fill"]
