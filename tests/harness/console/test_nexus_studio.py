"""The merged UI: Studio routes sit behind the console's guards, and the page's parts agree with each other."""

import http.client
import json
import re
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import tests.harness.console  # noqa: F401  (sys.path)
from kgirl.harness.console import server

STATIC = Path(server.__file__).resolve().parent / "static"
HTML = (STATIC / "index.html").read_text()
SCRIPTS = {n: (STATIC / n).read_text() for n in ("app.js", "deck.js")}


class Routes(unittest.TestCase):
    def setUp(self):
        server.Handler.console = SimpleNamespace(token="t" * 32, jobs=SimpleNamespace(list=lambda: []))
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def request(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        self.addCleanup(conn.close)
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
        r = conn.getresponse()
        return r, r.read()

    def test_studio_routes_need_the_launch_token(self):
        for path in ("overview", "vaults", "evals", "artifacts", "history"):
            self.assertEqual(self.request("GET", f"/api/studio/{path}")[0].status, 403, path)
        for path in ("chat", "council/swap", "council/session", "vault/read", "check", "history/save"):
            self.assertEqual(self.request("POST", f"/api/studio/{path}", {})[0].status, 403, path)

    def test_health_is_open_but_not_to_a_foreign_host(self):
        r, data = self.request("GET", "/health")
        self.assertEqual((r.status, json.loads(data)["app"]), (200, "kgirl-nexus-studio"))
        self.assertNotEqual(self.request("GET", "/health", Host="evil.example")[0].status, 200)

    def test_page_and_scripts_are_served_with_a_strict_policy(self):
        for path in ("/", "/static/app.js", "/static/deck.js", "/static/style.css"):
            r, _ = self.request("GET", path)
            self.assertEqual(r.status, 200, path)
            self.assertIn("script-src 'self'", r.getheader("Content-Security-Policy") or "", path)


class Page(unittest.TestCase):
    def test_no_inline_script_or_handler(self):
        self.assertNotRegex(HTML, r"<script(?![^>]*\bsrc=)")
        self.assertNotRegex(HTML, r"\son[a-z]+\s*=")
        for name, js in SCRIPTS.items():
            self.assertNotRegex(js, r"""\son(click|input|change)=["'\\]""", name)

    def test_every_view_is_on_the_rail_once(self):
        views = re.findall(r'id="view-([a-z]+)"', HTML)
        block = SCRIPTS["deck.js"].split("const DECKS = [", 1)[1].split("\n];", 1)[0]
        self.assertEqual(sorted(views), sorted(["atrium", *re.findall(r'\["([a-z]+)", "', block)]))

    def test_every_element_a_script_looks_up_exists(self):
        ids = re.findall(r'\bid="([^"]+)"', HTML)
        self.assertEqual(len(ids), len(set(ids)), "duplicate ids")
        made = {i for js in SCRIPTS.values() for i in re.findall(r'(?:\bid="|\.id = "|id: ")([a-z][\w-]*)"', js)}
        for name, js in SCRIPTS.items():
            self.assertEqual(set(re.findall(r'\$\("([\w-]+)"\)', js)) - set(ids) - made, set(), name)


if __name__ == "__main__":
    unittest.main()
