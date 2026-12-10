"""Check standalone UI-to-API routing without importing native model/runtime."""
import ast
from html.parser import HTMLParser
from pathlib import Path
from unittest import TestCase

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.capability_href = None

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            if href.startswith("/capabilities"):
                self.capability_href = href


class StandaloneCapabilitiesRouting(TestCase):
    def test_footer_target_and_openapi_keep_page_and_api_distinct(self):
        api_path = ROOT / "src" / "serving" / "api.py"
        tree = ast.parse(api_path.read_text(encoding="utf-8"))
        app = FastAPI()
        public = ROOT / "public"
        assets = {name: (public / name).read_text(encoding="utf-8")
                  for name in ("index.html", "capabilities.html")}
        def require_access():
            raise HTTPException(status_code=401)
        scope = {
            "app": app, "PUBLIC": public, "Depends": Depends,
            "FileResponse": lambda path, **kwargs: HTMLResponse(assets[path.name], **kwargs),
            "HTMLResponse": HTMLResponse, "require_access": require_access,
            "CAPABILITIES": {"fixture": {}}, "Shell": (), "Tier": (),
        }
        # Register the checked-in handlers/decorators in their actual order,
        # isolating unrelated service startup and model dependencies.
        paths = {"/", "/capabilities", "/v1/capabilities"}
        routes = [node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                  and any(isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
                          and isinstance(d.func.value, ast.Name) and d.func.value.id == "app"
                          and d.func.attr == "get" and d.args and isinstance(d.args[0], ast.Constant)
                          and d.args[0].value in paths for d in node.decorator_list)]
        exec(compile(ast.Module(body=routes, type_ignores=[]), str(api_path), "exec"), scope)
        with TestClient(app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            links = Links()
            links.feed(home.text)
            self.assertIsNotNone(links.capability_href)
            page = client.get(links.capability_href)
            self.assertEqual(page.status_code, 200, links.capability_href)
            self.assertTrue(page.headers["Content-Type"].startswith("text/html"))
            self.assertEqual(client.get("/v1/capabilities").status_code, 401)
            app.dependency_overrides[require_access] = lambda: None
            catalog = client.get("/v1/capabilities")
            self.assertEqual(catalog.json()["capabilities"], {"fixture": {}})
            schema = client.get("/openapi.json").json()["paths"]
            self.assertIn("text/html", schema["/capabilities"]["get"]["responses"]["200"]["content"])
            self.assertIn("application/json", schema["/v1/capabilities"]["get"]["responses"]["200"]["content"])
        self.assertEqual(len([route for route in app.routes if route.path == "/capabilities"]), 1)
