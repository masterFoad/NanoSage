"""Unit tests for the opt-in WebRouter engine (web_crawler.WebRouterEngine).

No network access: the web_router module is replaced with a fake, so these
tests also run where the optional webrouter package is not installed.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import types
import unittest
from unittest import mock

import web_crawler


class FakeItem:
    def __init__(self, url, title="Title", description="Snippet", content=None):
        self.url = url
        self.title = title
        self.description = description
        self.content = content


class FakeResponse:
    def __init__(self, results):
        self.results = results


def fake_module(results=None, error=None, calls=None):
    class FakeRouter:
        inits = []

        def __init__(self, use_environment=True):
            FakeRouter.inits.append(use_environment)

        def search(self, query, **kwargs):
            if calls is not None:
                calls.append((query, kwargs, threading.current_thread()))
            if error is not None:
                raise error
            return FakeResponse(results or [])

    module = types.ModuleType("web_router")
    module.WebRouter = FakeRouter
    return module


class WebRouterEngineTests(unittest.TestCase):
    def setUp(self):
        web_crawler.WebRouterEngine._router = None
        self.addCleanup(setattr, web_crawler.WebRouterEngine, "_router", None)

    def _search(self, module, keyword="quantum computing", max_results=25):
        with mock.patch.dict(sys.modules, {"web_router": module}):
            engine = web_crawler.WebRouterEngine()
            return asyncio.run(engine.search(keyword, max_results=max_results))

    def test_router_is_keyless(self):
        module = fake_module(results=[FakeItem("https://example.com")])
        self._search(module)
        self.assertEqual(module.WebRouter.inits, [False])

    def test_maps_results(self):
        module = fake_module(results=[
            FakeItem("https://a.example/1", title="A", description="desc A"),
            FakeItem("https://b.example/2", title=None, description=None, content="x" * 800),
        ])
        results = self._search(module)
        self.assertEqual([r.href for r in results], ["https://a.example/1", "https://b.example/2"])
        self.assertEqual(results[0].title, "A")
        self.assertEqual(results[0].body, "desc A")
        self.assertEqual(results[1].title, "")
        self.assertEqual(len(results[1].body), 500)
        self.assertTrue(all(r.source == "webrouter" for r in results))

    def test_skips_results_without_http_url(self):
        module = fake_module(results=[FakeItem(None), FakeItem("ftp://x"), FakeItem("https://ok.example")])
        results = self._search(module)
        self.assertEqual([r.href for r in results], ["https://ok.example"])

    def test_passes_capped_max_results_and_no_data_apis(self):
        calls = []
        module = fake_module(results=[FakeItem("https://example.com")], calls=calls)
        self._search(module, max_results=30)
        _, kwargs, thread = calls[0]
        self.assertEqual(kwargs["max_results"], 20)
        self.assertFalse(kwargs["data_apis"])
        self.assertIsNot(thread, threading.main_thread())

    def test_truncates_to_max_results(self):
        module = fake_module(results=[FakeItem(f"https://e.example/{i}") for i in range(10)])
        self.assertEqual(len(self._search(module, max_results=3)), 3)

    def test_router_is_built_once(self):
        module = fake_module(results=[FakeItem("https://example.com")])
        self._search(module)
        self._search(module)
        self.assertEqual(len(module.WebRouter.inits), 1)

    def test_error_returns_empty(self):
        module = fake_module(error=RuntimeError("all providers failed"))
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self._search(module), [])

    def test_missing_package_returns_empty(self):
        with mock.patch.dict(sys.modules, {"web_router": None}):
            engine = web_crawler.WebRouterEngine()
            with self.assertLogs(level="WARNING") as logs:
                self.assertEqual(asyncio.run(engine.search("q")), [])
        self.assertIn("not installed", "\n".join(logs.output))


class EngineOrderTests(unittest.TestCase):
    def _engines(self, **kwargs):
        captured = {}

        class FakeManager:
            def __init__(self, engines):
                captured["engines"] = engines

            async def search(self, keyword, max_results=30):
                return []

        async def no_downloads(*args, **kw):
            return []

        with mock.patch.object(web_crawler, "EngineManager", FakeManager), \
                mock.patch.object(web_crawler, "download_many", no_downloads), \
                mock.patch.object(web_crawler, "TAVILY_AVAILABLE", False), \
                mock.patch.dict("os.environ", {}, clear=True):
            asyncio.run(web_crawler.search_and_download("q", out_dir="unused", **kwargs))
        return [e.name for e in captured["engines"]]

    def test_off_by_default(self):
        self.assertNotIn("webrouter", self._engines())

    def test_opt_in_adds_engine_before_searxng(self):
        names = self._engines(webrouter_search=True)
        self.assertIn("webrouter", names)
        self.assertLess(names.index("webrouter"), names.index("searxng"))


if __name__ == "__main__":
    unittest.main()
