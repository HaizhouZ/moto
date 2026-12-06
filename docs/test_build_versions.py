"""Fast publishing checks; no compiler or documentation toolchain required."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from build_versions import SITE_ORIGIN, SITEMAP_NAMESPACE, write_root, write_sitemaps


class SitemapTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)
        self.versions = [
            {"name": name, "url": f"/moto/{name}/"}
            for name in ("main", "dev", "v2.3")
        ]
        for version in self.versions:
            for name in (
                "index.html", "tutorials/first_problem.html",
                "reference/api/moto/sqp.html", "cpp/classmoto_1_1ns__sqp.html",
                "search.html", "genindex.html", "py-modindex.html", "404.html",
                "_static/template.html", "_sources/example.html",
                "cpp/search/snippet.html",
            ):
                page = self.output / version["name"] / name
                page.parent.mkdir(parents=True, exist_ok=True)
                page.write_text("<!doctype html><title>Test page</title>")

    def locations(self, path, tag):
        root = ET.parse(path).getroot()
        self.assertEqual(root.tag, f"{{{SITEMAP_NAMESPACE}}}{tag}")
        return [item.text for item in root.findall(f".//{{{SITEMAP_NAMESPACE}}}loc")]

    def test_version_maps_cover_both_references_and_exclude_utility_pages(self):
        write_sitemaps(self.output, self.versions)
        for version in self.versions:
            prefix = SITE_ORIGIN + version["url"]
            self.assertEqual(
                set(self.locations(self.output / version["name"] / "sitemap.xml", "urlset")),
                {prefix + name for name in (
                    "index.html", "tutorials/first_problem.html",
                    "reference/api/moto/sqp.html", "cpp/classmoto_1_1ns__sqp.html",
                )},
            )

    def test_index_references_only_published_versions_not_legacy_redirects(self):
        write_root(self.output, self.versions, "main", "/moto/")
        self.assertTrue((self.output / "tutorials/first_problem.html").exists())
        write_sitemaps(self.output, self.versions)
        self.assertEqual(
            self.locations(self.output / "sitemap.xml", "sitemapindex"),
            [SITE_ORIGIN + version["url"] + "sitemap.xml" for version in self.versions],
        )

    def test_urls_are_encoded_and_use_the_configured_version_prefix(self):
        page = self.output / "main" / "a & b.html"
        page.write_text("<title>Encoded URL</title>")
        write_sitemaps(self.output, [{"name": "main", "url": "/preview/main/"}])
        urls = self.locations(self.output / "main/sitemap.xml", "urlset")
        self.assertIn(SITE_ORIGIN + "/preview/main/a%20%26%20b.html", urls)
        self.assertTrue(all(url.startswith(SITE_ORIGIN + "/preview/main/") for url in urls))

    def test_missing_version_fails_instead_of_publishing_an_empty_map(self):
        with self.assertRaisesRegex(RuntimeError, "invalid sitemap URL count"):
            write_sitemaps(self.output, [{"name": "missing", "url": "/moto/missing/"}])

    def test_protocol_limits_fail_explicitly(self):
        with patch("build_versions.SITEMAP_MAX_URLS", 1):
            with self.assertRaisesRegex(RuntimeError, "invalid sitemap URL count"):
                write_sitemaps(self.output, self.versions)
        with patch("build_versions.SITEMAP_MAX_BYTES", 1):
            with self.assertRaisesRegex(RuntimeError, "sitemap exceeds 50 MB"):
                write_sitemaps(self.output, self.versions)


if __name__ == "__main__":
    unittest.main()
