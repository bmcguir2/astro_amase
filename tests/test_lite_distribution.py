"""Check the upload notebook, its pinned analysis source, and the public entry link."""
import ast
from base64 import b64decode
from contextlib import redirect_stdout
import csv
import gzip
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tokenize import COMMENT, generate_tokens
from types import ModuleType
from urllib.parse import urlsplit
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MAIN = "downloads/AstroAmase_Lite_Integrated.ipynb"
COLAB = "https://colab.research.google.com/github/bmcguir2/astro_amase/blob/astroamase-lite/docs/" + MAIN


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for name in ("href", "src"):
            if name in attrs:
                self.urls.append((tag, attrs[name]))


def setup_constants(cell):
    """Read embedded records without installing or executing notebook code."""
    return {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse("".join(cell["source"])).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"ENGINE_RECORD", "ENGINE_BASE64", "ENGINE_SHA",
                                  "PUBLIC_RECIPES", "NATIVE_RECIPE", "PUBLIC_RECIPE", "FIT_SOURCE",
                                  "WORKFLOW_SOURCE", "REGISTRY_SOURCE", "RECIPE_SOURCE", "CENSUS_SOURCE",
                                  "CENSUS_FORMATS", "CENSUS_HELPER_SHA", "CENSUS_RECIPE"}
    }


class LiteDistribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.editions = json.loads((DOCS / "editions.json").read_bytes())
        cls.notebooks = {name: json.loads((DOCS / name).read_bytes()) for name in cls.editions}
        cls.main = cls.notebooks[MAIN]

    def test_every_published_notebook_is_listed_and_clean(self):
        shipped = {p.relative_to(DOCS).as_posix() for p in (DOCS / "downloads").rglob("*.ipynb")}
        self.assertEqual(shipped, self.editions.keys())
        for name, notebook in self.notebooks.items():
            with self.subTest(notebook=name):
                raw = (DOCS / name).read_bytes()
                self.assertEqual(len(raw), self.editions[name]["bytes"])
                self.assertEqual(sha256(raw).hexdigest(), self.editions[name]["sha256"])
                self.assertEqual(notebook["nbformat"], 4)
                ids = [cell["id"] for cell in notebook["cells"]]
                self.assertEqual(len(ids), len(set(ids)))
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell["outputs"], [])
                        self.assertIsNone(cell["execution_count"])
                        ast.parse("".join(cell["source"]))

    def test_advanced_editions_use_the_same_verified_engine_and_pinned_recipes(self):
        engine_hashes = set()
        for name, notebook in self.notebooks.items():
            if name == MAIN:
                continue
            with self.subTest(notebook=name):
                setup = next(c for c in notebook["cells"] if c["id"] == "setup-environment")
                assets = setup_constants(setup)
                record = assets["ENGINE_RECORD"]
                engine = b64decode(assets["ENGINE_BASE64"], validate=True)
                self.assertEqual(sha256(engine).hexdigest(), assets["ENGINE_SHA"])
                self.assertEqual(assets["ENGINE_SHA"], record["sha256"])
                engine_hashes.add(assets["ENGINE_SHA"])
                with ZipFile(BytesIO(engine)) as bundle:
                    self.assertIsNone(bundle.testzip())
                    self.assertCountEqual(bundle.namelist(), [*record["source_files"], "licenses/molsim-LICENSE"])
                    self.assertEqual(bundle.read("licenses/molsim-LICENSE"), (ROOT / "licenses/molsim-GPL-3.0.txt").read_bytes())
                    for path, digest in record["source_files"].items():
                        payload = bundle.read(path)
                        self.assertEqual(sha256(payload).hexdigest(), digest, path)
                for spec in [*assets["PUBLIC_RECIPES"].values(), assets["NATIVE_RECIPE"]]:
                    payload = b64decode(spec["blob"], validate=True)
                    self.assertEqual(sha256(payload).hexdigest(), spec["sha256"])
        self.assertEqual(engine_hashes, {"8c44db471949248bf1ce3381d95f0c2a6e9e0760fca351bfb1023c014176732f"})

    def test_upload_contains_current_engine_and_census_recipe(self):
        quick = setup_constants(next(c for c in self.main["cells"] if c["cell_type"] == "code"))
        advanced = self.notebooks["downloads/AstroAmase_Lite_Advanced.ipynb"]
        reference = setup_constants(next(c for c in advanced["cells"] if c["id"] == "setup-environment"))
        for name in ("WORKFLOW_SOURCE", "FIT_SOURCE", "REGISTRY_SOURCE", "RECIPE_SOURCE"):
            self.assertEqual(quick[name], reference[name], name)
        self.assertEqual(quick["PUBLIC_RECIPE"], reference["PUBLIC_RECIPES"]["Draft 02 general"])
        recipe = quick["CENSUS_RECIPE"]
        payload = b64decode(recipe["blob"], validate=True)
        self.assertEqual(sha256(payload).hexdigest(), recipe["sha256"])
        self.assertEqual(recipe["sha256"], self.editions[MAIN]["census_recipe_sha256"])
        instructions = json.loads(gzip.decompress(payload))
        self.assertEqual(instructions["format"], "astroamase-census-v1")
        entries = instructions["entries"]
        by_identity = {e["identity_id"] for e in entries}
        self.assertTrue({"mol:CH3OH", "mol:HCOOCH3", "mol:CH3OCH3"} <= by_identity)
        with (DOCS / "downloads/census/coverage.csv").open(newline="", encoding="utf-8") as handle:
            coverage = list(csv.DictReader(handle))
        self.assertEqual(len(coverage), len({row["identity"] for row in coverage}))
        included = {row["identity"] for row in coverage if row["default_search"] == "Included"}
        self.assertTrue(by_identity <= included)
        self.assertTrue(all(bool(row["catalog_entries"]) == (row["identity"] in included)
                            for row in coverage))
        self.assertEqual(len(entries), len({(e["source"], e["storage_tag"]) for e in entries}))
        prefix = "https://raw.githubusercontent.com/bmcguir2/astro_amase/astroamase-lite/"
        for e in entries:
            self.assertNotIn("local_path", e)
            for url in (e["url"], e.get("mirror_gzip_url", "")):
                if url.startswith(prefix):
                    blob = (ROOT / url[len(prefix):]).read_bytes()
                    if url.endswith(".gz"):
                        blob = gzip.decompress(blob)
                    self.assertEqual(len(blob), e["bytes"], url)
                    self.assertEqual(sha256(blob).hexdigest(), e["sha256"], url)
        helpers = {"census_runtime.py": quick["CENSUS_SOURCE"], **quick["CENSUS_FORMATS"]}
        self.assertEqual({name: sha256(source.encode()).hexdigest() for name, source in helpers.items()},
                         quick["CENSUS_HELPER_SHA"])
        for source in helpers.values():
            ast.parse(source)
        engine = b64decode(quick["ENGINE_BASE64"], validate=True)
        record = quick["ENGINE_RECORD"]
        self.assertEqual(sha256(engine).hexdigest(), quick["ENGINE_SHA"])
        self.assertEqual(quick["ENGINE_SHA"], record["sha256"])
        self.assertEqual(record["base_engine_sha256"], reference["ENGINE_SHA"])
        with ZipFile(BytesIO(engine)) as bundle:
            self.assertIsNone(bundle.testzip())
            source = {"LICENSE"} | {p.relative_to(ROOT).as_posix() for p in (ROOT / "astro_amase").rglob("*.py")}
            self.assertEqual(set(record["source_files"]), source)
            self.assertCountEqual(bundle.namelist(), [*source, "licenses/molsim-LICENSE"])
            self.assertEqual(bundle.read("licenses/molsim-LICENSE"), (ROOT / "licenses/molsim-GPL-3.0.txt").read_bytes())
            for name, digest in record["source_files"].items():
                self.assertEqual(bundle.read(name), (ROOT / name).read_bytes(), name)
                self.assertEqual(sha256(bundle.read(name)).hexdigest(), digest)

    def test_public_entry_points_launch_the_upload_notebook(self):
        page = Links()
        page.feed((DOCS / "index.html").read_text())
        self.assertIn(("a", COLAB), page.urls)
        self.assertIn(COLAB, (ROOT / "README.md").read_text())
        for tag, url in page.urls:
            parts = urlsplit(url)
            if parts.scheme:
                self.assertEqual((tag, parts.scheme), ("a", "https"), url)
                if parts.hostname == "colab.research.google.com" and "/blob/" in parts.path:
                    self.assertEqual(url, COLAB)
            elif parts.path:
                self.assertTrue((DOCS / parts.path).is_file(), url)
            elif parts.fragment:
                self.assertIn(parts.fragment, page.ids)

    def test_one_upload_action_and_no_setup_for_invalid_input(self):
        cells = [c for c in self.main["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]["metadata"].get("cellView"), "form")
        source = "".join(cells[0]["source"])
        comments = [tok.string for tok in generate_tokens(StringIO(source).readline) if tok.type == COMMENT]
        self.assertFalse(any("@param" in comment for comment in comments))
        tree = ast.parse(source)
        invocation = tree.body.pop()
        self.assertIsInstance(invocation, ast.Expr)
        self.assertEqual(invocation.value.func.id, "run_quick_upload")
        definitions = compile(tree, "upload-cell", "exec")
        call = compile(ast.Module(body=[invocation], type_ignores=[]), "upload-cell", "exec")
        cases = [({}, "No file selected"), ({"a.txt": b"", "b.txt": b""}, "one spectrum"),
                 ({"spectrum.txt": b"100 0\n100 1\n101 0\n"}, "Line 2")]
        for selection, expected_feedback in cases:
            with self.subTest(files=list(selection)):
                files = Mock()
                files.upload.return_value = selection
                google = ModuleType("google")
                colab = ModuleType("google.colab")
                colab.files = files
                google.colab = colab
                feedback = StringIO()
                # The Colab kernel supplies file_digest. These rejected uploads must never reach it.
                with patch.dict(sys.modules, {"google": google, "google.colab": colab}), \
                        patch("hashlib.file_digest", create=True, side_effect=AssertionError("Unexpected file hash")), \
                        redirect_stdout(feedback):
                    state = {}
                    exec(definitions, state)
                    setup = Mock(side_effect=AssertionError("Invalid or cancelled upload initiated setup"))
                    state["install_quick_runtime"] = setup
                    exec(call, state)
                files.upload.assert_called_once()
                files.download.assert_not_called()
                setup.assert_not_called()
                self.assertIn(expected_feedback, feedback.getvalue())


if __name__ == "__main__":
    unittest.main()
