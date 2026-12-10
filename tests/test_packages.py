"""Checks the repository layout: every package imports, and none imports across a boundary.

    lib     -> lib only (shared by everyone)
    client  -> lib       (runs on the Pis)
    server  -> lib
    tools   -> lib, server
Nothing imports tools. Tests and main.py may import anything.
"""

import ast
import importlib
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
ALLOWED = {
    "lib": {"lib"},
    "client": {"lib", "client"},
    "server": {"lib", "server"},
    "tools": {"lib", "server", "tools"},
}
PACKAGE_NAMES = [
    "client",
    "lib",
    "tests.generators",
    "tools",
    "tools.calib",
    "server.ingest",
    "server.sync",
    "server.segment",
    "server.detect",
    "server.fuse",
    "server.contact",
    "server.judge",
    "server.publish",
    "server.calib",
]


def internal_imports(path: pathlib.Path) -> set[str]:
    """Top-level project packages a file imports, lazy imports inside functions included."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found & ALLOWED.keys()


class PackageLayoutTest(unittest.TestCase):
    def test_every_package_imports(self):
        for package_name in PACKAGE_NAMES:
            with self.subTest(package=package_name):
                importlib.import_module(package_name)

    def test_no_import_crosses_a_boundary(self):
        for package, allowed in ALLOWED.items():
            for path in (ROOT / package).rglob("*.py"):
                with self.subTest(file=str(path.relative_to(ROOT))):
                    self.assertLessEqual(internal_imports(path), allowed)


if __name__ == "__main__":
    unittest.main()
