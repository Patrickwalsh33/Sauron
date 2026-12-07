"""Checks that every package in the architecture §10 layout imports."""

import importlib
import unittest

PACKAGE_NAMES = [
    "node",
    "common",
    "calib",
    "tools",
    "eval",
    "server.ingest",
    "server.sync",
    "server.segment",
    "server.detect",
    "server.fuse",
    "server.contact",
    "server.judge",
    "server.publish",
]


class PackageLayoutTest(unittest.TestCase):
    def test_every_package_imports(self):
        for package_name in PACKAGE_NAMES:
            with self.subTest(package=package_name):
                importlib.import_module(package_name)
