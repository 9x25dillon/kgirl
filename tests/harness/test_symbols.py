"""Offline tests for agent_service.symbols (kgirl_patch_symbol / Mind's edit_symbol). No model, no network."""

import ast
import tempfile
import unittest
from pathlib import Path

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.agent_service.symbols import SymbolError, find_symbols, replace_symbol


class PythonSymbolTests(unittest.TestCase):
    SRC = ("import os\n\n\nclass Box:\n    @staticmethod\n    def make():\n        return Box()\n\n"
           "    async def fill(self, n):\n        return n\n\n\ndef top():\n    return {'a': 1}\n")

    def test_qualified_names_and_spans(self):
        spans = {s.qualname: (s.start, s.end) for s in find_symbols(self.SRC, "m.py")}
        self.assertEqual(spans, {"Box": (4, 10), "Box.make": (5, 7), "Box.fill": (9, 10), "top": (13, 14)})

    def test_decorator_is_part_of_the_span_and_indent_is_restored(self):
        out = replace_symbol(self.SRC, "m.py", "Box.make", "@classmethod\ndef make(cls):\n    return cls()\n")
        self.assertIn("    @classmethod\n    def make(cls):\n        return cls()\n\n    async def fill", out)
        self.assertNotIn("staticmethod", out)
        ast.parse(out)

    def test_text_outside_the_span_is_untouched(self):
        out = replace_symbol(self.SRC, "m.py", "top", "def top():\n    return {}\n")
        self.assertEqual(out[:self.SRC.index("def top")], self.SRC[:self.SRC.index("def top")])

    def test_refusals(self):
        with self.assertRaisesRegex(SymbolError, "not found.*did you mean Box.make"):
            replace_symbol(self.SRC, "m.py", "make", "def make():\n    pass\n")
        with self.assertRaisesRegex(SymbolError, "does not parse"):
            replace_symbol(self.SRC, "m.py", "top", "def top(:\n")
        with self.assertRaisesRegex(SymbolError, "ambiguous"):
            replace_symbol("def f():\n    pass\n\n\ndef f():\n    pass\n", "m.py", "f", "def f():\n    return 1\n")
        with self.assertRaisesRegex(SymbolError, "empty"):
            replace_symbol(self.SRC, "m.py", "top", "  \n")
        with self.assertRaisesRegex(SymbolError, "supports Python and JS/TS"):
            replace_symbol("x", "m.rb", "x", "y")


class JsTsSymbolTests(unittest.TestCase):
    def test_strings_comments_templates_and_regex_do_not_confuse_braces(self):
        src = ("function a(s) {\n  // }}} not code\n  const t = `${s.replace(/[{}]/g, '')}}`;\n"
               "  return '{' + t + \"}\";\n}\n\nfunction b() {\n  return 2;\n}\n")
        self.assertEqual({s.qualname: (s.start, s.end) for s in find_symbols(src, "m.js")},
                         {"a": (1, 5), "b": (7, 9)})
        out = replace_symbol(src, "m.js", "a", "function a(s) {\n  return s;\n}\n")
        self.assertEqual(out, "function a(s) {\n  return s;\n}\n\nfunction b() {\n  return 2;\n}\n")

    def test_class_methods_consts_and_ts_types(self):
        src = ("export class Q<T> {\n  private items: T[] = [];\n\n  public push(x: T): void {\n    this.items.push(x);\n"
               "  }\n\n  get size(): number {\n    return this.items.length;\n  }\n}\n\n"
               "export const make = <T,>(): Q<T> => {\n  return new Q<T>();\n};\n")
        names = {s.qualname for s in find_symbols(src, "m.ts")}
        self.assertTrue({"Q", "Q.push", "Q.size", "make"} <= names)
        out = replace_symbol(src, "m.ts", "Q.push", "public push(x: T): void {\n  this.items.unshift(x);\n}\n")
        self.assertIn("  public push(x: T): void {\n    this.items.unshift(x);\n  }\n", out)

    def test_unbalanced_result_is_refused(self):
        with self.assertRaisesRegex(SymbolError, "unbalanced"):
            replace_symbol("function a() {\n  return 1;\n}\n", "m.js", "a", "function a() {\n  return 1;\n")


class ServiceTests(unittest.TestCase):
    def test_patch_symbol_file_journals_and_undoes(self):
        from kgirl.harness.agent_service.policy import CommandPolicy
        from kgirl.harness.agent_service.workspaces import JournalStore, WorkspaceRegistry

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "proj"
            root.mkdir()
            (root / "m.py").write_text("def f():\n    return 1\n")
            journal = JournalStore(Path(td) / "journal.db")
            reg = WorkspaceRegistry(journal, CommandPolicy())
            res = reg.patch_symbol_file(root, "m.py", "f", "def f():\n    return 2\n", caller="test")
            self.assertTrue(res["applied"])
            self.assertEqual((root / "m.py").read_text(), "def f():\n    return 2\n")
            self.assertIn("-    return 1", res["diff"])
            with self.assertRaises(Exception):
                reg.patch_symbol_file(root, "m.py", "g", "def g():\n    pass\n", caller="test")
            journal.close()


if __name__ == "__main__":
    unittest.main()
