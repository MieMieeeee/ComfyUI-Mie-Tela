"""Texts that only the ComfyUI frontend shows, checked for every released node."""
import json
from pathlib import Path
import re
import unittest

from _comfy_stubs import load_plugin_module

LOCALES = Path(__file__).resolve().parents[1] / "locales"
# The interface languages of ComfyUI frontend 1.62.3. It looks up node texts in the folder of the selected
# language only, without a fallback to "en". Our controls are in English, so all folders hold the same names.
LANGUAGES = ["ar", "en", "es", "fa", "fr", "he", "it", "ja", "ko", "pt-BR", "ru", "tr", "zh", "zh-TW"]


def suboptions(inputs, parent=""):
    """Yield the lookup key and the input for everything inside a DynamicCombo option, nested ones included."""
    for item in inputs or ():
        key = parent + item.id
        if parent:
            yield key, item
        for option in item.get("options") or ():
            if isinstance(option, dict):
                yield from suboptions(option["inputs"], key + "_")


def message(text):
    """Quote what the frontend's message compiler (vue-i18n) would interpret."""
    return re.sub(r"[@${}|%]", r"{'\g<0>'}", text.replace("\\", "\\\\"))


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError(f"Duplicate key in {[key for key, _ in pairs]}")
    return dict(pairs)


class NodeTextTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        extension = load_plugin_module("__init__").TelaExtension()
        self.schemas = [node.define_schema() for node in await extension.get_node_list()]

    def test_every_language_keeps_the_names_of_suboptions(self):
        # The frontend replaces the display name of a sub-option with its id. Sub-options without a
        # display name show their id anyway, like every other input, and need no entry.
        expected = {}
        for schema in self.schemas:
            names = {}
            for key, item in suboptions(schema.inputs):
                name = item.get("display_name")
                self.assertEqual(names.setdefault(key, name), name, f"{schema.node_id}: two names for {key}")
            self.assertFalse(names.keys() & {item.id for item in schema.inputs or ()},
                             f"{schema.node_id}: the entry would also rename a top-level input")
            if entries := {key: {"name": message(name)} for key, name in names.items() if name}:
                expected[schema.node_id] = {"inputs": entries}
        self.assertEqual(expected["MieTelaRuntimeSettingsV2"]["inputs"]["gpu_limit_percent"],
                         {"name": "Limit ({'%'})"})
        self.assertEqual(sorted(path.name for path in LOCALES.iterdir()), LANGUAGES)
        for language in LANGUAGES:
            with self.subTest(language=language):
                text = (LOCALES / language / "nodeDefs.json").read_text(encoding="utf-8")
                self.assertEqual(json.loads(text, object_pairs_hook=unique), expected)

    def test_every_current_node_has_a_description(self):
        self.assertEqual([schema.node_id for schema in self.schemas
                          if not schema.is_deprecated and not schema.description.strip()], [])

    def test_guidance_tooltip_names_every_stage(self):
        # The stages of apply_guidance() in Tela's native/src/models/h3/options.cpp.
        inputs = next(schema.inputs for schema in self.schemas if schema.node_id == "MieTelaGuidanceSettings")
        tooltip = next(item["tooltip"] for item in inputs if item.id == "guidance")
        for stage in ("linear", "zero-star", "apg", "tcfg", "norm"):
            self.assertRegex(tooltip, rf"\b{stage}\b")
