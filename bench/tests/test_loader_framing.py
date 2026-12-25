"""Synthetic tests for physical JSONL record framing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from bench.loaders import load_family


def _row(input_text, source_id):
    return {
        "family": "sst2",
        "task_type": "evaluation",
        "input": input_text,
        "gold_answer": "positive",
        "gold_option_set": ["negative", "positive"],
        "source_id": source_id,
        "source_split": "validation",
    }


class JsonlFramingTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.fixture = Path(scratch.name) / "sst2.jsonl"

    def load_payload(self, payload):
        self.fixture.write_bytes(payload.encode("utf-8"))
        return load_family("sst2", self.fixture.parent)

    def test_literal_and_escaped_unicode_separators_across_records(self):
        for separator in ("\u2028", "\u2029", "\u0085"):
            for newline in ("\n", "\r\n"):
                with self.subTest(separator=hex(ord(separator)), newline=repr(newline)):
                    literal = _row(f"left{separator}right", "literal")
                    escaped = _row(f"top{separator}bottom", "escaped")
                    payload = newline.join(
                        [
                            json.dumps(literal, ensure_ascii=False),
                            " \t",
                            json.dumps(escaped, ensure_ascii=True),
                            "",
                            "",
                        ]
                    )
                    self.assertEqual(self.load_payload(payload), [literal, escaped])

    def test_escaped_unicode_without_final_newline(self):
        row = _row("a\u2028b\u2029c\u0085d", "no-final-newline")
        self.assertEqual(self.load_payload(json.dumps(row)), [row])

    def test_malformed_physical_record_is_rejected(self):
        payload = json.dumps(_row("synthetic", "valid")) + "\n\n{bad json}\n"
        with self.assertRaises(json.JSONDecodeError):
            self.load_payload(payload)
