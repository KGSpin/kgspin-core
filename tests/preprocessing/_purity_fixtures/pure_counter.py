"""Fixture: pure byte-counter preprocessor (no I/O)."""
from kgspin_interface import PluginContext
from kgspin_interface.plugin import DocumentPlugin

__version__ = "1.0.0"


class PureCounter(DocumentPlugin):
    name = "pure_counter"
    version = "1.0.0"

    def preprocess_document(self, raw_content, context):
        return f"len={len(raw_content)}"
