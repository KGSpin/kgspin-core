"""Fixture: pure identity preprocessor."""
from kgspin_interface import PluginContext
from kgspin_interface.plugin import DocumentPlugin

__version__ = "1.0.0"


class PureIdentity(DocumentPlugin):
    name = "pure_identity"
    version = "1.0.0"

    def preprocess_document(self, raw_content, context):
        return raw_content.decode("utf-8", errors="replace")
