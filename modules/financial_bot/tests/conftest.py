"""
Pytest conftest for financial_bot tests.

Mocks out heavy dependencies (comet_ml, transformers, peft, etc.) that may not
be available in CI/test environments. This allows testing the cloud LLM
integration without installing GPU-specific packages.
"""

import importlib
import importlib.machinery
import sys
from types import ModuleType
from unittest.mock import MagicMock


class _MockModule(ModuleType):
    """A module that returns MagicMock for any missing attribute."""

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return MagicMock()


def _ensure_mock_module(name):
    """Create a proper mock module at the given dotted path."""
    if name in sys.modules and not isinstance(sys.modules[name], _MockModule):
        return sys.modules[name]

    mod = _MockModule(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    mod.__path__ = []
    mod.__package__ = name
    mod.__file__ = f"<mock:{name}>"
    sys.modules[name] = mod
    return mod


# Mock out heavy deps that are not needed for cloud LLM tests.
# These are GPU/ML-specific packages that the financial_bot code imports
# but which are not needed (and may be unavailable) when testing cloud LLM support.
_MOCK_MODULES = [
    "comet_ml",
    "comet_llm",
    "peft",
    "bitsandbytes",
    "scipy",
    "einops",
    "beam",
    "qdrant_client",
    "qdrant_client.models",
    "gradio",
    "unstructured",
    "unstructured.cleaners",
    "unstructured.cleaners.core",
    "psutil",
    "torch",
    "torch.cuda",
    "transformers",
    "transformers.utils",
    "transformers.utils.versions",
    "accelerate",
]

for mod_name in _MOCK_MODULES:
    _ensure_mock_module(mod_name)

# Provide passthrough functions for unstructured.cleaners.core
mock_cleaners = sys.modules["unstructured.cleaners.core"]
mock_cleaners.clean = lambda x: x
mock_cleaners.clean_extra_whitespace = lambda x: x
mock_cleaners.clean_non_ascii_chars = lambda x: x
mock_cleaners.group_broken_paragraphs = lambda x: x
mock_cleaners.replace_unicode_quotes = lambda x: x
