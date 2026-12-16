"""NLP_Lab: independent scientific text and procedural analysis."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nlp-lab")
except PackageNotFoundError:
    # A source checkout can be inspected before it is installed.
    __version__ = "0.0.2"

__all__ = ["__version__"]
