"""Clinical Decision Support core library.

Layer entry points live in the `dayN_*.py` scripts at the project root; this
package holds the reusable pieces they compose.
"""

__all__ = [
    "chunk", "corpus", "download", "embed", "logging_utils",
    "parse", "schemas", "vectorstore", "verify",
]
