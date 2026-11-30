"""The only module that talks to the vendored ``CatalogService``.

``CatalogService`` is treated as a third-party API we cannot patch. The
defects this wrapper defends against are proven in
``tests/test_catalog_contract.py``:

* S5  it hands out its internal dicts by reference -> every row leaving this
      module is a deep copy, so callers can never corrupt the catalog.
* S1  ``search(category=...)`` ignores the category -> we never call it;
      filtering happens here, on our own copy of the rows.
* S2  ``search_async`` blocks the event loop -> never used; the search engine
      does its own off-loop work.
* "Electrical" and "Electricals" are one category spelled two ways ->
      ``canonical_category`` maps them together for filtering and display.
      The raw value stays on the row.
"""

from __future__ import annotations

import copy
from functools import cached_property
from pathlib import Path
from typing import Any

from catalog import CatalogService, ProductNotFound

Product = dict[str, Any]

# Category spellings that mean the same thing. Data-driven, not query-driven:
# found by auditing list_categories(), see the contract tests.
_CATEGORY_ALIASES = {"electricals": "Electrical"}


class ProductNotFoundError(LookupError):
    """Raised when an id does not resolve to exactly one catalog row."""

    def __init__(self, product_id: str):
        super().__init__(product_id)
        self.product_id = product_id


def canonical_category(category: str | None) -> str | None:
    if category is None:
        return None
    cleaned = " ".join(category.split())
    return _CATEGORY_ALIASES.get(cleaned.casefold(), cleaned)


class CatalogClient:
    """Read-only, copy-on-read access to the catalog."""

    def __init__(self, service: CatalogService | None = None, *, products_path: str | Path | None = None):
        self._svc = service or CatalogService(products_path)

    # Snapshot taken once: the backend is static for the life of the process.
    @cached_property
    def _rows(self) -> tuple[Product, ...]:
        return tuple(copy.deepcopy(self._svc.all_products()))

    @cached_property
    def _ids_casefolded(self) -> dict[str, str]:
        return {r["id"].casefold(): r["id"] for r in self._rows}

    def all(self) -> list[Product]:
        """Every product, deep-copied, in file order."""
        return copy.deepcopy(list(self._rows))

    def resolve_id(self, product_id: Any) -> str:
        """Map user/model input to a real id (trimmed, case-insensitive).

        Raises ProductNotFoundError instead of the backend's KeyError subclass,
        so a bare ``except KeyError`` elsewhere cannot swallow it by accident.
        """
        if not isinstance(product_id, str) or not product_id.strip():
            raise ProductNotFoundError(str(product_id))
        real = self._ids_casefolded.get(product_id.strip().casefold())
        if real is None:
            raise ProductNotFoundError(product_id.strip())
        return real

    def get(self, product_id: Any) -> Product:
        """One product, deep-copied. Raises ProductNotFoundError."""
        real = self.resolve_id(product_id)
        try:
            return copy.deepcopy(self._svc.get_product(real))
        except ProductNotFound:  # pragma: no cover - resolve_id already checked
            raise ProductNotFoundError(real) from None

    def exists(self, product_id: Any) -> bool:
        try:
            self.resolve_id(product_id)
            return True
        except ProductNotFoundError:
            return False

    def categories(self) -> list[str]:
        """Distinct categories after merging spelling variants."""
        return sorted({canonical_category(r["category"]) for r in self._rows})

    def filter_ids_by_category(self, category: str) -> set[str]:
        """Ids whose canonical category equals the canonical form of ``category``."""
        wanted = canonical_category(category).casefold()
        return {r["id"] for r in self._rows if canonical_category(r["category"]).casefold() == wanted}
