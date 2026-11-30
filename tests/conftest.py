from __future__ import annotations

from typing import Any

import pytest

from app.services.catalog_client import CatalogClient
from app.services.search_engine import HybridSearchEngine, TfidfScorer
from app.tools import build_tools


@pytest.fixture(scope="session")
def catalog() -> CatalogClient:
    return CatalogClient()


@pytest.fixture(scope="session")
def engine(catalog) -> HybridSearchEngine:
    # TF-IDF keeps the suite fast and model-free; MiniLM is covered by the eval.
    rows = catalog.all()
    return HybridSearchEngine(rows, semantic=TfidfScorer(rows))


@pytest.fixture(scope="session")
def tools(catalog, engine) -> dict[str, Any]:
    return {t.name: t for t in build_tools(catalog, engine)}
