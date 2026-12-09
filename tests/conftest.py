"""Shared test setup: every test talks to a local mock endpoint, without network or key.

``mock_endpoint.MockEndpoint`` answers chat and embedding requests over HTTP on this
computer with the rule-based stand-in of ``stub_model.py``. The package has one path, the
live one, and every test runs it. Tests that need a stricter endpoint start their own.
"""

import pytest
from mock_endpoint import MockEndpoint, Rules

from pe_rag import embeddings


@pytest.fixture(autouse=True, scope="session")
def mock_endpoint(tmp_path_factory):
    """Start one permissive mock endpoint for the session and point the settings at it."""
    endpoint = MockEndpoint(Rules()).start()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LLM_BASE_URL", endpoint.base_url)
        patch.setenv("LLM_API_KEY", "test-key")
        patch.setenv("LLM_MODEL", "mock-chat")
        patch.setenv("EMBEDDING_MODEL", "mock-embedding")
        patch.setenv("LLM_REASONING_EFFORT", "none")
        # Keep the vectors of the tests out of the real cache of the repository.
        patch.setattr(embeddings, "INDEX_DIR", tmp_path_factory.mktemp("index"))
        yield endpoint
    endpoint.stop()
