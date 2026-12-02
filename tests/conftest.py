import pytest

from edge_agent.tools.builtin import build_registry


@pytest.fixture
def registry(tmp_path):
    return build_registry(tmp_path / "workspace")
