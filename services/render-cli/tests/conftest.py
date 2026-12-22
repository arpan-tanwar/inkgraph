import os
from collections.abc import Iterator

import pytest

from inkgraph_cli.errors import GLContextError
from inkgraph_cli.executor import HeadlessRenderer


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Rewrite tests/golden/*.png from this machine's renders instead of comparing.",
    )


@pytest.fixture(scope="session")
def update_golden(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--update-golden"))


@pytest.fixture(scope="session")
def renderer() -> Iterator[HeadlessRenderer]:
    """One GL context for the whole run. Skips without a GPU, unless INKGRAPH_REQUIRE_GL is set."""
    try:
        instance = HeadlessRenderer()
    except GLContextError as error:
        if os.environ.get("INKGRAPH_REQUIRE_GL"):
            raise
        pytest.skip(str(error))
    with instance:
        yield instance
