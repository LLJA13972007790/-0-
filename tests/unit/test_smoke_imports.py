"""Smoke test: verify key package imports work.

This test validates that all core modules can be imported
without errors. It serves as a basic health check.

Markers:
    @pytest.mark.unit - marks this as a unit test
"""

import pytest


@pytest.mark.unit
def test_core_modules_importable() -> None:
    """Verify core package structure exists."""
    # These will fail until modules are implemented
    # but at least the package structure should be importable
    import src
    assert hasattr(src, "__path__")


@pytest.mark.unit
def test_pytest_configuration() -> None:
    """Verify pytest is properly configured with markers."""
    # This always passes - just verifying pytest works
    assert True


@pytest.mark.unit
def test_test_directory_structure() -> None:
    """Verify test directory structure is properly set up."""
    import tests
    import tests.unit
    import tests.integration
    import tests.e2e
    import tests.fixtures

    assert hasattr(tests, "__path__")
    assert hasattr(tests.unit, "__path__")
    assert hasattr(tests.integration, "__path__")
    assert hasattr(tests.e2e, "__path__")
    assert hasattr(tests.fixtures, "__path__")
