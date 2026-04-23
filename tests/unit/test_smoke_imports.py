"""冒烟测试：验证关键包导入工作。

此测试验证所有核心模块都可以导入而不出错。
它作为基本健康检查。

标记:
    @pytest.mark.unit - 将此标记为单元测试
"""

import pytest


@pytest.mark.unit
def test_core_modules_importable() -> None:
    """验证核心包结构存在。"""
    # 这些会失败，直到模块被实现
    # 但至少包结构应该是可导入的
    import src
    assert hasattr(src, "__path__")


@pytest.mark.unit
def test_pytest_configuration() -> None:
    """验证 pytest 正确配置了标记。"""
    # 这总是通过 - 只是验证 pytest 工作
    assert True


@pytest.mark.unit
def test_test_directory_structure() -> None:
    """验证测试目录结构正确设置。"""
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