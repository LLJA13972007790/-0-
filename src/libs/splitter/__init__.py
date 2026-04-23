"""分割器抽象层和工厂类。"""

from src.libs.splitter.base_splitter import BaseSplitter, SplitResult
from src.libs.splitter.splitter_factory import SplitterFactory

__all__ = ["BaseSplitter", "SplitResult", "SplitterFactory"]