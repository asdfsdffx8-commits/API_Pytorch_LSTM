# utils/path_utils.py
import os
from pathlib import Path

class ProjectPath:
    """
    项目路径工具类，用于获取项目根目录等常用路径。
    假设项目根目录名为 'Stock-Algorithm-Python'
    """

    PROJECT_ROOT_NAME = "MyStockLSTM"

    @classmethod
    def get_project_root(cls) -> Path:
        """
        从当前文件向上递归查找，直到找到项目根目录。
        :return: 项目根目录的 Path 对象
        :raises FileNotFoundError: 如果未找到项目根目录
        """
        current_path = Path(__file__).resolve()

        # 向上查找直到找到项目根目录
        while current_path.name != cls.PROJECT_ROOT_NAME:
            if current_path.parent == current_path:  # 到达根目录
                raise FileNotFoundError(f"Project root '{cls.PROJECT_ROOT_NAME}' not found.")
            current_path = current_path.parent

        return current_path

    @classmethod
    def get_project_root_str(cls) -> str:
        """
        返回项目根目录的字符串路径
        """
        return str(cls.get_project_root())

    @classmethod
    def get_abs_path(cls, *relative_path_parts) -> Path:
        """
        获取项目根目录下的某个相对路径的绝对路径
        :param relative_path_parts: 相对路径部分，如 'data', 'input.csv'
        :return: 绝对路径 Path 对象
        """
        root = cls.get_project_root()
        return root.joinpath(*relative_path_parts)

    @classmethod
    def get_abs_path_str(cls, *relative_path_parts) -> str:
        """
        获取项目根目录下的某个相对路径的绝对路径（字符串形式）
        """
        return str(cls.get_abs_path(*relative_path_parts))



    @classmethod
    def getStockDatabasePath(cls, *subpaths) -> str:
        """
        获取相对于项目根目录上一级的数据库路径
        示例: getStockDatabasePath("data", "stock.db") → D:\...\data\stock.db
        """
        root = cls.get_project_root()
        path = root / '..' / 'My-Stock' / 'data' / 'dataset'
        for part in subpaths:
            path = path / part
        return str(path.resolve())

    @classmethod
    def getStockXDataPath(cls, *subpaths) -> str:
        """
        获取相对于项目根目录上一级的数据库路径
        示例: getStockDatabasePath("data", "stock.db") → D:\...\data\stock.db
        """
        root = cls.get_project_root()
        path = root / 'zdata'
        for part in subpaths:
            path = path / part
        return str(path.resolve())