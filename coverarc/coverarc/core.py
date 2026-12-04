"""coverarc 核心 API（初始未实现，仅标准库）。"""


class CoverArc:
    def __init__(self, fov):
        """构造"""
        raise NotImplementedError

    def arcs(self, p, covers):
        """弧段"""
        raise NotImplementedError

    def coverage(self, p, covers):
        """覆盖度"""
        raise NotImplementedError
