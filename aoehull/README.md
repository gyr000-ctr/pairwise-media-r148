# aoehull

## 题面（可直接粘贴）

AOE 凸包（点集凸包 + 半径外扩 + 命中判定）。约束：必须求点集凸包并按半径外扩，外扩后凸包顶点与解析式 ≤1e-9；凸包必须是简单多边形且逆时针（可测）；命中判定必须与逐点距离测试一致（≤1e-12）；少于 3 点必须退化并标记（可测）；1 万点不超过 600 ms；非法半径与非法点集可区分报错。 工作目录为仓库内的 aoehull/。 验收：cd aoehull && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd aoehull && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
