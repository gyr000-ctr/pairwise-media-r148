# ballisticlead

## 题面（可直接粘贴）

提前量（二次方程求交 + 迭代收敛 + 多目标最优）。约束：必须解目标匀速运动的提前量二次方程，提前点与解析式 ≤1e-9；无解（追不上）必须返回 None（可测）；迭代法必须单调收敛到解析解（可测）；多目标必须按命中时间排序（可测）；1 万次求解不超过 500 ms；非法弹速与非法目标速度可区分报错。 工作目录为仓库内的 ballisticlead/。 验收：cd ballisticlead && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd ballisticlead && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
