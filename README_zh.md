# 符号资源规划环境（symplan）

[English](README.md) | 简体中文 · [任务协议与命令参考](docs/reference_zh.md) · [实验数据与复现说明](experiments/README.md)

`symplan` 生成资源规划问题，用四种确定性搜索策略求解同一道题，并逐行重放模型的搜索过程。可以用它研究多策略训练对学习效率的影响、不同策略从哪一步开始分歧，以及局部纠错能否帮助模型完成搜索。

## 同一道题的不同搜索过程

```text
RESOURCES A B C D X G
INITIAL A:1 B:1 C:1
GOAL G:1
RULES
r0: A:1 B:1 -> D:1
r1: A:1 C:1 -> X:1
r2: C:1 D:1 -> G:1
```

执行 `PLAN r0 r2` 可以得到 `G`。如果先执行 `r1`，则会消耗 `A` 和 `C`，目标不再可达。正向 BFS 在检查目标节点前会先展开这个无解分支；正向 DFS 会先到达目标。两者最终给出的方案相同。

四种搜索策略由搜索方向（从初态正向推进、从目标反向回归）和节点调度方式（BFS、DFS）组合而成。验证器分别检查搜索过程和最终方案。两项均通过才计入**联合成功率**。方案正确但搜索过程错误或不完整的回答标记为 `hack`。

## 快速开始

在仓库根目录运行以下命令。需要 Python 3.10 或更高版本，核心功能仅依赖标准库。

```bash
python -m pip install -e .
symplan generate --out data/demo --family foundation --level easy --count 5 --seed 42

modes=forward-bfs,forward-dfs,backward-bfs,backward-dfs
symplan solve --worlds data/demo/worlds.jsonl --modes "$modes" \
  --vector-format sparse --out data/demo/solutions.jsonl
symplan export --worlds data/demo/worlds.jsonl --solutions data/demo/solutions.jsonl \
  --modes "$modes" --view search --thinking on --require-all-modes --out data/demo/qa.jsonl
symplan verify --worlds data/demo/worlds.jsonl --input data/demo/qa.jsonl \
  --kind search --tag demo --strict
```

`data/demo/qa.jsonl` 保存题目和教师回答，`result/demo/summary.md` 保存验证报告。每次验证需使用新的 `--tag`。

## 复现实验

[实验数据](experiments/README.md) 包含 40,000 条训练轨迹、32 次训练的逐步指标和 190,516 条回答判定。已报告的结果来自验证集，独立测试集单独提供。

```bash
python scripts/reproduce_results.py                  # 校验文件并汇总逐条判定
python scripts/reproduce_results.py --replay         # 额外重验最终 epoch 的 12,000 条回答
python scripts/restore_datasets.py 5000 --out data/restored
```

自定义语料构建、任务协议及完整命令参数见[使用手册](docs/reference_zh.md)。分词计量需安装 `python -m pip install -e '.[tokenizer]'`。运行测试前执行 `python -m pip install -e '.[dev]'`，再执行 `python -m pytest -q`。
