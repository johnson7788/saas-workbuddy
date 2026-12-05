# SAG2 文献助手

内置应用 `sag2`，两个模式：

| 模式 | 用途 |
|---|---|
| 文献检索 | 从本地语料找证据、回答并逐条引用 `path#Lx` |
| 证据综述 | 跨文献对比结论/实验条件，单列矛盾证据和证据缺口 |

应用声明依赖插件 `sag2`，并绑定同名技能。安装插件后即可在应用里直接问文献问题。

## 默认数据

插件自带 MuSiQue 1,000 题实验用的 11,656 段语料（`plugins/sag2/seed/musique_corpus.json.gz`）。
索引为空时，第一次 `sag2_search` 会自动建立这份种子索引，所以应用开箱即可用；引用形如
`musique/123#L1`。种子只含 corpus，不含题目和 gold，避免把评测标签带进产品。

要换成自己的工作区文献：

```
/sag2-index docs
```

或在对话里让 agent 调用 `sag2_index paths=["docs"] rebuild=true`。索引落在当前工作区的
`.pi/sag2/index.sqlite`，已被 gitignore。

## 配置

`SAG2_BASE_URL` / `SAG2_MODEL` / `SAG2_API_KEY` 填决策模型端点；不填则 BM25-only（结果顶部会写
`降级`）。模型、分块、跳数等参数见 `plugins/sag2/plugin.json`。

## 验证

分支里的 `scripts/eval_sag2_musique.py` 用同一套 `pi_sag2` 重建 MuSiQue 索引并跑官方 1,000 题
（可 `--limit 50/200` 先抽样），输出 R@k / AE@k 和逐题结果。前 100 题回归：R@10 84.83 vs 官方 84.83，AE@10 65.0 vs 65.0，0 题降级；
前 200 题 R@10 83.29 vs 84.58、AE@10 64.5 vs 64.5。
