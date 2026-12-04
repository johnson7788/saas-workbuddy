# SAG2：本地文献的 embedding-free 多跳检索

这条分支把 SAG2 接进 pi 的插件/技能体系，解决一个具体问题：**工作区里的论文、笔记和 PDF，
怎么在不建向量库、不跑 embedding 的前提下，被 agent 检索并引用到原文。**

## 组成

| 位置 | 作用 |
|---|---|
| `packages/pi-sag2/` | 核心库：分块、SQLite FTS5 索引、BM25、决策模型评分、词项扩展；可独立 CLI 使用 |
| `plugins/sag2/` | harness 插件：`sag2_index` / `sag2_search` / `sag2_status` + `/sag2-index` |
| `template/skills/sag2/SKILL.md` | 教 agent 什么时候用、怎么引用、多跳怎么追 |

## 流程

```text
文档（md/txt/pdf）
  │  分块：标题路径 + 句子边界 + 行号/页码
  ▼
SQLite FTS5（标题 / 标题路径 / 正文，jieba 分词）
  │  BM25 取前 100 个候选
  ▼
决策模型（/systemone，noul）判断“是否答案链上的一环”
  │  取前 10 个种子，抽词项
  ▼
逐词项检索未访问段落 → 合并 → 再评分（最多 2 轮）
  ▼
最终重排 → 返回原文段落 + path#Lx / path#pN
```

索引阶段 0 次模型调用；查询阶段才有决策模型成本。没有配置 `SAG2_BASE_URL` 时降级为
BM25-only，结果里会明确写 `降级：...`。

## 配置

```dotenv
SAG2_BASE_URL=https://your-gateway/v1/systemone
SAG2_MODEL=qwen-decision
SAG2_API_KEY=sk-...
```

`SAG2_BASE_URL` 可以写到 `/v1`，代码会补 `/systemone`；也可以直接写完整的 `/systemone`。
`qwen-decision` 是本次实验使用的内部端点；官方论文用的是 `typesafe/jev-1.13`，两者指标不能
直接等同。

## 在 harness 里用

1. 管理员在插件页安装/启用 **SAG2 本地文献检索**；
2. 给应用绑定 `sag2` 技能（或直接把 skill 放进 agent 的 `skills/`）；
3. 对话里直接说“先索引 `docs/`，再回答问题”，agent 会调用 `sag2_index` / `sag2_search`。

也可以手动触发：

```
/sag2-index docs
```

## CLI

```bash
uv run python -m pi_sag2 index docs --rebuild
uv run python -m pi_sag2 search "药物 A 通过什么通路影响增殖？" --top-k 10
uv run python -m pi_sag2 stats
```

`--json` 输出逐段结果，便于接入评测脚本。

## 与论文的实验对照

本仓库的复现结果（详见分支说明/实验报告）：

| 数据集 | 本次 R@10 | 论文 R@10 | Δ |
|---|---:|---:|---:|
| MuSiQue | 84.82 | 86.62 | −1.80 |
| 2WikiMultiHopQA | 97.35 | 97.43 | −0.08 |
| HotpotQA | 98.90 | 99.00 | −0.10 |

HotpotQA 上与 ChromaDB+BGE 纯向量的对照：SAG2 R@10 98.90 vs 92.95，AE@10 97.90 vs 86.90。
MuSiQue 的 1.80 点差距主要来自本次用 `qwen-decision` 替代官方 JEV；BM25 基线与论文逐点对齐。
这些数字是基准复现，不是本插件在任意工作区语料上的承诺。

## 边界

- **PDF**：`pypdf` 只做文本层抽取；扫描件、双栏、表格会丢结构。正式文献库建议先用
  Docling/GROBID 转 Markdown，再让 SAG2 索引。
- **中文 + 英文论文**：jieba 解决中文分词，但 BM25 不做跨语言语义匹配；中文问题查英文论文
  需要查询翻译或再加一路 dense 检索。
- **决策模型**：没有 endpoint 时是 BM25-only；有 endpoint 但超时/限流时自动降级，并在结果
  顶部标注，不静默伪装。
- **索引隔离**：每个工作区一个 `.pi/sag2/index.sqlite`；跨租户不共享。
