# SAG2 本地文献检索插件

把工作区里的 Markdown / 文本 / PDF 建成一个 SQLite FTS5 索引，查询时用 BM25 召回候选，
再由决策模型判断“这段是否提供答案链上的一环”，并做最多两轮词项扩展。返回的是原文段落和
`path#Lx` / `path#pN` 引用，不是生成式摘要。

## 工具

| 工具 | 用途 |
|---|---|
| `sag2_index` | 建立/更新索引；`paths` 选目录，`rebuild` 全量重建 |
| `sag2_search` | 检索；返回 `[n] path#Lx` + 原文片段 + 分数 |
| `sag2_status` | 查看文档数、片段数、索引大小 |

命令：`/sag2-index docs`。

## 配置

| 配置 | 环境变量 | 说明 |
|---|---|---|
| `dbPath` | — | 默认 `.pi/sag2/index.sqlite` |
| `baseUrl` | `SAG2_BASE_URL` | 决策模型端点；留空则 BM25-only |
| `model` | `SAG2_MODEL` | 默认 `qwen-decision` |
| `apiKey` | `SAG2_API_KEY` | Bearer token |
| `topK` / `candidateK` / `maxHops` | — | 检索预算 |
| `bm25Fusion` | `SAG2_BM25_FUSION` | 最终排序的 BM25 排名融合权重，默认 1.0；0 为纯 JEV |

决策端点的请求形状与 SAG2 论文的 `noul` 协议一致：`state` + `questions`，返回
`answers[candidate_id].noul ∈ [0,1]`。端点不可达或返回错误时，工具会降级为 BM25，并在结果
顶部明确写 `降级：...`，不会静默假装是完整 SAG2。

## 边界

- PDF 用 `pypdf` 抽文本，扫描件/复杂版面效果有限；正式文献库建议先 Docling/GROBID 转 Markdown。
- 索引不跨工作区共享；每个租户/工作区一个 `.pi/sag2/index.sqlite`。
- 中文查询依赖 jieba 分词；英文论文 + 中文问题仍建议做查询翻译或混合检索。
