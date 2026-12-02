# 采购知识库 RAG 服务

基于采购业务场景构建的 RAG（检索增强生成）知识库问答服务。
技术栈：**Python + FastAPI + Chroma + DeepSeek（OpenAI 兼容协议）**。

核心链路手写实现（不经框架魔法），每一层都可独立替换和讲解：

```
文档上传 → 解析(loaders) → 切分(chunking) → 向量化(embeddings)
        → 入库(store) → 检索 → Prompt 组装 → LLM 生成(rag)
```

## 项目结构

```
procurement-rag/
├── app/
│   ├── main.py         # FastAPI 入口：/ingest /ask /search /health
│   ├── config.py       # 配置集中管理（.env）
│   ├── loaders.py      # 文档解析：txt/md/pdf/docx → 纯文本
│   ├── chunking.py     # 切分：Markdown 按标题切 + 长文本滑窗兜底
│   ├── embeddings.py   # Embedding 调用（批量、分批）
│   ├── store.py        # Chroma 向量库封装（增删查）
│   ├── ingest.py       # 入库流水线（幂等：同源文档先删后写）
│   └── rag.py          # 检索 + Prompt 组装 + 生成（带来源引用）
├── scripts/
│   └── ingest_docs.py  # 命令行批量入库
├── docs/               # 知识库文档（含采购流程示例）
├── data/chroma/        # 向量库持久化目录（运行后生成）
├── requirements.txt
└── .env.example        # 配置模板，复制为 .env 填入 API Key
```

## 快速开始

### 1. 安装依赖

```bash
cd procurement-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入两个 Key：
# LLM_API_KEY   → DeepSeek 开放平台（platform.deepseek.com）
# EMBED_API_KEY → 阿里百炼（bailian.console.aliyun.com，有免费额度）
```

### 3. 批量入库示例文档

```bash
python -m scripts.ingest_docs
# 输出: [完成] sample_采购流程知识库.md: 切分 N 块
```

### 4. 启动服务

```bash
uvicorn app.main:app --reload --port 8000
# Swagger 文档: http://localhost:8000/docs
```

### 5. 提问测试

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "退货金额超过多少需要财务总监加签？"}'

# 返回示例：
# {
#   "answer": "单笔退货金额超过 2 万元的，需财务总监加签。……\n来源：[1] sample_采购流程知识库.md｜采购流程 > 退货退款",
#   "sources": [{"source": "sample_采购流程知识库.md", "section": "采购流程 > 退货退款", "distance": 0.21}]
# }
```

上传自己的文档：

```bash
curl -X POST http://localhost:8000/ingest -F "file=@你的采购SOP.pdf"
```

## 设计要点

| 设计决策 | 理由 |
|---|---|
| 按标题切分文档，metadata 记录章节路径 | 采购 SOP 的语义边界就是章节；引用出处可核对，业务敢用 |
| 长文本滑窗切分带 50 字 overlap | 防止跨段问题（审批链跨章节）被切断 |
| 同源文档入库前先删后写 | 幂等，重复推送不产生脏数据（与接口幂等设计同思路） |
| temperature=0.1 + 强制"资料没有就说没有" | 问答要确定性，宁可说不知道，不可编造 |
| /search 只检索不生成的调试接口 | 先保证检得准，再谈答得好 |
| 核心链路手写、按层封装 | 每层可独立替换：换 pgvector 只改 store.py，换模型只改 config |

## 生产化演进路线

1. **异步化**：ingest 从 BackgroundTasks 换成 RabbitMQ 消费者（文档多、解析慢时）。
2. **向量库升级**：Chroma → PostgreSQL + pgvector（复用 SQL 运维经验），或 Milvus（大规模）。
3. **混合检索**：SKU 编号、错误码等关键词检索向量召回不准，加 BM25（Elasticsearch 8 kNN）双路召回 + RRF 融合 + rerank。
4. **检索质量评估**：标注 20-50 条问题-标准出处对，算召回率，让优化有数据依据。
5. **权限隔离**：按部门/角色过滤 metadata，不同用户只见自己业务域的知识。
