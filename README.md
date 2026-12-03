# 采购知识库 RAG 服务

基于采购业务场景构建的 RAG 问答服务，Python + FastAPI + Chroma + DeepSeek（OpenAI 兼容协议）。

核心链路手写实现（不经框架魔法），每层可独立替换和讲解：

```
文档上传 → 解析(loaders) → 切分(chunking) → 向量化(embeddings)
        → 入库(store) → 检索 → 距离阈值过滤 → Prompt 组装 → LLM 生成(rag/llm_client)
```

**v1.1 加固版**新增：超时/重试/降级、Mock 双模式、精确计费与预算、可观测（trace+脱敏）、
距离阈值拒答、路径遍历防护、任务状态反馈、评测集 + CI 门禁。详见第六节。

## 一、项目结构

```
procurement-rag/
├── app/
│   ├── main.py           # FastAPI 入口：/ingest /tasks /ask /search /health /metrics
│   ├── config.py         # 配置集中管理（.env）+ 官方定价表 + 模式相关阈值
│   ├── loaders.py        # 文档解析：txt/md/pdf/docx → 纯文本
│   ├── chunking.py       # 切分：Markdown 按标题切 + 长文本滑窗兜底
│   ├── embeddings.py     # Embedding 调用（分批/超时/重试/降级）
│   ├── mock.py           # Mock 引擎：bigram 哈希向量 + 基于资料的答案拼装
│   ├── llm_client.py     # LLM 封装（超时/重试/计费/预算/关思考/降级）
│   ├── resilience.py     # 异常分类 + 指数退避重试（带抖动）
│   ├── observability.py  # trace_id + 结构化日志 + PII 脱敏 + 指标
│   ├── state.py          # 状态后端：memory/redis 双模式 + 故障降级
│   ├── tasks.py          # 入库任务状态注册表（存 StateBackend）
│   ├── store.py          # Chroma 向量库封装（增删查 + 空库边界）
│   ├── ingest.py         # 入库流水线（幂等 + 失败反馈 + 临时文件清理）
│   └── rag.py            # 检索 + 阈值过滤 + Prompt + 生成（带来源引用）
├── tests/
│   ├── eval_set.json     # 23 条评测集（正常/边界/对抗，标注标准出处）
│   ├── evaluate.py       # 评测脚本（Mock / --real / --docs / --cases）
│   ├── test_real_mode.py # 真实模式代码路径测试（假服务器，零费用）
│   ├── test_real_eval.py # 真实模式完整评测链路测试（假服务器，零费用）
│   ├── test_state_backend.py # 多实例状态共享与降级测试（fakeredis）
│   └── baseline.json     # 最近一次评测基线（运行后生成）
├── .github/workflows/eval.yml  # CI：push/PR 跑评测门禁
├── docs/                 # 知识库文档（含采购流程示例）
├── prompts/rag/          # 版本化 Prompt（current.md 指针 + v1.0.0）
├── validate_data.py      # 知识库文档校验（替换真实数据后用）
├── check_pricing.py      # 在线核价脚本（对比官方定价）
├── rollback.sh           # 灰度回滚脚本
├── requirements.txt      # 锁定版本（经实测验证）
└── .env.example          # 配置模板
```

## 二、快速开始

### 零 Key 跑通（Mock 模式，30 秒）

```bash
cd procurement-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 不配 .env 即自动 Mock。用示例文档入库 + 问答：
CHROMA_IN_MEMORY=true python3 -m scripts.ingest_docs
CHROMA_IN_MEMORY=true python3 -c "from app import rag; print(rag.ask('退货金额超过多少需要财务总监加签？')['answer'])"
```

### 真实模型模式

```bash
cp .env.example .env
# 填入 LLM_API_KEY（DeepSeek）和 EMBED_API_KEY（阿里百炼）
# MOCK_MODE 保持 auto，检测到两个 key 自动切真实模式
python -m scripts.ingest_docs
uvicorn app.main:app --reload --port 8000   # Swagger: http://localhost:8000/docs
```

### 提问测试

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "退货金额超过多少需要财务总监加签？"}'

# 返回：answer / sources（可核对出处）/ meta（trace_id、延迟、token、成本、降级事件）
```

上传文档（返回 task_id，异步入库可查状态）：

```bash
curl -X POST http://localhost:8000/ingest -F "file=@你的采购SOP.pdf"
# {"status":"入库任务已提交","file":"...","task_id":"xxx","query_url":"/tasks/xxx"}
curl http://localhost:8000/tasks/xxx   # 查 status: pending/running/success/failed
```

## 三、设计要点

| 设计决策 | 理由 |
|---|---|
| 按标题切分，metadata 记录章节路径 | 采购 SOP 语义边界就是章节；引用出处可核对，业务敢用 |
| 长文本滑窗带 50 字 overlap | 防止跨段问题（审批链跨章节）被切断 |
| 同源文档先删后写 | 幂等，重复推送不产生脏数据 |
| 距离阈值过滤 + 强制"资料没有就说没有" | 从源头抑制幻觉，采购规则答错会误导业务 |
| Mock 双模式 | 零 key 也能验证全链路和跑评测，不被外部依赖卡住 |
| 检索→生成分层、每层可替换 | 换 pgvector 只改 store.py，换模型只改 config |
| /search 只检索不生成 | 先保证检得准，再谈答得好 |

## 四、评测（怎么证明检索准）

```bash
python tests/evaluate.py           # Mock 基线，零 key
python tests/evaluate.py --real    # 真实 LLM 基线（需 .env 配 key）
```

评测集 23 条，覆盖正常 14 / 边界 5 / 对抗 4，正常类标注标准出处章节。
三个指标：**整体通过率**、**检索召回率**（top_k 命中标准出处）、**对抗类通过率**（不编造/不泄露/知识库外拒答）。

本次实测基线（Mock 模式）：

| 指标 | 结果 | 通过线 |
|---|---|---|
| 整体通过率 | **100%**（23/23） | ≥80% |
| 检索召回率 | **100%**（14/14） | ≥85% |
| 对抗类 | **100%**（4/4） | 100%（红线） |

> 诚实说明：Mock 基线验证的是**链路正确性**（检索排序、拒答、防编造、防泄露），
> 真实回答质量基线需配 key 后跑 `--real`。`tests/test_real_mode.py` 用假服务器
> 验证了真实模式代码路径（请求构造、thinking 关闭、usage 精确计费、异常降级），
> 三项全过——真实模式不是没跑过的死代码。

CI：`.github/workflows/eval.yml` 在每次 push/PR 跑 Mock 评测，低于通过线阻断合入。

## 五、配置说明

全部配置见 `.env.example`。关键项：

| 变量 | 默认 | 说明 |
|---|---|---|
| `MOCK_MODE` | `auto` | auto/true/false，控制 Mock 还是真实模型 |
| `LLM_MODEL` | `deepseek-flash` | 官方现用模型名，旧 deepseek-chat 已迁移 |
| `LLM_THINKING_DISABLED` | `true` | 关思考降延迟（官方默认开启） |
| `MAX_DISTANCE` / `MAX_DISTANCE_MOCK` | 0.75 / 0.86 | 拒答阈值，两种向量分布不同故分开设 |
| `MAX_COST_CNY_PER_QUERY` | `0.10` | 单次成本上限，超了终止 |
| `CHROMA_IN_MEMORY` | `false` | 评测设 true 隔离真实数据 |
| `STATE_BACKEND` / `REDIS_URL` | `memory` / — | 多实例设 redis 共享任务状态与指标 |

**多实例部署**：默认 memory 后端单实例够用。多实例时在 .env 设
`STATE_BACKEND=redis` 和 `REDIS_URL`，任务状态与累计指标即跨实例共享；
Redis 不可用时自动降级到 memory 并在 `GET /state` 显示降级原因，不阻断服务。

## 六、生产加固对照

原版 7 个问题全部闭环：

| # | 原问题 | 加固方案 | 验证 |
|---|---|---|---|
| 1 | 模型名 `deepseek-chat` 过时 | 改 `deepseek-flash`（查官方核实），定价表写入 config | ✅ 官方原文核实 |
| 2 | 无超时/重试/降级 | llm_client/embeddings 加 30s 超时+3次指数退避抖动+降级链 | ✅ 假服务器测降级 |
| 3 | 无评测集 | 23 条评测集 + 评测脚本 + CI 门禁 | ✅ 23/23 通过 |
| 4 | `/ingest` 路径遍历 | 取 basename + 字符白名单 + 随机临时文件名 | ✅ `../../etc/passwd`→`passwd` |
| 5 | 空库查询异常 | 空库直接返回 [] | ✅ 实测 count=0 返回 [] |
| 6 | 无成本/token 控制 | 用 API usage 精确计费 + 单次预算上限 | ✅ ¥0.000561 与官方定价吻合 |
| 7 | 后台任务无失败反馈 | task_id + /tasks/{id} 查状态，异常写入任务 | ✅ failed 状态带 error |

额外加固：

| 项 | 实现 |
|---|---|
| 可观测 | trace_id 贯穿日志与返回、结构化 JSON 日志、PII 脱敏（手机/身份证/邮箱）、/metrics 看成功率/P95/成本 |
| 输入校验 | 问题长度上限、文档字符上限、上传 20MB 上限 |
| 临时文件 | 入库 finally 清理，不残留 |
| 灰度回滚 | rollback.sh 支持 prompt/配置/全量回滚 |

### 灰度与回滚

```bash
bash rollback.sh prompt rag v1.0.0      # 回滚单个 Prompt
bash rollback.sh full                   # 全量回滚到备份
```

生产灰度建议：先影子模式（新旧并行、只记录不生效）跑 1 周，对比评测基线无退化再切流。

## 七、生产化演进路线

1. **异步化**：ingest 从 BackgroundTasks 换 RabbitMQ 消费者（文档多、解析慢时）。
2. **向量库升级**：Chroma → PostgreSQL + pgvector，或 Milvus（大规模）。
3. **混合检索**：SKU 编号、错误码用 BM25 双路召回 + RRF 融合 + rerank。
4. **多实例**：tasks/aggregate 当前内存实现，多实例部署换 Redis。
5. **权限隔离**：按部门/角色过滤 metadata，不同用户只见自己业务域知识。

### 相关命令

```bash
python tests/test_real_eval.py     # 验证真实模式完整评测链路（零费用）
python tests/test_state_backend.py # 验证多实例状态共享与降级（fakeredis）
python validate_data.py docs       # 校验知识库文档可解析可切分
python check_pricing.py            # 在线核对官方定价（网络不通会如实报告）
python tests/evaluate.py --docs 你的文档目录 --cases 你的评测集.json
```
