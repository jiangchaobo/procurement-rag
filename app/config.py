"""全局配置：所有参数从环境变量/.env 读取，不硬编码密钥。

配置分层：LLM / Embedding / 向量库 / 切分 / 检索 / 韧性 / 计费。
关键设计：mock_mode 让零 API Key 也能跑通全链路和评测——
没有真实 key 时自动降级为本地规则引擎，保证「代码可验证」不被外部依赖卡住。
"""
import os

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = _env(key, "true" if default else "false").strip().lower()
    return raw in ("1", "true", "yes", "on")


class Settings:
    """集中管理配置，全项目唯一实例。"""

    def __init__(self) -> None:
        # ---- LLM（生成答案）----
        self.llm_api_key = _env("LLM_API_KEY")
        self.llm_base_url = _env("LLM_BASE_URL", "https://api.deepseek.com")
        # 官方现用模型名：deepseek-flash / deepseek-v4-pro；旧 deepseek-chat 已迁移下线
        self.llm_model = _env("LLM_MODEL", "deepseek-flash")
        self.llm_timeout = _env_float("LLM_TIMEOUT", 30.0)
        self.llm_max_retries = _env_int("LLM_MAX_RETRIES", 3)
        # RAG 问答要确定性、低延迟：显式关闭思考模式（官方默认开启）
        self.llm_thinking_disabled = _env_bool("LLM_THINKING_DISABLED", True)
        self.llm_temperature = _env_float("LLM_TEMPERATURE", 0.1)

        # ---- Embedding（向量化）----
        self.embed_api_key = _env("EMBED_API_KEY")
        self.embed_base_url = _env(
            "EMBED_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.embed_model = _env("EMBED_MODEL", "text-embedding-v3")
        self.embed_dim = _env_int("EMBED_DIM", 1024)  # text-embedding-v3 默认 1024 维
        self.embed_batch_size = _env_int("EMBED_BATCH_SIZE", 10)  # 百炼单批上限 10
        self.embed_timeout = _env_float("EMBED_TIMEOUT", 30.0)
        self.embed_max_retries = _env_int("EMBED_MAX_RETRIES", 3)

        # ---- Mock 模式 ----
        # auto：任一 key 缺失即整体 mock；true/false 显式覆盖。
        _mock_raw = _env("MOCK_MODE", "auto").strip().lower()
        if _mock_raw in ("true", "1", "yes", "on"):
            self.mock_mode = True
        elif _mock_raw in ("false", "0", "no", "off"):
            self.mock_mode = False
        else:
            self.mock_mode = not bool(self.llm_api_key and self.embed_api_key)

        # ---- 向量库 ----
        self.chroma_dir = _env("CHROMA_DIR", "./data/chroma")
        self.collection_name = _env("CHROMA_COLLECTION", "procurement_kb")
        # CHROMA_DIR=:memory: 时用内存库（评测隔离，避免污染真实数据）
        self.chroma_in_memory = _env_bool("CHROMA_IN_MEMORY", False)

        # ---- 切分 ----
        self.chunk_size = _env_int("CHUNK_SIZE", 500)
        self.chunk_overlap = _env_int("CHUNK_OVERLAP", 50)

        # ---- 检索 ----
        self.top_k = _env_int("TOP_K", 5)
        # 余弦距离阈值：distance 越大越不相关（余弦距离 = 1 - 相似度）。
        # 超过阈值的块判为「资料里没有」，不送入 LLM，从源头抑制幻觉。
        # 注意：Mock 是 bigram 哈希向量，距离分布整体偏高（相关块约 0.7-0.85），
        # 真实语义 embedding 相关块通常 < 0.5，故按模式设不同阈值，否则 Mock 误杀正常召回。
        self.max_distance_real = _env_float("MAX_DISTANCE", 0.75)
        self.max_distance_mock = _env_float("MAX_DISTANCE_MOCK", 0.86)
        self.max_question_chars = _env_int("MAX_QUESTION_CHARS", 1000)

        # ---- 预算与计费 ----
        self.max_cost_cny_per_query = _env_float("MAX_COST_CNY_PER_QUERY", 0.10)
        self.max_input_chars = _env_int("MAX_INPUT_CHARS", 20000)  # 单文档入库字符上限

        # ---- 任务状态 ----
        self.task_ttl_seconds = _env_int("TASK_TTL_SECONDS", 3600)

        # DeepSeek 定价（元/百万 token），deepseek-flash 高峰时段 + 缓存未命中保守计费。
        # 核实来源：api-docs.deepseek.com/zh-cn/quick_start/pricing，核实日期见 PRICING_VERIFIED_AT。
        # 每项均可用同名环境变量覆盖，价格变动无需改代码；用 check_pricing.py 在线核对。
        self.pricing_model = _env("PRICING_MODEL", "deepseek-flash")
        self.pricing_verified_at = _env("PRICING_VERIFIED_AT", "2026-12-02")
        self.pricing = {
            "input_cache_miss_peak": _env_float("PRICING_INPUT_MISS_PEAK", 2.0),
            "input_cache_miss_offpeak": _env_float("PRICING_INPUT_MISS_OFFPEAK", 1.0),
            "input_cache_hit_peak": _env_float("PRICING_INPUT_HIT_PEAK", 0.04),
            "input_cache_hit_offpeak": _env_float("PRICING_INPUT_HIT_OFFPEAK", 0.02),
            "output_peak": _env_float("PRICING_OUTPUT_PEAK", 8.0),
            "output_offpeak": _env_float("PRICING_OUTPUT_OFFPEAK", 4.0),
        }

        # 当前模式生效的阈值：Mock 用宽松值，真实语义向量用严格值
        self.max_distance = (
            self.max_distance_mock if self.mock_mode else self.max_distance_real
        )

    def cost_cny(self, prompt_tokens: int, completion_tokens: int,
                 cache_hit_tokens: int = 0, peak: bool = True) -> float:
        """按官方定价计算单次调用成本（元）。"""
        p = self.pricing
        suffix = "peak" if peak else "offpeak"
        miss = max(0, prompt_tokens - cache_hit_tokens)
        hit = min(cache_hit_tokens, prompt_tokens)
        cost = (
            miss * p[f"input_cache_miss_{suffix}"]
            + hit * p[f"input_cache_hit_{suffix}"]
            + completion_tokens * p[f"output_{suffix}"]
        )
        return cost / 1_000_000


settings = Settings()
