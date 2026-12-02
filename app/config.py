"""全局配置：所有参数从环境变量/.env 读取，不硬编码密钥。"""
import os

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


class Settings:
    """集中管理配置，全项目唯一实例。"""

    def __init__(self) -> None:
        # ---- LLM（生成答案）----
        self.llm_api_key = _env("LLM_API_KEY")
        self.llm_base_url = _env("LLM_BASE_URL", "https://api.deepseek.com")
        self.llm_model = _env("LLM_MODEL", "deepseek-chat")

        # ---- Embedding（向量化）----
        self.embed_api_key = _env("EMBED_API_KEY")
        self.embed_base_url = _env(
            "EMBED_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.embed_model = _env("EMBED_MODEL", "text-embedding-v3")
        self.embed_batch_size = int(_env("EMBED_BATCH_SIZE", "10"))  # 百炼单批上限 10 条

        # ---- 向量库 ----
        self.chroma_dir = _env("CHROMA_DIR", "./data/chroma")
        self.collection_name = _env("CHROMA_COLLECTION", "procurement_kb")

        # ---- 切分 ----
        self.chunk_size = int(_env("CHUNK_SIZE", "500"))    # 单块目标长度（字符）
        self.chunk_overlap = int(_env("CHUNK_OVERLAP", "50"))  # 相邻块重叠，防止语义截断

        # ---- 检索 ----
        self.top_k = int(_env("TOP_K", "5"))


settings = Settings()
