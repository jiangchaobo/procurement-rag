"""真实模式代码路径测试：用本地假 OpenAI 服务器验证真实调用链路。

目的：没有真实 key 也能证明「真实模式代码不是死代码」——
验证请求构造（模型名/thinking/温度）、usage 精确计费、异常分类与降级。
不涉及真实费用（假服务器）。

运行：python tests/test_real_mode.py
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 强制真实模式 + 假服务器，必须在导入 config 前设置
os.environ["MOCK_MODE"] = "false"
os.environ["CHROMA_IN_MEMORY"] = "true"
os.environ["LLM_API_KEY"] = "sk-fake-for-test"

_seen_requests: list[dict] = []


class FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 静音
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        _seen_requests.append(body)

        if "/embeddings" in self.path:
            resp = {
                "data": [{"index": i, "embedding": [0.1] * 8}
                         for i in range(len(body.get("input", [])))],
                "model": body.get("model"),
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            }
        else:
            resp = {
                "choices": [{"message": {"content": "测试回答\n来源：[1] 测试文档｜测试章节"}}],
                "model": body.get("model"),
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {"cached_tokens": 20},
                },
            }
        payload = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    # 服务器起来后再设置 base_url 并重新加载配置
    os.environ["LLM_BASE_URL"] = base
    os.environ["EMBED_BASE_URL"] = base
    os.environ["EMBED_API_KEY"] = "sk-fake-for-test"

    import importlib
    import app.config as cfg
    importlib.reload(cfg)
    import app.embeddings as emb
    import app.llm_client as lc
    import app.rag as rag
    import app.store as st
    importlib.reload(emb)
    importlib.reload(lc)

    from app.observability import Metrics

    # 测试1：LLM 请求构造（model/thinking/温度）+ usage 精确计费
    m = Metrics()
    answer = lc.answer("测试问题", "参考资料内容", "系统提示", [], m)
    llm_req = next(r for r in _seen_requests if "messages" in r)
    assert llm_req["model"] == "deepseek-flash", llm_req["model"]
    assert llm_req.get("thinking") == {"type": "disabled"}, llm_req.get("thinking")
    assert llm_req.get("temperature") == 0.1, llm_req.get("temperature")
    assert m.prompt_tokens == 100 and m.completion_tokens == 50
    assert m.cache_hit_tokens == 20
    # 成本：miss=80*2 + hit=20*0.04 + out=50*8 = 160+0.8+400=560.8/1e6
    expected = (80 * 2 + 20 * 0.04 + 50 * 8) / 1_000_000
    assert abs(m.cost_cny - expected) < 1e-9, (m.cost_cny, expected)
    print(f"[PASS] LLM请求构造 + thinking关闭 + 精确计费 ¥{m.cost_cny:.6f}")

    # 测试2：Embedding 真实调用 + batch 参数
    emb.embed_texts(["文本一", "文本二"])
    emb_req = next(r for r in _seen_requests if "/embeddings" in r or "input" in r)
    assert emb_req["model"] == "text-embedding-v3", emb_req["model"]
    print("[PASS] Embedding 真实调用路径 + 模型名")

    # 测试3：异常分类——401 应 FatalError 不重试，最终降级
    class FailHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.send_response(401)
            payload = b'{"error":{"message":"invalid key"}}'
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server2 = ThreadingHTTPServer(("127.0.0.1", 0), FailHandler)
    threading.Thread(target=server2.serve_forever, daemon=True).start()
    cfg.settings.llm_base_url = f"http://127.0.0.1:{server2.server_address[1]}"
    lc._client = None  # 重置客户端以用新 base_url
    m2 = Metrics()
    ans2 = lc.answer("退货需要谁审批", "参考资料：退货需审批", "提示",
                     [{"text": "退货需采购经理审批", "metadata": {"source": "t", "section": "退货"}, "distance": 0.2}], m2)
    assert "FatalError" in str(m2.degradations), m2.degradations
    assert "退货需采购经理审批" in ans2, ans2  # 降级答案来自检索块
    print("[PASS] 401认证失败→不重试→降级到检索块答案")

    server.shutdown()
    server2.shutdown()
    print("\n真实模式代码路径全部通过。")


if __name__ == "__main__":
    main()
