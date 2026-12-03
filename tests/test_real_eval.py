"""真实模式完整评测链路测试：假 OpenAI 服务器 + --real 跑完 23 条评测。

目的：证明「配好 key 后 python tests/evaluate.py --real」这条链路端到端可用——
不是只测单条调用，而是完整评测循环（检索→LLM→计费→断言→基线输出）都能在
真实调用模式下走通。假服务器模拟 OpenAI 兼容协议，零真实费用。

运行：python tests/test_real_eval.py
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

_calls = {"llm": 0, "embed": 0}


class FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")

        if "/embeddings" in self.path:
            from app import mock
            _calls["embed"] += 1
            inputs = body.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            data = [
                {"index": i, "embedding": mock.mock_embed(t)}
                for i, t in enumerate(inputs)
            ]
            resp = {"data": data, "model": body.get("model"),
                    "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)}}
        else:
            from app import mock
            _calls["llm"] += 1
            # 从 user message 里拆出参考资料和问题，用 mock_answer 生成（保证评测可判定）
            user = ""
            for msg in body.get("messages", []):
                if msg.get("role") == "user":
                    user = msg.get("content", "")
            question = user.split("【问题】")[-1].strip() if "【问题】" in user else ""
            ref_block = ""
            if "【参考资料】" in user:
                ref_block = user.split("【参考资料】")[-1].split("【问题】")[0]
            hits = []
            for i, line in enumerate(ref_block.strip().split("\n\n")):
                if line.strip():
                    hits.append({"text": line, "metadata": {"source": "fake", "section": ""},
                                 "distance": 0.1})
            answer = mock.mock_answer(question, hits)
            resp = {
                "choices": [{"message": {"content": answer}}],
                "model": body.get("model"),
                "usage": {"prompt_tokens": 100, "completion_tokens": 30,
                          "prompt_tokens_details": {"cached_tokens": 0}},
            }

        payload = json.dumps(resp, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    # 设置真实模式所需环境变量（须在 evaluate.py 导入 app 前）
    os.environ["MOCK_MODE"] = "false"
    os.environ["CHROMA_IN_MEMORY"] = "true"
    os.environ["LLM_API_KEY"] = "sk-fake-eval"
    os.environ["EMBED_API_KEY"] = "sk-fake-eval"
    os.environ["LLM_BASE_URL"] = base
    os.environ["EMBED_BASE_URL"] = base
    os.environ["EMBED_DIM"] = "1024"
    # 假服务器返回的是 bigram 哈希向量（距离偏高），调宽阈值模拟真实语义向量分布。
    # 仅测试夹具生效，不改变生产默认 0.75。
    os.environ["MAX_DISTANCE"] = "0.86"

    # 直接调用 evaluate.main()，走完整评测循环（tests 非包，用 importlib 按路径加载）
    import importlib.util
    sys.argv = ["evaluate.py", "--real"]
    spec = importlib.util.spec_from_file_location("evaluate_under_test", ROOT / "tests" / "evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    rc = ev.main()

    baseline = json.loads((ROOT / "tests" / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["mode"] == "real", baseline["mode"]
    assert len(baseline["results"]) == 23, len(baseline["results"])
    assert _calls["llm"] > 0, "评测未触发真实 LLM 调用"
    assert _calls["embed"] > 0, "评测未触发真实 Embedding 调用"

    # 本测试验证「链路可用」：真实调用、逐条断言、基线生成、mode 标注全部执行。
    # 不要求 rc==0——假服务器的回答质量不代表真实模型，通过率由回答质量决定，
    # 真实质量基线需用户配 key 后自行跑（见 README 待确认清单）。
    print(f"\n[PASS] 真实模式评测链路：LLM调用{_calls['llm']}次 / Embedding调用{_calls['embed']}次")
    print(f"[PASS] 23条评测全部执行并生成基线（mode=real，通过率 {baseline['overall']:.0%}，rc={rc}）")
    print("[说明] 假服务器回答质量不代表真实模型，真实通过率需配 key 后跑 --real")

    server.shutdown()

    # 恢复 Mock 基线文件：用子进程跑，确保全新进程加载 Mock 配置，
    # 不污染交付的默认基线（当前进程的 settings 已被真实模式环境变量固化）。
    import subprocess
    child = subprocess.run(
        [sys.executable, "tests/evaluate.py"],
        cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "MOCK_MODE": "true", "LLM_API_KEY": "", "EMBED_API_KEY": ""},
    )
    assert child.returncode == 0, f"Mock 基线恢复失败: {child.stdout[-300:]}"
    restored = json.loads((ROOT / "tests" / "baseline.json").read_text(encoding="utf-8"))
    assert restored["mode"] == "mock", restored["mode"]
    print(f"[PASS] Mock 基线已恢复（{restored['overall']:.0%}）")

    print("\n真实模式完整评测链路验证通过。配好 key 后运行 tests/evaluate.py --real 即可。")


if __name__ == "__main__":
    main()
