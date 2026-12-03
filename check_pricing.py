"""核价脚本：在线抓取 DeepSeek 官方定价页，对比本地 config 配置。

用途：定价是外部易变事实（LLM 厂商常调价）。本脚本定期运行，
发现价格变动立即告警，给出环境变量覆盖命令——不用改代码。

运行：python check_pricing.py
退出码：0=一致或无法核对（会明确说明）；2=检测到差异。

注意：官方页面是 HTML 表格，解析用宽松正则 + 人工可读输出。
若官方改版导致解析失败，脚本会如实报告"未能自动解析，请人工核对 URL"，
绝不猜测价格。
"""
from __future__ import annotations

import re
import sys

import requests

from app.config import settings

PRICING_URL = "https://api-docs.deepseek.com/zh-cn/quick_start/pricing"
TIMEOUT = 15


def fetch_page() -> str:
    resp = requests.get(PRICING_URL, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.text


def extract_prices(html: str) -> dict[str, float] | None:
    """从页面文本抽取 deepseek-flash 的 6 个价格。

    官方表格把 flash / v4-pro 两列并排，价格文本形如：
    缓存命中 空闲0.02元 0.15元 / 高峰0.04元 0.30元
    缓存未命中 空闲1元 4.5元 / 高峰2元 9.0元
    输出 空闲4元 13.5元 / 高峰8元 27.0元
    取每组的第一个数字即 flash 价格。
    """
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)

    # 用「标签 + (时段) + 数字 + 元」锚定；标签按出现顺序切段避免跨段误匹配
    def segment(label: str, next_label: str | None) -> str:
        start = text.find(label)
        if start < 0:
            return ""
        end = text.find(next_label, start + len(label)) if next_label else len(text)
        return text[start:end if end > 0 else len(text)]

    seg_hit = segment("缓存命中", "缓存未命中")
    seg_miss = segment("缓存未命中", "百万tokens输出")
    seg_out = segment("百万tokens输出", None) or segment("输出", None)

    patterns = {
        "input_cache_hit_offpeak": (seg_hit, r"空闲(?:时段)?\s*([\d.]+)\s*元"),
        "input_cache_hit_peak": (seg_hit, r"高峰(?:时段)?\s*([\d.]+)\s*元"),
        "input_cache_miss_offpeak": (seg_miss, r"空闲(?:时段)?\s*([\d.]+)\s*元"),
        "input_cache_miss_peak": (seg_miss, r"高峰(?:时段)?\s*([\d.]+)\s*元"),
        "output_offpeak": (seg_out, r"空闲(?:时段)?\s*([\d.]+)\s*元"),
        "output_peak": (seg_out, r"高峰(?:时段)?\s*([\d.]+)\s*元"),
    }
    found: dict[str, float] = {}
    for key, (seg, pat) in patterns.items():
        m = re.search(pat, seg)
        if not m:
            return None  # 解析失败，交给调用方如实报告
        found[key] = float(m.group(1))
    return found


ENV_KEYS = {
    "input_cache_miss_peak": "PRICING_INPUT_MISS_PEAK",
    "input_cache_miss_offpeak": "PRICING_INPUT_MISS_OFFPEAK",
    "input_cache_hit_peak": "PRICING_INPUT_HIT_PEAK",
    "input_cache_hit_offpeak": "PRICING_INPUT_HIT_OFFPEAK",
    "output_peak": "PRICING_OUTPUT_PEAK",
    "output_offpeak": "PRICING_OUTPUT_OFFPEAK",
}


def main() -> int:
    print(f"核价模型: {settings.pricing_model}")
    print(f"本地配置核实日期: {settings.pricing_verified_at}")
    print(f"官方页面: {PRICING_URL}\n")

    try:
        html = fetch_page()
    except Exception as exc:
        print(f"[无法核对] 抓取失败: {type(exc).__name__}: {str(exc)[:120]}")
        print("请人工打开上面的 URL 核对，不猜测价格。")
        return 0

    official = extract_prices(html)
    if official is None:
        print("[无法核对] 官方页面结构变化，未能自动解析价格。")
        print("请人工打开上面的 URL 核对 flash 列的价格，不猜测价格。")
        return 0

    print(f"{'项目':<26}{'本地':>10}{'官方':>10}  状态")
    diffs: list[tuple[str, float, float]] = []
    for key, env_key in ENV_KEYS.items():
        local = settings.pricing[key]
        remote = official[key]
        same = abs(local - remote) < 1e-9
        print(f"{key:<26}{local:>10}{remote:>10}  {'一致' if same else '★差异'}")
        if not same:
            diffs.append((env_key, local, remote))

    if not diffs:
        print("\n[PASS] 本地定价与官方一致。")
        return 0

    print("\n[WARN] 检测到定价差异！在 .env 中覆盖以下变量后重启服务：")
    for env_key, local, remote in diffs:
        print(f"  {env_key}={remote}   # 本地 {local} → 官方 {remote}")
    print(f"  同时更新 PRICING_VERIFIED_AT 为今日日期。")
    return 2


if __name__ == "__main__":
    sys.exit(main())
