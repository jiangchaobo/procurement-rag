#!/usr/bin/env bash
# 灰度回滚脚本：支持回滚 Prompt / 配置 / 全量到备份。
# 用法：
#   bash rollback.sh prompt rag v1.0.0    # 把 rag 的 prompt 回滚到指定版本目录
#   bash rollback.sh config               # 从 config.backup 恢复配置
#   bash rollback.sh full                 # 从 backups/latest 全量恢复
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

usage() {
  echo "用法: bash rollback.sh <prompt|config|full> [参数]"
  echo "  prompt <模块> <版本>   例: bash rollback.sh prompt rag v1.0.0"
  echo "  config                 从 config.py.bak 恢复"
  echo "  full                   从 backups/latest/ 全量恢复"
  exit 1
}

case "${1:-}" in
  prompt)
    module="${2:-}"
    version="${3:-}"
    if [[ -z "$module" || -z "$version" ]]; then
      echo "[错误] 需指定模块和版本，例: bash rollback.sh prompt rag v1.0.0"
      exit 1
    fi
    src="prompts/${module}/${version}.md"
    dst="prompts/${module}/current.md"
    if [[ ! -f "$src" ]]; then
      echo "[错误] 版本文件不存在: $src"
      exit 1
    fi
    cp "$src" "$dst"
    echo "[完成] 已将 ${module} 的 prompt 回滚到 ${version}"
    ;;
  config)
    if [[ ! -f app/config.py.bak ]]; then
      echo "[错误] 未找到 app/config.py.bak"
      exit 1
    fi
    cp app/config.py.bak app/config.py
    echo "[完成] 已恢复 config.py"
    ;;
  full)
    if [[ ! -d backups/latest ]]; then
      echo "[错误] 未找到 backups/latest/ 目录"
      exit 1
    fi
    cp -a backups/latest/. .
    echo "[完成] 已从 backups/latest/ 全量恢复"
    ;;
  *)
    usage
    ;;
esac
