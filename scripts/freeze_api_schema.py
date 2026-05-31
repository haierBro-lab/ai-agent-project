"""
API 契约冻结脚本（Day 17 M4）
===============================

底层逻辑：
    Day 17 是后端冻结的里程碑 —— Day 18 之后的前端/面试演练都以这套契约为准，
    冻结后任何改动都必须走「变更评审」，不能再默默改接口。

抓手：
    1. 直接 import FastAPI app，调 `app.openapi()` 拿 schema（不用起 uvicorn）
    2. 输出 `docs/openapi_frozen.json` —— 版本化的契约快照
    3. 可选 `--diff` 模式：对比当前 schema vs 冻结版，打印差异

为什么不用 `curl http://localhost:8000/openapi.json`？
    起 uvicorn 需要真实依赖（MCP/Langfuse/DB）都 ready，冻结脚本应该独立于运行时环境。
    直接 `app.openapi()` 只需要 import，零外部依赖。

运行：
    cd D:/ai_project2/agent-learning/ai-agent-project

    # 冻结当前 schema 到 docs/
    ./.venv/Scripts/python.exe scripts/freeze_api_schema.py

    # 对比当前 vs 冻结版（CI 里跑这个，diff 非空就 fail）
    ./.venv/Scripts/python.exe scripts/freeze_api_schema.py --diff
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
_FROZEN_PATH = _PROJECT_ROOT / "docs" / "openapi_frozen.json"


def load_current_schema() -> dict[str, Any]:
    """import FastAPI app 并拿到实时 OpenAPI schema。"""
    # lazy import：避免在不需要时触发 MCP/DB 等重依赖
    from app.main import app

    return app.openapi()


def normalize(schema: dict[str, Any]) -> dict[str, Any]:
    """
    归一化 schema，去掉版本号、描述等易波动字段，只保留契约本体。

    为什么要归一化？
        info.version 每次小改会变，description 改文案也会变，
        但这些不是「契约变更」—— 只有 paths/schemas 的结构/类型改了才是 breaking。
    """
    norm = json.loads(json.dumps(schema))  # deep copy
    # info 整段去掉（title/version/description 都不影响接口调用）
    norm.pop("info", None)
    # openapi 版本字段也去掉
    norm.pop("openapi", None)
    return norm


def freeze(current: dict[str, Any]) -> None:
    """把当前 schema 写到冻结文件。"""
    _FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    _FROZEN_PATH.write_text(
        json.dumps(current, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[freeze] 冻结到 {_FROZEN_PATH}")


def diff(current: dict[str, Any]) -> int:
    """
    对比当前 vs 冻结版，返回非零退出码表示存在差异（CI 检查用）。

    实现细节：
        - 用 json dump（sort_keys=True, indent=2）+ difflib 拿行级 diff
        - 只对比归一化后的契约本体，忽略 info/version 波动
    """
    import difflib

    if not _FROZEN_PATH.exists():
        print(f"[diff] 未找到冻结文件 {_FROZEN_PATH}，请先运行 freeze")
        return 2

    frozen = json.loads(_FROZEN_PATH.read_text(encoding="utf-8"))

    cur_norm = normalize(current)
    frozen_norm = normalize(frozen)

    cur_str = json.dumps(cur_norm, ensure_ascii=False, indent=2, sort_keys=True).splitlines()
    frozen_str = json.dumps(frozen_norm, ensure_ascii=False, indent=2, sort_keys=True).splitlines()

    diff_lines = list(difflib.unified_diff(
        frozen_str, cur_str,
        fromfile="frozen", tofile="current", lineterm="",
    ))

    if not diff_lines:
        print("[diff] 契约一致，零差异 ✓")
        return 0

    print("[diff] 发现契约差异：")
    for line in diff_lines[:200]:  # 截断避免刷屏
        print(line)
    if len(diff_lines) > 200:
        print(f"... ({len(diff_lines) - 200} 行省略)")
    print(f"\n共 {len(diff_lines)} 行差异。")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--diff", action="store_true",
        help="对比当前 schema vs 冻结版，非零退出码表示存在差异",
    )
    args = parser.parse_args()

    current = load_current_schema()
    normalized = normalize(current)

    if args.diff:
        return diff(current)

    freeze(normalized)
    # 顺带打印接口清单，方便 PR reviewer
    paths = sorted(normalized.get("paths", {}).keys())
    print(f"[freeze] 共冻结 {len(paths)} 个接口：")
    for p in paths:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
