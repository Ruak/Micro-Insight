from __future__ import annotations

import argparse
import traceback
from pathlib import Path

from analyse import run_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bundle-based LLM analysis")
    parser.add_argument(
        "--bundle-dir",
        type=str,
        default=str((Path(__file__).resolve().parent.parent / "delivery" / "testvideo_en_llm_bundle").resolve()),
        help="Path to the prepared session bundle directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        ok = run_analysis(args.bundle_dir)
        if ok:
            print(f"分析完成: {args.bundle_dir}")
        else:
            print(f"分析未完成: {args.bundle_dir}")
    except Exception as exc:
        print(f"执行失败: {exc}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
