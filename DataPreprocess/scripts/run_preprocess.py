"""Run reshape -> official recovery -> linear/IDW -> evaluation -> final tensors -> sliding samples."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

from backfill_official_air_quality import DEFAULT_OFFICIAL_DIR, DEFAULT_REPORT_DIR
from make_air_quality_tensor import DEFAULT_END_DATE, DEFAULT_START_DATE, parse_cli_date
from preprocess_config import REPAIRED_MONTHLY_DIR, REPAIR_REPORT_DIR, ROOT, add_config_argument, load_config
from validate_monthly_output import DEFAULT_REPORT_DIR as DEFAULT_COUNT_REPORT_DIR

RAW_MONTH_FILE = re.compile(r"(?:^|[-_(])20\d{2}[-_]\d{2}(?:\)|$)")
DEFAULT_SLIDING_CONFIG = ROOT / "sliding_window_config.json"
DEFAULT_SLIDING_OUTPUT_DIR = ROOT / "data/air_quality/samples"


def resolve_raw_dir(path: Path) -> Path:
    """Accept raw/ or raw/aqx_p_15 as the pipeline input."""
    if any(RAW_MONTH_FILE.search(candidate.stem) for candidate in path.glob("*.csv")):
        return path
    nested = path / "aqx_p_15"
    if nested.is_dir() and any(RAW_MONTH_FILE.search(candidate.stem) for candidate in nested.glob("*.csv")):
        return nested
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/air_quality/raw",
                        help="原始資料根目錄或 AQX_P_15 月資料夾；預設自動使用 raw/aqx_p_15。")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/air_quality/raw/aqx_p_07.csv")
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL_DIR)
    parser.add_argument("--monthly-dir", type=Path, default=ROOT / "data/monthly_output")
    parser.add_argument("--output", type=Path, default=ROOT / "data/air_quality/processed/air_quality_tensor_2025.npz")
    parser.add_argument("--repaired-dir", type=Path, default=ROOT / "data/air_quality/repaired_linear_idw")
    parser.add_argument("--monthly-output-dir", type=Path, default=REPAIRED_MONTHLY_DIR)
    parser.add_argument("--official-report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--count-report-dir", type=Path, default=DEFAULT_COUNT_REPORT_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPAIR_REPORT_DIR)
    parser.add_argument("--evaluation-root", type=Path, default=ROOT / "outputs" / "air_quality_evaluation")
    parser.add_argument("--missing-report-dir", type=Path,
                        help="相容參數：覆寫新評估架構中的最終缺值報表位置。")
    parser.add_argument("--start-date", type=parse_cli_date, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=parse_cli_date, default=DEFAULT_END_DATE)
    parser.add_argument("--skip-reshape", action="store_true", help="直接回補已存在的 monthly_output，略過原始檔轉逐時月資料。")
    parser.add_argument("--skip-evaluation", action="store_true", help="略過線性／IDW 遮罩評估。")
    parser.add_argument(
        "--sliding-window-config", type=Path, default=DEFAULT_SLIDING_CONFIG,
        help=f"滑動視窗參數檔；預設：{DEFAULT_SLIDING_CONFIG}",
    )
    parser.add_argument(
        "--sliding-window-output-dir", type=Path, default=DEFAULT_SLIDING_OUTPUT_DIR,
        help=f"滑動視窗樣本輸出資料夾；預設：{DEFAULT_SLIDING_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--skip-sliding-window", action="store_true",
        help="略過最後的滑動視窗樣本建立。",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    load_config(args.config)
    if args.start_date > args.end_date:
        parser.error("--start-date 不可晚於 --end-date。")
    if args.monthly_dir.resolve() == args.monthly_output_dir.resolve():
        parser.error("修補輸出 --monthly-output-dir 必須與 --monthly-dir 不同。")
    if not args.official_dir.is_dir():
        parser.error(f"找不到官方年度資料夾：{args.official_dir}")

    common = ["--config", args.config]
    raw_dir = resolve_raw_dir(args.raw_dir)
    steps: list[tuple[str, str, list]] = []
    if not args.skip_reshape:
        steps.append(("整理原始逐時月資料", "reshape_moenv_air_quality.py", [
            *common, "--input-dir", raw_dir, "--metadata", args.metadata, "--output-dir", args.monthly_dir,
        ]))
    steps.extend([
        ("檢查整理後月資料數量與結構", "validate_monthly_output.py", [
            *common, "--input-dir", args.monthly_dir, "--metadata", args.metadata,
            "--report-dir", args.count_report_dir,
            "--start-date", args.start_date.isoformat(), "--end-date", args.end_date.isoformat(),
        ]),
        ("優先回補官方有效觀測", "backfill_official_air_quality.py", [
            *common, "--monthly-dir", args.monthly_dir, "--official-dir", args.official_dir,
            "--metadata", args.metadata, "--report-dir", args.official_report_dir,
        ]),
        ("線性插值、異常處理及長期 IDW", "repair_air_quality.py", [
            *common, "--monthly-source-dir", args.monthly_dir, "--metadata", args.metadata,
            "--monthly-dir", args.monthly_dir,
            "--monthly-output-dir", args.monthly_output_dir, "--output-dir", args.repaired_dir,
            "--report-dir", args.report_dir, "--output-stem", args.output.stem,
            "--start-date", args.start_date.isoformat(), "--end-date", args.end_date.isoformat(),
            *(["--skip-evaluation"] if args.skip_evaluation else []),
        ]),
        ("清理舊評估輸出並重建原始／最終修復評估", "run_evaluations.py", [
            *common, "--original-dir", args.monthly_dir, "--final-dir", args.monthly_output_dir,
            "--repair-log", args.report_dir / "repair_log.csv", "--output-root", args.evaluation_root,
            *(["--final-missing-dir", args.missing_report_dir] if args.missing_report_dir else []),
        ]),
        ("確認修復與評估後建立最終 SO2／PM2.5 tensors", "make_air_quality_tensor.py", [
            *common, "--input-dir", args.monthly_output_dir, "--input-format", "monthly",
            "--metadata", args.metadata, "--output", args.output,
            "--start-date", args.start_date.isoformat(), "--end-date", args.end_date.isoformat(),
            "--require-complete",
        ]),
    ])
    if not args.skip_sliding_window:
        steps.append(("從最終 tensors 建立滑動視窗樣本", "make_sliding_window_samples.py", [
            "--config", args.sliding_window_config,
            "--input", args.output,
            "--output-dir", args.sliding_window_output_dir,
        ]))
    for index, (title, script, arguments) in enumerate(steps, 1):
        print(f"\n[{index}/{len(steps)}] {title}", flush=True)
        result = subprocess.run([sys.executable, "-u", str(Path(__file__).with_name(script)), *map(str, arguments)])
        if result.returncode:
            print(f"流程停止：{script} 執行失敗（exit {result.returncode}）。", file=sys.stderr)
            return result.returncode
    completed = "原始資料整理 → 月資料數量檢查 → 官方觀測回補 → 線性插值／IDW → 評估 → 最終 SO2／PM2.5 tensors"
    if not args.skip_sliding_window:
        completed += " → 滑動視窗樣本"
    print(f"\n前處理完成：{completed}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
