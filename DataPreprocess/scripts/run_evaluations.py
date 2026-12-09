"""Clean old evaluation outputs and regenerate original/final comparisons."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import shutil
import subprocess
import sys

from preprocess_config import ROOT, add_config_argument


EVALUATION_ROOT = ROOT / "outputs" / "air_quality_evaluation"
ORIGINAL_MONTHLY = ROOT / "data" / "monthly_output"
FINAL_MONTHLY = ROOT / "data" / "monthly_output_linear_idw"
REPAIR_LOG = ROOT / "outputs" / "air_quality_repair_linear_idw" / "repair_log.csv"
LEGACY_OUTPUTS = (
    ROOT / "outputs" / "air_quality_data_quality",
    ROOT / "outputs" / "air_quality_data_quality_linear_idw",
    ROOT / "outputs" / "air_quality_line_comparison",
    ROOT / "outputs" / "air_quality_line_comparison_linear_idw",
    ROOT / "outputs" / "air_quality_missing_linear_idw",
)
LEGACY_COMPARISON_FILES = (
    "completeness_before_after_annual.png",
    "completeness_before_after_monthly.png",
    "completeness_before_after_monthly.csv",
    "completeness_before_after_summary.csv",
    "completeness_after_composition.png",
)


def ensure_within_outputs(path: Path) -> Path:
    outputs_root = (ROOT / "outputs").resolve()
    resolved = path.resolve()
    if resolved == outputs_root or outputs_root not in resolved.parents:
        raise ValueError(f"評估輸出路徑必須位於 {outputs_root} 內：{path}")
    return resolved


def resolve_output_root(path: Path) -> Path:
    """Allow a not-yet-created temporary output root used by tests."""
    resolved = path.resolve()
    outputs_root = (ROOT / "outputs").resolve()
    if resolved == outputs_root or outputs_root in resolved.parents or not resolved.exists():
        return resolved
    raise ValueError(f"已存在的評估輸出路徑必須位於 {outputs_root} 內：{path}")


def remove_old_outputs(output_root: Path, *, include_legacy: bool = True) -> list[dict[str, int | str]]:
    removed: list[dict[str, int | str]] = []
    targets = [*(LEGACY_OUTPUTS if include_legacy else ()), output_root]
    seen: set[Path] = set()
    for target in targets:
        resolved = resolve_output_root(target) if target == output_root else ensure_within_outputs(target)
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.exists():
            continue
        files = [path for path in resolved.rglob("*") if path.is_file()]
        bytes_removed = sum(path.stat().st_size for path in files)
        shutil.rmtree(resolved)
        removed.append({"path": str(resolved), "files": len(files), "bytes": bytes_removed})

    repair_dir = ROOT / "outputs" / "air_quality_repair_linear_idw"
    for name in LEGACY_COMPARISON_FILES:
        target = repair_dir / name
        resolved = ensure_within_outputs(target)
        if resolved.is_file():
            size = resolved.stat().st_size
            resolved.unlink()
            removed.append({"path": str(resolved), "files": 1, "bytes": size})
    return removed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--original-dir", type=Path, default=ORIGINAL_MONTHLY)
    parser.add_argument("--final-dir", type=Path, default=FINAL_MONTHLY)
    parser.add_argument("--repair-log", type=Path, default=REPAIR_LOG)
    parser.add_argument("--output-root", type=Path, default=EVALUATION_ROOT)
    parser.add_argument("--final-missing-dir", type=Path,
                        help="覆寫最終修復剩餘缺值報表位置。")
    parser.add_argument("--month", help="只評估 YYYY-MM；預設評估全年。")
    parser.add_argument("--keep-old", action="store_true", help="保留舊評估輸出；預設會先清除。")
    return parser


def run_step(script: str, arguments: list[str]) -> None:
    command = [sys.executable, "-u", str(Path(__file__).with_name(script)), *arguments]
    result = subprocess.run(command)
    if result.returncode:
        raise RuntimeError(f"{script} 執行失敗（exit {result.returncode}）。")


def run_monthly_plots(
    *, config: Path, input_dir: Path, output_dir: Path, repaired: bool,
    month: str | None,
) -> None:
    """Render independent month folders concurrently without changing plots."""
    month_pattern = re.compile(r"air_quality_hourly_selected_(\d{4}-\d{2})\.csv$")
    months = sorted(
        match.group(1)
        for path in input_dir.glob("air_quality_hourly_selected_*.csv")
        if (match := month_pattern.fullmatch(path.name))
    )
    if month:
        months = [month]
    if not months:
        raise FileNotFoundError(f"找不到月資料 CSV：{input_dir}")

    def render(selected_month: str) -> None:
        arguments = ["--config", str(config), "--input-dir", str(input_dir),
                     "--output-dir", str(output_dir), "--month", selected_month]
        if repaired:
            arguments.insert(2, "--repaired")
        run_step("plot_monthly_station_quality.py", arguments)

    errors = []
    with ThreadPoolExecutor(max_workers=min(3, len(months))) as executor:
        futures = {executor.submit(render, selected_month): selected_month for selected_month in months}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:  # noqa: BLE001 - preserve the month context.
                errors.append(f"{futures[future]}: {error}")
    if errors:
        raise RuntimeError("月圖評估失敗：" + "; ".join(errors))


def main() -> int:
    args = build_parser().parse_args()
    if args.month is not None:
        import re
        if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", args.month):
            raise SystemExit("--month 必須使用 YYYY-MM 格式。")
    output_root = resolve_output_root(args.output_root)
    if not args.keep_old:
        include_legacy = output_root == EVALUATION_ROOT.resolve()
        removed = remove_old_outputs(output_root, include_legacy=include_legacy)
        print(f"已清除舊評估輸出：{sum(item['files'] for item in removed):,} 個檔案。")
    original_quality = output_root / "original" / "data_quality"
    final_quality = output_root / "final_repaired" / "data_quality"
    original_monthly = output_root / "original" / "monthly_quality"
    final_monthly = output_root / "final_repaired" / "monthly_quality"
    comparison = output_root / "comparison"
    final_missing = args.final_missing_dir or output_root / "final_repaired" / "missing"
    common = ["--config", str(args.config)]
    month_args = ["--month", args.month] if args.month else []

    print("[1/6] 評估官方補值後、尚未線性／IDW 修復的資料：品質分析")
    run_step("analyze_air_quality_data_quality.py", [*common, "--input-dir", str(args.original_dir),
             "--output-dir", str(original_quality), *month_args])
    print("[2/6] 評估最終修復資料：品質分析")
    run_step("analyze_air_quality_data_quality.py", [*common, "--repaired", "--input-dir", str(args.final_dir),
             "--output-dir", str(final_quality), *month_args])
    print("[3/6] 產生原始資料折線／分布圖")
    run_monthly_plots(config=args.config, input_dir=args.original_dir, output_dir=original_monthly,
                      repaired=False, month=args.month)
    print("[4/6] 產生最終修復折線／分布圖")
    run_monthly_plots(config=args.config, input_dir=args.final_dir, output_dir=final_monthly,
                      repaired=True, month=args.month)
    print("[5/6] 產生原始與最終修復比較")
    run_step("plot_repair_completeness_comparison.py", [*common, "--raw-dir", str(args.original_dir),
             "--repaired-dir", str(args.final_dir), "--repair-log", str(args.repair_log),
             "--output-dir", str(comparison)])
    print("[6/6] 檢查最終修復後剩餘缺值")
    run_step("report_remaining_missing.py", ["--input-dir", str(args.final_dir), "--output-dir", str(final_missing)])
    print(f"\n評估完成；原始資料：{output_root / 'original'}；最終修復：{output_root / 'final_repaired'}；比較：{comparison}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: 評估流程失敗：{error}", file=sys.stderr)
        raise SystemExit(1)
