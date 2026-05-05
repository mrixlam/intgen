#!/usr/bin/env python3
"""
Generate tests/test_coverage.csv with per-test coverage percentages.

Each row shows what percentage of intgen/ source code a single test covers,
using coverage.py dynamic context tracking (one pytest run, not 1917 separate runs).

Usage:
    python tests/generate_coverage_csv.py
    python tests/generate_coverage_csv.py --skip-run          # reuse existing .coverage
    python tests/generate_coverage_csv.py --output custom.csv
    python tests/generate_coverage_csv.py -v                  # verbose progress

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import csv
import glob
import sys
import argparse
import subprocess
import warnings
from pathlib import Path
from typing import Dict, FrozenSet, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-run", action="store_true",
                   help="Skip pytest run; use an existing .coverage file")
    p.add_argument("--output", metavar="PATH",
                   help="Output CSV path (default: tests/test_coverage.csv)")
    p.add_argument("--coverage-file", metavar="PATH",
                   help="Path to .coverage SQLite file (default: <project_root>/.coverage)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Print per-step progress")
    return p.parse_args()


def collect_test_ids(project_root: Path, python_exe: str, verbose: bool) -> List[str]:
    """Return test node IDs in collection order via pytest --collect-only."""
    cmd = [
        python_exe, "-m", "pytest", "tests/",
        "--collect-only", "-q",
        "-o", "addopts=",       # override -ra -vv --strict-markers from pyproject.toml
        "-p", "no:warnings",
    ]
    if verbose:
        print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(project_root))
    test_ids = [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip().startswith("tests/") and "::" in line.strip()
    ]
    if not test_ids:
        raise RuntimeError(
            f"No test IDs collected (returncode={result.returncode}).\n"
            f"stderr: {result.stderr[:800]}"
        )
    return test_ids


def run_coverage(project_root: Path, python_exe: str, coverage_file: Path, verbose: bool) -> None:
    """Run pytest with per-test context tracking; writes .coverage to coverage_file."""
    import os

    cmd = [
        python_exe, "-m", "pytest", "tests/",
        "--cov=intgen",
        "--cov-context=test",
        "--cov-report=",        # disable all text/HTML reports
        "-q",
        "-o", "addopts=",       # suppress -ra -vv to keep stdout manageable
        "-p", "no:warnings",
    ]
    env = os.environ.copy()
    env["COVERAGE_FILE"] = str(coverage_file)  # explicit path, no ambiguity
    print(f"  Command: {' '.join(cmd)}")
    sys.stdout.flush()
    subprocess.run(cmd, check=False, cwd=str(project_root), env=env)


def compute_total_executable_lines(
    project_root: Path,
) -> Tuple[int, Dict[str, FrozenSet[int]]]:
    """Return (total_stmts, stmts_by_file) using AST-based analysis via coverage.py."""
    import os
    from coverage import Coverage  # imported here to keep startup fast

    src_files = sorted(
        f for f in glob.glob(str(project_root / "intgen" / "**" / "*.py"), recursive=True)
        if "intgen/download" not in f
    )

    # Use a throw-away data file so this Coverage object never touches .coverage.
    # Coverage(config_file=False) with no data_file defaults to .coverage, and
    # cov.start() erases that file to start fresh — which would wipe the test run data.
    tmp_data_file = str(project_root / ".coverage.analysis_tmp")
    try:
        cov = Coverage(config_file=False, data_file=tmp_data_file)
        cov.start()
        cov.stop()

        total_stmts = 0
        stmts_by_file: Dict[str, FrozenSet[int]] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for abs_path in src_files:
                try:
                    _, stmts, _, _, _ = cov.analysis2(abs_path)
                    stmts_by_file[abs_path] = frozenset(stmts)
                    total_stmts += len(stmts)
                except Exception as exc:
                    print(f"  WARNING: could not analyse {abs_path}: {exc}", file=sys.stderr)
    finally:
        if os.path.exists(tmp_data_file):
            os.unlink(tmp_data_file)

    return total_stmts, stmts_by_file


def build_context_coverage_map(
    coverage_file: Path,
    project_root: Path,
    verbose: bool,
) -> Dict[str, int]:
    """
    Load .coverage and count, per |run context, how many intgen/ lines were hit.

    Uses contexts_by_lineno() — one SQL query per source file — rather than
    one query per (test × file) combination, keeping the extraction fast.

    Returns {test_node_id + '|run': covered_line_count}.
    """
    from coverage import Coverage

    cov = Coverage(data_file=str(coverage_file), config_file=False)
    cov.load()  # CRITICAL: must call before any data queries
    data = cov.get_data()

    # Validate that context tracking was used
    all_contexts = data.measured_contexts()
    run_contexts = {ctx for ctx in all_contexts if ctx.endswith("|run")}
    if not run_contexts:
        raise RuntimeError(
            "No '|run' contexts found in coverage data.\n"
            "Re-run without --skip-run, or re-run pytest with --cov-context=test."
        )

    # Only process intgen/ source files, not test files
    src_files = sorted(
        f for f in data.measured_files()
        if "intgen" in f and "tests" not in f and "intgen/download" not in f
    )
    if not src_files:
        raise RuntimeError(
            "No intgen/ source files in coverage data. "
            "Was pytest run with --cov=intgen?"
        )

    if verbose:
        print(f"  Processing {len(src_files)} source files × {len(run_contexts)} run contexts")

    covered_lines: Dict[str, int] = {}
    for abs_path in src_files:
        lineno_ctx_map = data.contexts_by_lineno(abs_path)
        for _lineno, ctxs in lineno_ctx_map.items():
            for ctx in ctxs:
                if ctx.endswith("|run"):
                    covered_lines[ctx] = covered_lines.get(ctx, 0) + 1

    return covered_lines


def write_csv(
    test_ids: List[str],
    covered_lines: Dict[str, int],
    total_stmts: int,
    output_path: Path,
    verbose: bool,
) -> None:
    """Write the CSV file; skipped/missing tests get coverage=0.0."""
    rows = []
    for idx, node_id in enumerate(test_ids, start=1):
        filename, test_name = node_id.split("::", 1)
        lines_hit = covered_lines.get(node_id + "|run", 0)
        coverage_pct = round(lines_hit / total_stmts * 100, 4) if total_stmts else 0.0
        rows.append({"index": idx, "filename": filename, "test_name": test_name, "coverage": coverage_pct})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["index", "filename", "test_name", "coverage"])
        writer.writeheader()
        writer.writerows(rows)

    if verbose:
        n_nonzero = sum(1 for r in rows if r["coverage"] > 0)
        print(f"  {len(rows)} rows written")
        print(f"  Tests with coverage > 0: {n_nonzero} / {len(rows)}")
        if rows:
            top = sorted(rows, key=lambda r: r["coverage"], reverse=True)[0]
            print(f"  Highest: {top['test_name']} = {top['coverage']:.4f}%")


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).parent.parent

    coverage_file = Path(args.coverage_file) if args.coverage_file else project_root / ".coverage"
    output_path = Path(args.output) if args.output else project_root / "tests" / "test_coverage.csv"
    python_exe = sys.executable

    # Step 1: collect test IDs
    print("Step 1/5  Collecting test IDs...")
    test_ids = collect_test_ids(project_root, python_exe, args.verbose)
    print(f"          {len(test_ids)} tests collected")

    # Step 2: run tests (or validate existing coverage file)
    if args.skip_run:
        if not coverage_file.exists():
            sys.exit(f"ERROR: --skip-run given but {coverage_file} does not exist.")
        print(f"Step 2/5  Skipping test run — using {coverage_file}")
    else:
        print("Step 2/5  Running tests with coverage context tracking (this takes a while)...")
        sys.stdout.flush()
        run_coverage(project_root, python_exe, coverage_file, args.verbose)
        # Validate that coverage data was written with contexts
        from coverage import Coverage as _Cov
        _check = _Cov(data_file=str(coverage_file), config_file=False)
        _check.load()
        _run_ctxs = [c for c in _check.get_data().measured_contexts() if c.endswith("|run")]
        if not _run_ctxs:
            sys.exit(
                f"ERROR: {coverage_file} has no |run contexts after test run.\n"
                "Check that pytest-cov and --cov-context=test are working correctly."
            )
        print(f"          Coverage data written to {coverage_file} ({len(_run_ctxs)} |run contexts)")

    # Step 3: total executable lines (denominator)
    print("Step 3/5  Computing total executable lines in intgen/...")
    total_stmts, stmts_by_file = compute_total_executable_lines(project_root)
    print(f"          {total_stmts} executable statements across {len(stmts_by_file)} files")

    # Step 4: per-test coverage counts
    print("Step 4/5  Extracting per-test coverage from .coverage database...")
    covered_lines = build_context_coverage_map(coverage_file, project_root, args.verbose)
    print(f"          {len(covered_lines)} test contexts with coverage data")

    # Step 5: write CSV
    print("Step 5/5  Writing CSV...")
    write_csv(test_ids, covered_lines, total_stmts, output_path, args.verbose)
    print(f"\nDone — {output_path}")


if __name__ == "__main__":
    main()
