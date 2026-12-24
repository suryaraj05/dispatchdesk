"""Run pytest and write evals/latest_results.json from real results + BENCHMARKS.md.

Nothing in the JSON is hardcoded: counts come from the JUnit XML of this run, scenario
names/docs from the test modules, latency figures from BENCHMARKS.md as recorded there.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "latest_results.json"
BENCHMARKS = ROOT / "BENCHMARKS.md"


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _docstrings(py_file: Path) -> dict[str, str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            doc = ast.get_docstring(node) or ""
            out[node.name] = doc.splitlines()[0] if doc else node.name.replace("_", " ")
    return out


def _section_blurbs() -> dict[str, str]:
    """Section letters from the guardrail module docstring (A. dirty-data ...)."""
    text = (ROOT / "evals" / "test_deployment_guardrails.py").read_text(encoding="utf-8")
    blurbs: dict[str, str] = {}
    for m in re.finditer(r"^([A-E])\.\s+(.+)$", text, re.M):
        blurbs[m.group(1).lower()] = m.group(2).strip()
    return blurbs


def _parse_benchmarks(md: str) -> dict:
    """Pull recorded figures out of BENCHMARKS.md. Missing sections stay absent (never invented)."""
    data: dict = {"source": "BENCHMARKS.md"}
    m = re.search(r"Unsafe allows:\s+(\d+)", md)
    if m:
        data["unsafe_allows"] = int(m.group(1))
    m = re.search(r"\*\*(\d+)/(\d+) turns \(([\d.]+)%\)\*\*", md)
    if m:
        data["policy_turns_passed"] = int(m.group(1))
        data["policy_turns_total"] = int(m.group(2))
        data["policy_pass_rate_pct"] = float(m.group(3))
    rows = []
    for line in md.splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Stage" in line or "What was measured" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) >= 2:
            rows.append(cells)
    data["tables"] = rows
    live = re.search(r"## Live voice path.*?(?=\n## |\Z)", md, re.S)
    if live:
        data["live_voice_markdown"] = live.group(0).strip()
    return data


def _run_pytest(junit: Path) -> int:
    cmd = [sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}"]
    return subprocess.call(cmd, cwd=ROOT)


def _cases(junit: Path) -> tuple[dict, list[dict]]:
    root = ET.parse(junit).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "passed": 0}
    cases: list[dict] = []
    docs_cache: dict[str, dict[str, str]] = {}
    blurbs = _section_blurbs()
    for suite in suites:
        for key in ("tests", "failures", "errors", "skipped"):
            totals[key] += int(suite.attrib.get(key, 0))
        for case in suite.findall("testcase"):
            name = case.attrib.get("name", "")
            classname = case.attrib.get("classname", "")
            failed = case.find("failure") is not None or case.find("error") is not None
            skipped = case.find("skipped") is not None
            status = "failed" if failed else ("skipped" if skipped else "passed")
            module = classname.replace(".", "/") + ".py"
            path = ROOT / module
            if module not in docs_cache:
                docs_cache[module] = _docstrings(path) if path.is_file() else {}
            letter = name[5] if name.startswith("test_") and len(name) > 5 and name[5] in "abcde" else ""
            cases.append({
                "name": name,
                "classname": classname,
                "status": status,
                "time_s": float(case.attrib.get("time") or 0),
                "description": docs_cache[module].get(name, name.replace("_", " ")),
                "suite": blurbs.get(letter, classname),
            })
    totals["passed"] = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    return totals, cases


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        junit = Path(tmp) / "pytest.xml"
        code = _run_pytest(junit)
        if not junit.is_file():
            print("pytest produced no JUnit XML", file=sys.stderr)
            return 1
        totals, cases = _cases(junit)
    adversarial = [c for c in cases if c["classname"].startswith("evals.")]
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain")),
        "pytest": totals,
        "adversarial": {
            "total": len(adversarial),
            "passed": sum(1 for c in adversarial if c["status"] == "passed"),
            "failed": sum(1 for c in adversarial if c["status"] != "passed"),
            "cases": adversarial,
        },
        "benchmarks": _parse_benchmarks(BENCHMARKS.read_text(encoding="utf-8") if BENCHMARKS.is_file() else ""),
        "all_cases": cases,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}  pytest {totals['passed']}/{totals['tests']}  adversarial {payload['adversarial']['passed']}/{payload['adversarial']['total']}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
