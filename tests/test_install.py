"""The README quickstart has to work after a plain `pip install -e .`."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_package_declares_every_runtime_requirement() -> None:
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    required = (ROOT / "requirements.txt").read_text(encoding="utf-8").split()
    assert sorted(declared["project"]["dependencies"]) == sorted(required)


def test_cli_imports_a_target_from_the_current_folder(tmp_path: Path) -> None:
    (tmp_path / "my_bot.py").write_text("def answer(case):\n    return 'hi'\n", encoding="utf-8")
    (tmp_path / "cases.jsonl").write_text("", encoding="utf-8")
    # Same as the installed `evalgate` command: unlike `python -m`, it does not
    # put the current folder on sys.path.
    code = (
        "import sys; sys.path = [p for p in sys.path if p]; "
        "from evalgate.cli import _build_adapter; print(_build_adapter('my_bot:answer').name)"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}  # CI runs tests before installing
    result = subprocess.run(
        [sys.executable, "-P", "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.stdout.strip() == "my_bot:answer", result.stderr
