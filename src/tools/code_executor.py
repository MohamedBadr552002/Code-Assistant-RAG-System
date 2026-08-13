"""
Code Runner Tool.

The LLM never executes code itself — it only produces code. This tool is
invoked explicitly (e.g. by a "Run Code" button in the UI) and is
responsible for:

    - Executing the code in a controlled/isolated subprocess
    - Enforcing a timeout
    - Capturing stdout
    - Capturing stderr
    - Returning a structured result back to the assistant/UI
"""
import subprocess
import sys
import tempfile
import os
from dataclasses import dataclass
from typing import Optional

from src.config.config import settings


@dataclass
class ExecutionResult:
    success: bool
    stdout: str
    stderr: str
    return_code: Optional[int]
    timed_out: bool = False


class CodeExecutor:
    """Executes Python code strings in an isolated subprocess with a
    timeout. Note: true sandboxing (network/filesystem isolation) should
    be layered on top in production, e.g. via Docker or a restricted
    container/user with no network access — this class focuses on the
    execute/capture/timeout contract described in the spec."""

    def __init__(self, timeout: Optional[int] = None):
        self.timeout = timeout or settings.code_execution_timeout

    def run_python(self, code: str) -> ExecutionResult:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            return ExecutionResult(
                success=proc.returncode == 0,
                stdout=proc.stdout,
                stderr=proc.stderr,
                return_code=proc.returncode,
            )
        except subprocess.TimeoutExpired as e:
            return ExecutionResult(
                success=False,
                stdout=e.stdout or "",
                stderr=(e.stderr or "") + f"\n[Execution timed out after {self.timeout}s]",
                return_code=None,
                timed_out=True,
            )
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
