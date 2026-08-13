"""
Code Execution Tool Router.

Endpoint for running Python code in an isolated subprocess with timeout and output capture.
"""

from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.tools.code_executor import CodeExecutor

router = APIRouter(prefix="/api/code", tags=["Code Execution Tool"])

_executor: Optional[CodeExecutor] = None


def get_executor() -> CodeExecutor:
    global _executor
    if _executor is None:
        _executor = CodeExecutor()
    return _executor


class CodeExecutionRequest(BaseModel):
    code: str
    timeout: Optional[int] = None


class CodeExecutionResponse(BaseModel):
    success: bool
    stdout: str
    stderr: str
    return_code: Optional[int]
    timed_out: bool


@router.post("/execute", response_model=CodeExecutionResponse)
async def execute_python_code(request: CodeExecutionRequest):
    """Execute a Python code string in an isolated subprocess."""
    if not request.code.strip():
        raise HTTPException(status_code=400, detail="Code string cannot be empty")

    executor = CodeExecutor(timeout=request.timeout) if request.timeout else get_executor()
    result = executor.run_python(request.code)

    return CodeExecutionResponse(
        success=result.success,
        stdout=result.stdout,
        stderr=result.stderr,
        return_code=result.return_code,
        timed_out=result.timed_out
    )
