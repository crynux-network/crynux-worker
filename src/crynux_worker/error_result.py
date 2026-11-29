import sys
import traceback
from typing import Literal, Tuple

from pydantic import ValidationError

from crynux_worker.model import ErrorResult

WorkerErrorType = Literal[
    "task_invalid",
    "model_not_downloaded",
    "execution_error",
    "download_error",
]

_TASK_INVALID_TYPE_NAMES = frozenset({"TaskArgsInvalid", "TaskInvalid"})
_MODEL_NOT_DOWNLOADED_TYPE_NAMES = frozenset({"ModelNotDownloaded"})


def _exception_chain(exc: BaseException):
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        current = current.__cause__ or current.__context__


def classify_inference_exception(exc: BaseException) -> Tuple[WorkerErrorType, str]:
    for item in _exception_chain(exc):
        name = type(item).__name__
        if name in _TASK_INVALID_TYPE_NAMES:
            message = str(item).strip() or "Task args invalid"
            return "task_invalid", message
        if name in _MODEL_NOT_DOWNLOADED_TYPE_NAMES:
            message = str(item).strip() or "Task model not downloaded"
            return "model_not_downloaded", message
        if isinstance(item, ValidationError):
            return "task_invalid", "Task args invalid"

    # Schema failures are re-raised as ValueError("Task args invalid").
    if isinstance(exc, ValueError) and str(exc).strip() == "Task args invalid":
        return "task_invalid", "Task args invalid"

    message = str(exc).strip() or type(exc).__name__
    return "execution_error", message


def _format_traceback(exc: BaseException) -> str:
    # Prefer the active exception traceback when this helper is called from an
    # except block; otherwise format the provided exception object.
    if sys.exc_info()[1] is exc:
        return traceback.format_exc()
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def inference_error_result(exc: BaseException, gpu_count: int) -> ErrorResult:
    error_type, message = classify_inference_exception(exc)
    return ErrorResult(
        status="error",
        error_type=error_type,
        message=message,
        traceback=_format_traceback(exc),
        gpu_count=gpu_count,
    )


def download_error_result(exc: BaseException, gpu_count: int) -> ErrorResult:
    message = str(exc).strip() or type(exc).__name__
    return ErrorResult(
        status="error",
        error_type="download_error",
        message=message,
        traceback=_format_traceback(exc),
        gpu_count=gpu_count,
    )
