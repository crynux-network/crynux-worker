from crynux_worker.error_result import (
    classify_inference_exception,
    download_error_result,
    inference_error_result,
)


class TaskInvalid(ValueError):
    def __init__(self, reason: str):
        self.reason = reason

    def __str__(self) -> str:
        return self.reason


class ModelNotDownloaded(ValueError):
    def __str__(self) -> str:
        return "Task model not downloaded"


def test_classify_task_invalid():
    error_type, message = classify_inference_exception(
        TaskInvalid("The selected pipeline does not support strength")
    )
    assert error_type == "task_invalid"
    assert message == "The selected pipeline does not support strength"


def test_classify_model_not_downloaded():
    error_type, message = classify_inference_exception(ModelNotDownloaded())
    assert error_type == "model_not_downloaded"
    assert message == "Task model not downloaded"


def test_classify_execution_error():
    error_type, message = classify_inference_exception(RuntimeError("CUDA OOM"))
    assert error_type == "execution_error"
    assert message == "CUDA OOM"


def test_inference_error_result_fields():
    result = inference_error_result(TaskInvalid("bad args"), gpu_count=2)
    assert result.status == "error"
    assert result.error_type == "task_invalid"
    assert result.message == "bad args"
    assert result.gpu_count == 2
    assert "TaskInvalid" in result.traceback


def test_download_error_result_never_task_invalid():
    result = download_error_result(TaskInvalid("should not matter"), gpu_count=1)
    assert result.error_type == "download_error"
    assert result.message == "should not matter"
