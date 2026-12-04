"""Shared readiness check for the Dashboard and the MCP classification planner."""

from app.models.base import ModelError, TaskType


def target_missing_count(dataset, column):
    missing = column["missing_count"]
    if dataset.get("submission_id_column"):
        return missing - dataset["test_missing_counts"][column["name"]]
    return missing


def classification_readiness(dataset):
    name = dataset["target_column"]
    candidates = [column for column in dataset["columns"] if column["name"] != name
                  and not column["missing_count"] and not column["unique_count_is_lower_bound"]
                  and 2 <= column["unique_count"] <= 50]
    candidates.sort(key=lambda item: (item["dtype"] == "numeric", item["unique_count"]))
    details = {"target_column": name, "candidates": [
        {"column": item["name"], "unique_count": item["unique_count"]} for item in candidates[:5]]}
    if name is None:
        return {"code": "TARGET_CONFIRMATION_REQUIRED", "message": "请先选择并保存分类目标列。", "details": details}
    column = next(item for item in dataset["columns"] if item["name"] == name)
    count, missing = column["unique_count"], target_missing_count(dataset, column)
    details.update(dtype=column["dtype"], unique_count=count, missing_count=missing,
                   unique_count_is_lower_bound=column["unique_count_is_lower_bound"])
    if missing:
        message = f"目标列「{name}」有 {missing} 个缺失值。请清理数据后重新上传，或选择另一个目标列。"
    elif count < 2:
        message = f"目标列「{name}」只有 {count} 个类别。请改选至少有两个类别的标签列。"
    elif column["unique_count_is_lower_bound"] or count > 50:
        observed = f"至少 {count}" if column["unique_count_is_lower_bound"] else str(count)
        if column["dtype"] == "numeric":
            message = (f"数值列「{name}」有 {observed} 个不同值，超过分类上限 50。"
                       "如果要预测连续数值，应使用回归；如果要预测类别，请选择实际的标签列。")
        else:
            message = f"目标列「{name}」有 {observed} 个类别。请选择类别数在 2–50 之间的标签列。"
    else:
        minimum = (dataset["target_summary"] or {}).get("minimum_class_count")
        if minimum is not None and minimum >= 5:
            return None
        details["minimum_class_count"] = minimum
        observed = f"最少的类别只有 {minimum} 条样本。" if minimum is not None else ""
        return {"code": "INSUFFICIENT_CLASS_SAMPLES", "message": f"目标列「{name}」{observed}每个类别至少需要 5 条样本。",
                "details": details}
    return {"code": "INVALID_CLASSIFICATION_TARGET", "message": message, "details": details}


def require_classification_target(dataset):
    error = classification_readiness(dataset)
    if error:
        raise ModelError(error["code"], error["message"], details=error.get("details"))


def regression_readiness(dataset):
    name = dataset["target_column"]
    if name is None:
        return {"code": "TARGET_CONFIRMATION_REQUIRED", "message": "请先选择并保存要预测的数值列。"}
    column = next(item for item in dataset["columns"] if item["name"] == name)
    if column["dtype"] != "numeric" or target_missing_count(dataset, column):
        return {"code": "NUMERIC_TARGET_REQUIRED", "message": f"回归目标列「{name}」必须是完整的有限数值。"}
    return None


def require_task_target(dataset, task_type):
    target = dataset["target_column"]
    if target and dataset.get("submission_id_column"):
        if dataset["test_missing_counts"][target] != dataset["partition_counts"]["test"]:
            raise ModelError("HOLDOUT_LABELS_PRESENT", "提交任务的测试标签须单独保存，输入数据中的测试目标列必须为空。")
    if task_type == TaskType.CLASSIFICATION:
        require_classification_target(dataset)
    if task_type == TaskType.REGRESSION and (error := regression_readiness(dataset)):
        raise ModelError(error["code"], error["message"])
