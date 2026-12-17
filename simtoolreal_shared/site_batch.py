"""Shared field checks for site records, offline identification and real trial imports."""

REQUIRED = (
    "batch_id",
    "tool_id",
    "task_ids",
    "device_inventory",
    "deployment_version",
    "checkpoint",
    "sim2sim_report",
    "tracking_report",
    "c_release",
    "safety_record",
    "fault_record",
    "timing_record",
    "command_feedback_log",
    "vision_log",
    "contact_log",
    "site_signoff",
    "open_items",
)


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def batch_issues(record, *, diagnostic=False):
    fields = ("batch_id", "tool_id", "task_ids") if diagnostic else REQUIRED
    issues = []
    for key in fields:
        if key not in record:
            issues.append(f"缺少字段 {key}")
            continue
        value = record[key]
        if value is None:
            issues.append(f"待填 {key}")
        elif key in ("task_ids", "open_items"):
            if not isinstance(value, list) or not all(has_text(item) for item in value):
                issues.append(f"{key} 必须为字符串列表")
            elif key == "task_ids" and not value:
                issues.append("待填 task_ids")
        elif not has_text(value):
            issues.append(f"待填 {key}")
    return issues


def require_batch_fields(record, *, diagnostic=False):
    issues = batch_issues(record, diagnostic=diagnostic)
    if issues:
        raise ValueError("，".join(issues))
