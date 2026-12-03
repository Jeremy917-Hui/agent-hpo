"""Versioned, built-in planning instructions. Skills grant no tools or permissions."""

SKILLS = {
    "dataset-audit@1": "检查目标缺失、类别不平衡和样本不足。目标列与任务含义不清时，请用户确认。",
    "sklearn-modeling@1": "只选择已注册的模型。说明线性基线与树模型的用途，并用模型规格约束参数。",
    "experiment-design@1": "从明确的总预算出发，保留复现种子，避免将目标派生列、重复标识或测试集用于模型选择。",
    "model-evaluation@1": "指标与用户目标一致。类别不平衡时说明 Macro F1 或 ROC-AUC 的含义，区分验证分数和独立测试分数。",
}


def apply_skills(prompt, enabled):
    if not enabled:
        return prompt
    return prompt + "\n规划技能\n" + "\n".join(f"- {name}：{guidance}" for name, guidance in SKILLS.items())
