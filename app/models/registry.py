"""Allowlist and parameter contracts. No estimator classes or user import paths."""

from copy import deepcopy
from importlib.util import find_spec

from app.models.base import (ExecutionConfig, ExecutionRequirements, ModelError, ModelSpec, NumericSearchRange, ParameterSpec,
                             PreprocessingRequirements, TaskType)

METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc")
PROBABILITY_SUBMISSION_METRICS = frozenset(("roc_auc", "normalized_gini", "average_precision"))
CAPABILITIES = ("train", "evaluate", "predict", "predict_proba", "save_model")

_SPECS = {
    "LogisticRegression": ModelSpec(
        model_name="LogisticRegression", framework="sklearn", task_type=TaskType.CLASSIFICATION,
        adapter="ScikitLearnAdapter", description="逻辑回归；数值标准化与稀疏类别编码。",
        parameter_space={
            "C": ParameterSpec(kind="float", low=1e-4, high=1000, log=True, default=1.0),
            "max_iter": ParameterSpec(kind="int", low=50, high=3000, default=500),
            "class_weight": ParameterSpec(kind="categorical", choices=(None, "balanced"), default=None),
        }, supported_metrics=METRICS, capabilities=CAPABILITIES,
    ),
    "RandomForestClassifier": ModelSpec(
        model_name="RandomForestClassifier", framework="sklearn", task_type=TaskType.CLASSIFICATION,
        adapter="ScikitLearnAdapter", description="随机森林；Estimator 内部固定 n_jobs=1。",
        parameter_space={
            "n_estimators": ParameterSpec(kind="int", low=10, high=500, default=100),
            "max_depth": ParameterSpec(kind="categorical", choices=(None, 3, 5, 10, 20, 30), default=None),
            "min_samples_split": ParameterSpec(kind="int", low=2, high=20, default=2),
            "min_samples_leaf": ParameterSpec(kind="int", low=1, high=20, default=1),
            "max_features": ParameterSpec(kind="categorical", choices=("sqrt", "log2", None), default="sqrt"),
            "class_weight": ParameterSpec(kind="categorical", choices=(None, "balanced"), default=None),
        }, supported_metrics=METRICS, capabilities=CAPABILITIES,
    ),
}

# Existing SQLite plans and pending approvals retain the exact two historical specifications.
_LEGACY_SPECS = {}
for _name, _spec in _SPECS.items():
    _snapshot = _spec.model_dump(mode="json", exclude={"estimator_class": True, "preprocessing_requirements": True, "validation_rules": True,
                                "execution_requirements": {"maximum_rows", "pairwise"},
                                "parameter_space": {"__all__": {"active_when"}}})
    _LEGACY_SPECS[_name] = _snapshot

CLASS_METRICS = (*METRICS, "average_precision", "normalized_gini")
REG_METRICS = ("mae", "mse", "rmse", "r2", "mape", "rmsle")
CLUSTER_METRICS = ("silhouette", "calinski_harabasz", "davies_bouldin", "ari", "nmi")
MINIMIZE = frozenset(("mae", "mse", "rmse", "mape", "rmsle", "davies_bouldin", "reconstruction_error"))
DEFAULT_METRIC = dict(zip(TaskType, ("accuracy", "rmse", "silhouette", "trustworthiness")))
CORE = ("train", "evaluate", "save_model")


def metric_direction(metric):
    return "minimize" if metric in MINIMIZE else "maximize"


def integer(low, high, default):
    return ParameterSpec(kind="int", low=low, high=high, default=default)


def real(low, high, default, *, log=False, active_when=None):
    return ParameterSpec(kind="float", low=low, high=high, default=default, log=log, active_when=active_when or {})


def choice(default, *options, active_when=None):
    return ParameterSpec(kind="categorical", default=default, choices=options, active_when=active_when or {})


def register(name, module, task, description, parameters, metrics, capabilities, *, standardize=False,
             sparse=False, nonnegative=False, rows=None, pairwise=False, rules=(), framework="sklearn"):
    module_path = f"sklearn.{module}" if framework == "sklearn" else module
    _SPECS[name] = ModelSpec(
        model_name=name, framework=framework, task_type=task, adapter="ScikitLearnAdapter",
        estimator_class=f"{module_path}.{name}", description=description, parameter_space=parameters,
        supported_metrics=metrics, capabilities=(*CORE, *capabilities), validation_rules=rules,
        preprocessing_requirements=PreprocessingRequirements(standardize=standardize, sparse_encoding=sparse,
                                                              nonnegative=nonnegative),
        execution_requirements=ExecutionRequirements(maximum_rows=rows, pairwise=pairwise),
    )


CLASS = TaskType.CLASSIFICATION
REG = TaskType.REGRESSION
CLUSTER = TaskType.CLUSTERING
REDUCE = TaskType.DIMENSIONALITY_REDUCTION

_FOREST = _SPECS["RandomForestClassifier"].parameter_space
register("LogisticRegression", "linear_model", CLASS, _SPECS["LogisticRegression"].description,
         _SPECS["LogisticRegression"].parameter_space, CLASS_METRICS,
         ("predict", "predict_proba", "decision_function", "sparse_input"), standardize=True, sparse=True)
register("RandomForestClassifier", "ensemble", CLASS, _SPECS["RandomForestClassifier"].description,
         _FOREST, CLASS_METRICS, ("predict", "predict_proba", "sparse_input"), sparse=True)
_GAMMA = choice("scale", "scale", "auto", 0.01, 0.1, 1.0, active_when={"kernel": ("rbf",)})
_SVM = {"C": real(0.01, 100, 1.0, log=True), "kernel": choice("rbf", "rbf", "linear"), "gamma": _GAMMA}
_HIST = {"learning_rate": real(0.02, 0.3, 0.1, log=True), "max_iter": integer(30, 200, 100),
         "max_leaf_nodes": integer(7, 63, 31), "min_samples_leaf": integer(3, 30, 10),
         "l2_regularization": real(0, 2, 0)}
register("SVC", "svm", CLASS, "支持向量分类；使用决策分数计算排序指标。", _SVM, CLASS_METRICS,
         ("predict", "decision_function", "sparse_input"), standardize=True, sparse=True, rows=5000, pairwise=True,
         rules=("线性核不使用 gamma。",))
register("HistGradientBoostingClassifier", "ensemble", CLASS, "基于直方图的梯度提升分类。", _HIST,
         CLASS_METRICS, ("predict", "predict_proba", "decision_function"))

register("LinearRegression", "linear_model", REG, "最小二乘回归基线。",
         {"fit_intercept": choice(True, True, False)}, REG_METRICS, ("predict", "sparse_input"), standardize=True, sparse=True)
register("RandomForestRegressor", "ensemble", REG, "多棵树的预测均值回归。",
         {**{name: value for name, value in _FOREST.items() if name != "class_weight"},
          "max_features": choice(1.0, 1.0, "sqrt", "log2")}, REG_METRICS, ("predict", "sparse_input"), sparse=True)
register("SVR", "svm", REG, "支持向量回归。", {**_SVM, "epsilon": real(0.01, 1, 0.1, log=True)},
         REG_METRICS, ("predict", "sparse_input"), standardize=True, sparse=True, rows=5000, pairwise=True,
         rules=("线性核不使用 gamma。",))
register("HistGradientBoostingRegressor", "ensemble", REG, "基于直方图的梯度提升回归。", _HIST,
         REG_METRICS, ("predict",))

register("KMeans", "cluster", CLUSTER, "用质心划分样本，可给新样本分配簇。",
         {"n_clusters": integer(2, 12, 3), "n_init": integer(5, 15, 10)}, CLUSTER_METRICS,
         ("predict", "fit_predict", "sparse_input"), standardize=True, sparse=True)
register("DBSCAN", "cluster", CLUSTER, "按密度聚类并标记噪声点。",
         {"eps": real(0.05, 2.5, 0.5, log=True), "min_samples": integer(2, 15, 4)}, CLUSTER_METRICS,
         ("fit_predict", "sparse_input"), standardize=True, sparse=True, rows=4000, pairwise=True,
         rules=("不支持新样本预测；噪声点不进入内部聚类指标。",))
register("AgglomerativeClustering", "cluster", CLUSTER, "自底向上合并样本形成分层聚类。",
         {"n_clusters": integer(2, 12, 3), "linkage": choice("ward", "ward", "complete", "average")},
         CLUSTER_METRICS, ("fit_predict",), standardize=True, rows=3000, pairwise=True,
         rules=("不支持新样本预测；使用欧氏距离。",))
register("GaussianMixture", "mixture", CLUSTER, "用高斯混合分布给出簇与归属概率。",
         {"n_components": integer(2, 12, 3), "covariance_type": choice("diag", "diag", "spherical"),
          "reg_covar": real(1e-6, 0.01, 1e-6, log=True)}, CLUSTER_METRICS,
         ("predict", "predict_proba", "fit_predict"), standardize=True)

_EMBEDDING = ("reconstruction_error", "trustworthiness")
_COMPONENTS = {"n_components": integer(1, 12, 1)}
register("PCA", "decomposition", REDUCE, "对经过预处理的稠密特征做主成分分析。", _COMPONENTS,
         ("explained_variance_ratio", *_EMBEDDING), ("transform", "inverse_transform"), standardize=True)
register("TruncatedSVD", "decomposition", REDUCE, "对稀疏编码矩阵做截断奇异值分解。",
         {**_COMPONENTS, "n_iter": integer(4, 12, 6)}, ("explained_variance_ratio", *_EMBEDDING),
         ("transform", "inverse_transform", "sparse_input"), sparse=True)
register("NMF", "decomposition", REDUCE, "非负矩阵分解。",
         {**_COMPONENTS, "max_iter": integer(100, 400, 250)}, _EMBEDDING,
         ("transform", "inverse_transform", "sparse_input"), sparse=True, nonnegative=True,
         rules=("数值输入必须非负；不会自动平移或截断负值。",))
register("KernelPCA", "decomposition", REDUCE, "核主成分分析；支持近似逆变换。",
         {**_COMPONENTS, "kernel": choice("rbf", "rbf", "linear"),
          "gamma": real(0.01, 2, 0.1, log=True, active_when={"kernel": ("rbf",)}),
          "alpha": real(0.01, 5, 1.0, log=True)}, _EMBEDDING, ("transform", "inverse_transform"), standardize=True,
         rows=2000, pairwise=True, rules=("近似逆变换用于重建误差；线性核不使用 gamma。",))

BOOSTING_PACKAGES = {"xgboost": "xgboost-cpu", "lightgbm": "lightgbm"}
_BOOST = {"n_estimators": integer(30, 500, 100), "learning_rate": real(0.01, 0.3, 0.1, log=True),
          "max_depth": integer(2, 12, 6), "colsample_bytree": real(0.5, 1, 1.0),
          "reg_lambda": real(0, 10, 1.0)}
for _module, _prefix, _space in (
    ("xgboost", "XGB", {**_BOOST, "min_child_weight": real(1, 20, 1.0)}),
    ("lightgbm", "LGBM", {**_BOOST, "num_leaves": integer(7, 63, 31), "min_child_samples": integer(5, 80, 20)}),
):
    if find_spec(_module) is None:
        continue
    register(f"{_prefix}Classifier", _module, CLASS, f"{_module} 梯度提升树分类。", _space,
             CLASS_METRICS, ("predict", "predict_proba", "sparse_input"), sparse=True, framework=_module)
    register(f"{_prefix}Regressor", _module, REG, f"{_module} 梯度提升树回归。", _space,
             REG_METRICS, ("predict", "sparse_input"), sparse=True, framework=_module)

# Reviewed extensions to the default search ranges. Other numeric parameters can narrow their default ranges.
for _names, _limits in (
    (("LogisticRegression",), {"C": (0.000001, 10000)}),
    (("RandomForestClassifier", "RandomForestRegressor"), {"n_estimators": (5, 800)}),
    (("HistGradientBoostingClassifier", "HistGradientBoostingRegressor"),
     {"learning_rate": (0.005, 0.5), "max_iter": (10, 300)}),
):
    for _name in _names:
        _SPECS[_name] = _SPECS[_name].model_copy(update={
            "search_limits": {key: NumericSearchRange(low=low, high=high) for key, (low, high) in _limits.items()},
        })


def list_models(task_type: TaskType | None = None) -> list[ModelSpec]:
    return [spec.model_copy(deep=True) for spec in _SPECS.values() if task_type is None or spec.task_type == task_type]


def get_model_spec(model_name: str) -> ModelSpec:
    if model_name not in _SPECS:
        raise ModelError("MODEL_NOT_FOUND", "该模型未注册。", {"model_name": model_name}, 404)
    return _SPECS[model_name].model_copy(deep=True)


def spec_snapshot_matches(model_name, snapshot):
    current = get_model_spec(model_name).model_dump(mode="json")
    if "search_limits" not in snapshot:
        current.pop("search_limits", None)
    if snapshot == current or snapshot == _LEGACY_SPECS.get(model_name):
        return True
    # Existing approval snapshots predate the two additive benchmark metrics.
    current["supported_metrics"] = [name for name in current["supported_metrics"] if name not in {"normalized_gini", "rmsle"}]
    return snapshot == current


def model_search_spec(spec, overrides, fixed=None):
    if not overrides:
        return spec
    fixed = fixed or {}
    space = spec.parameter_space.copy()
    for name, requested in overrides.items():
        definition = space.get(name)
        if definition is None or definition.kind == "categorical" or name in fixed:
            raise ModelError("INVALID_SEARCH_PARAMETER", f"{spec.model_name}.{name} 需为未固定的数值参数。")
        if any(parent in fixed and fixed[parent] not in choices for parent, choices in definition.active_when.items()):
            raise ModelError("INACTIVE_PARAMETER", f"当前模型配置不使用参数 {name}。")
        bounds = NumericSearchRange.model_validate(requested)
        limits = spec.search_limits.get(name)
        lower, upper = (limits.low, limits.high) if limits else (definition.low, definition.high)
        if not lower <= bounds.low <= bounds.high <= upper:
            raise ModelError("SEARCH_RANGE_OUT_OF_LIMITS", f"{spec.model_name}.{name} 的执行范围为 {lower:g}–{upper:g}。",
                             {"model_name": spec.model_name, "parameter": name, "low": lower, "high": upper})
        if definition.kind == "int" and (type(bounds.low) is not int or type(bounds.high) is not int):
            raise ModelError("SEARCH_RANGE_INTEGER_REQUIRED", f"{spec.model_name}.{name} 的区间端点必须为整数。")
        default = min(max(definition.default, bounds.low), bounds.high)
        space[name] = definition.model_copy(update={"low": bounds.low, "high": bounds.high, "default": default})
    return spec.model_copy(update={"parameter_space": space})


def validate_model_params(model_name: str | ModelSpec, parameters: dict | None = None) -> dict:
    spec = model_name if isinstance(model_name, ModelSpec) else get_model_spec(model_name)
    parameters = {} if parameters is None else parameters
    unknown = set(parameters) - spec.parameter_space.keys()
    if unknown:
        raise ModelError("UNKNOWN_PARAMETER", "包含未注册的参数。", {"parameters": sorted(unknown)})
    resolved = {}
    for name, definition in spec.parameter_space.items():
        if definition.is_active(resolved):
            resolved[name] = definition.validate_value(name, parameters.get(name, deepcopy(definition.default)))
        elif name in parameters:
            raise ModelError("INACTIVE_PARAMETER", f"当前模型配置不使用参数 {name}。", {"parameter": name})
    return resolved


def validate_fixed_parameters(spec, parameters):
    for name in parameters:
        definition = spec.parameter_space.get(name)
        if definition and definition.active_when.keys() - parameters.keys():
            raise ModelError("CONDITIONAL_PARAMETER", f"固定 {name} 时也须固定决定其是否生效的参数。")


def validate_config(model_name: str | ModelSpec, task_type: TaskType, parameters: dict | None = None,
                    metrics: tuple[str, ...] | None = None, execution: ExecutionConfig | None = None):
    spec = model_name if isinstance(model_name, ModelSpec) else get_model_spec(model_name)
    if spec.task_type != task_type:
        raise ModelError("TASK_MISMATCH", "模型与任务类型不匹配。")
    resolved = validate_model_params(spec, parameters)
    if metrics is not None and (not metrics or set(metrics) - set(spec.supported_metrics)):
        raise ModelError("UNSUPPORTED_METRIC", "评价指标不在模型支持范围内。")
    execution = execution or ExecutionConfig()
    requirements = spec.execution_requirements
    if execution.feature_selection_k is not None and task_type not in {TaskType.CLASSIFICATION, TaskType.REGRESSION}:
        raise ModelError("FEATURE_SELECTION_REQUIRES_TARGET", "按目标列选择特征适用于分类和回归。")
    if execution.device not in requirements.supported_devices or execution.cpu_threads != requirements.cpu_threads:
        raise ModelError("UNSUPPORTED_RESOURCE", "当前 sklearn 适配器仅允许 CPU、每 Trial 一个计算线程。")
    if execution.memory_limit_mb < requirements.minimum_memory_mb:
        raise ModelError("INSUFFICIENT_MEMORY_BUDGET", "内存预算低于模型最低要求。")
    return resolved


def get_adapter(framework: str):
    # Only trusted, explicit factories. No dynamic imports derived from user input.
    if framework == "sklearn" or framework in BOOSTING_PACKAGES:
        from app.models.sklearn_adapter import ScikitLearnAdapter
        return ScikitLearnAdapter()
    if framework == "pytorch":
        raise ModelError("FRAMEWORK_NOT_IMPLEMENTED", "PyTorch 只预留扩展契约，当前没有训练实现。")
    raise ModelError("FRAMEWORK_NOT_SUPPORTED", "框架未注册。")


def create_estimator(model_name: str, parameters: dict, schema, execution: ExecutionConfig | None = None):
    spec = get_model_spec(model_name)
    execution = execution or ExecutionConfig()
    resolved = validate_config(model_name, spec.task_type, parameters, execution=execution)
    return get_adapter(spec.framework).create_model(spec, resolved, schema, execution)
