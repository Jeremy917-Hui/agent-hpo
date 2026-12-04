"""sklearn-specific data splitting, leak-safe pipelines, training and metrics."""

import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import psutil
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import KernelPCA, NMF, PCA, TruncatedSVD
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import SelectKBest, f_classif, r_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, average_precision_score, calinski_harabasz_score,
                             confusion_matrix, davies_bouldin_score, mean_absolute_error, mean_squared_error,
                             normalized_mutual_info_score, precision_recall_fscore_support, r2_score, roc_auc_score,
                             silhouette_score)
from sklearn.manifold import trustworthiness
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from app.datasets import PARTITIONS, is_missing
from app.models.base import (
    DataPartition, DatasetInput, EvaluationResult, ExecutionConfig, FeatureSchema,
    ModelAdapter, ModelError, ModelSpec, PreparedData, TaskType,
)
from app.models.registry import PROBABILITY_SUBMISSION_METRICS, validate_config


ESTIMATORS = {
    "LogisticRegression": (LogisticRegression, {"solver": "lbfgs"}, True),
    "RandomForestClassifier": (RandomForestClassifier, {"n_jobs": 1}, True),
    "SVC": (SVC, {"decision_function_shape": "ovr"}, True),
    "HistGradientBoostingClassifier": (HistGradientBoostingClassifier, {"early_stopping": False}, True),
    "LinearRegression": (LinearRegression, {"n_jobs": 1}, False),
    "RandomForestRegressor": (RandomForestRegressor, {"n_jobs": 1}, True),
    "SVR": (SVR, {}, False),
    "HistGradientBoostingRegressor": (HistGradientBoostingRegressor, {"early_stopping": False}, True),
    "KMeans": (KMeans, {}, True),
    "DBSCAN": (DBSCAN, {"n_jobs": 1}, False),
    "AgglomerativeClustering": (AgglomerativeClustering, {}, False),
    "GaussianMixture": (GaussianMixture, {}, True),
    "PCA": (PCA, {"svd_solver": "full"}, True),
    "TruncatedSVD": (TruncatedSVD, {}, True),
    "NMF": (NMF, {"init": "nndsvda"}, True),
    "KernelPCA": (KernelPCA, {"fit_inverse_transform": True, "eigen_solver": "dense", "n_jobs": 1}, True),
}


class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Expose the original class labels while XGBoost trains on consecutive integers."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, features, targets):
        self.classes_, encoded = np.unique(targets, return_inverse=True)
        self.estimator.fit(features, encoded)
        return self

    def predict(self, features):
        return self.classes_[self.estimator.predict(features).astype(int)]

    def predict_proba(self, features):
        return self.estimator.predict_proba(features)


def build_estimator(spec, params, execution):
    if spec.framework == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        options = {**params, "tree_method": "hist", "n_jobs": 1, "random_state": execution.random_seed}
        if spec.task_type == TaskType.CLASSIFICATION:
            return LabelEncodedClassifier(XGBClassifier(**options))
        return XGBRegressor(**options)
    if spec.framework == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        estimator = LGBMClassifier if spec.task_type == TaskType.CLASSIFICATION else LGBMRegressor
        return estimator(**params, n_jobs=1, random_state=execution.random_seed, verbosity=-1)
    if spec.model_name not in ESTIMATORS:
        raise ModelError("MODEL_NOT_FOUND", "sklearn 适配器没有该模型定义。", status_code=404)
    estimator, defaults, seeded = ESTIMATORS[spec.model_name]
    if seeded:
        params["random_state"] = execution.random_seed
    return estimator(**defaults, **params)


def absolute_pearson(features, targets):
    # Rank correlation directly so rounding near |r|=1 cannot flip the regression F-statistic.
    return np.minimum(np.abs(r_regression(features, targets)), 1.0)


def check_input(model, matrix, *, transformed=False):
    spec, execution = model.hpo_spec, model.hpo_execution
    rows, columns = matrix.shape
    requirements = spec.execution_requirements
    if requirements.maximum_rows and rows > requirements.maximum_rows:
        raise ModelError("MODEL_ROW_LIMIT", f"{spec.model_name} 最多处理 {requirements.maximum_rows} 行，请缩小数据集。")
    if not transformed and not spec.preprocessing_requirements.sparse_encoding:
        columns = model.hpo_dense_width
    estimate = rows * columns * 8 * 3
    if requirements.pairwise:
        estimate += rows * rows * 8 * 2
    if estimate > execution.memory_limit_mb * 1024**2:
        raise ModelError("MODEL_MEMORY_LIMIT", "本次模型输入的内存估算超过预算。")
    if transformed and spec.preprocessing_requirements.nonnegative:
        values = matrix.data if sparse.issparse(matrix) else matrix
        if values.size and values.min() < 0:
            raise ModelError("NONNEGATIVE_INPUT_REQUIRED", "NMF 需要非负特征。请选择非负数据，或改用 PCA、TruncatedSVD 等模型。")


def split_rows(data, execution, labels, missing):
    if execution.split_column:
        if execution.split_column not in data.columns:
            raise ModelError("INVALID_SPLIT", "找不到已登记的划分列。")
        split_index = data.columns.index(execution.split_column)
        partitions = {name: [] for name in PARTITIONS}
        for index, row in enumerate(data.rows):
            if row[split_index] not in partitions:
                raise ModelError("INVALID_SPLIT", "划分列只能包含 train、validation 和 test。")
            partitions[row[split_index]].append(index)
        if not all(partitions.values()):
            raise ModelError("INVALID_SPLIT", "训练、验证、测试分区均须非空。")
        train, validation, test = (np.asarray(partitions[name]) for name in PARTITIONS)
        if execution.submission_id_column and not missing[test].all():
            raise ModelError("HOLDOUT_LABELS_PRESENT", "测试标签须由独立评分端保管。")
        return train, validation, test
    indices = np.arange(len(data.rows))
    try:
        development, test = train_test_split(indices, test_size=execution.test_fraction,
                                             stratify=labels, random_state=execution.random_seed)
        train, validation = train_test_split(
            development, test_size=execution.validation_fraction / (1 - execution.test_fraction),
            stratify=None if labels is None else labels[development], random_state=execution.random_seed,
        )
    except ValueError as error:
        raise ModelError("INVALID_SPLIT", "样本量与划分比例不足以覆盖所有类别。") from error
    return train, validation, test


def normalized_gini(actual, scores):
    # DSBench breaks ties by the original row position.
    def gini(order_by):
        order = np.lexsort((np.arange(len(actual)), -order_by.astype(float)))
        return np.cumsum(actual[order]).sum() / actual.sum() - (len(actual) + 1) / 2

    return float(gini(scores) / gini(actual))


class ScikitLearnAdapter(ModelAdapter):
    framework = "sklearn"

    def prepare_data(self, data: DatasetInput, execution: ExecutionConfig) -> PreparedData:
        supervised = data.task_type in {TaskType.CLASSIFICATION, TaskType.REGRESSION}
        if (supervised or data.target_column is not None) and data.target_column not in data.columns:
            raise ModelError("TARGET_REQUIRED", "请指定存在的目标列。")
        target = data.columns.index(data.target_column) if data.target_column is not None else None
        excluded = {data.target_column, execution.split_column, execution.submission_id_column}
        features = [index for index, name in enumerate(data.columns) if name not in excluded]
        if not features or not data.rows:
            raise ModelError("INVALID_DATASET", "至少需要一个特征列及非空样本。")
        if execution.submission_id_column and (not supervised or execution.submission_id_column not in data.columns
                                               or data.target_column in {execution.split_column, execution.submission_id_column}):
            raise ModelError("INVALID_SUBMISSION_COLUMNS", "提交导出需要独立存在的目标列、划分列和 ID 列。")
        if any(len(row) != len(data.columns) for row in data.rows):
            raise ModelError("INVALID_DATASET", "样本列数与表头不一致。")
        estimate = len(data.rows) * len(data.columns) * 96
        available = min(execution.memory_limit_mb * 1024**2, psutil.virtual_memory().available // 2)
        if estimate > available:
            raise ModelError("MEMORY_ESTIMATE_EXCEEDED", "数据表示的预计内存超过预算。", {"estimated_bytes": estimate})
        y = None if target is None else np.asarray([row[target] for row in data.rows], dtype=str)
        missing = None if y is None else np.asarray([is_missing(value) for value in y])
        if supervised and not execution.submission_id_column and missing.any():
            raise ModelError("MISSING_TARGET", "目标列含缺失值，请先处理；系统不会静默删除样本。")
        if data.task_type == TaskType.CLASSIFICATION:
            labels, counts = np.unique(y[~missing], return_counts=True)
            if len(labels) < 2 or len(labels) > 50 or min(counts) < 5:
                raise ModelError("INVALID_CLASS_DISTRIBUTION", "分类要求 2–50 个类别，且每类至少 5 条样本。")
        train, validation, test = split_rows(data, execution, y if data.task_type == TaskType.CLASSIFICATION else None, missing)
        scored_parts = (train, validation) if execution.submission_id_column else (train, validation, test)
        if supervised and any(missing[part].any() for part in scored_parts):
            raise ModelError("MISSING_TARGET", "训练或验证目标列含缺失值。")
        if data.task_type == TaskType.CLASSIFICATION:
            if any(len(np.unique(y[part])) != len(labels) for part in scored_parts):
                raise ModelError("INVALID_SPLIT", "所有带标签的分区必须包含全部类别。")
        elif data.task_type == TaskType.REGRESSION:
            try:
                numeric_targets = y[~missing].astype(float)
                if not np.isfinite(numeric_targets).all():
                    raise ValueError
                y = np.full(len(y), np.nan)
                y[~missing] = numeric_targets
            except ValueError as error:
                raise ModelError("NUMERIC_TARGET_REQUIRED", "回归目标列需要有限数值。") from error
        if data.task_type == TaskType.DIMENSIONALITY_REDUCTION:
            y = None
        names = tuple(data.columns[index] for index in features)
        numeric, categorical = [], []
        # Infer column types exclusively from training rows, not the global profile.
        for output_index, source_index in enumerate(features):
            values = [data.rows[index][source_index] for index in train if not is_missing(data.rows[index][source_index])]
            try:
                is_numeric = all(math.isfinite(float(value)) for value in values)
            except ValueError:
                is_numeric = False
            (numeric if is_numeric else categorical).append(output_index)
        matrix = np.empty((len(data.rows), len(features)), dtype=object)
        numeric_membership = set(numeric)
        for row_index, row in enumerate(data.rows):
            for column, source_index in enumerate(features):
                value = row[source_index]
                if is_missing(value):
                    matrix[row_index, column] = np.nan
                elif column in numeric_membership:
                    try:
                        number = float(value)
                        if not math.isfinite(number):
                            raise ValueError("nonfinite")
                        matrix[row_index, column] = number
                    except ValueError as error:
                        raise ModelError("FEATURE_SCHEMA_MISMATCH", "验证/测试数据与训练分区推断的数值类型不一致。", {"column": names[column]}) from error
                else:
                    matrix[row_index, column] = value

        def partition(part, hidden=False):
            return DataPartition(matrix[part], y[part] if y is not None and not hidden else None,
                                 tuple(int(index) for index in part))

        schema = FeatureSchema(names, tuple(numeric), tuple(categorical))
        return PreparedData(data.task_type, schema, partition(train), partition(validation),
                            partition(test, hidden=execution.submission_id_column is not None))

    def create_model(self, spec: ModelSpec, parameters: dict, schema: FeatureSchema, execution: ExecutionConfig):
        if spec.adapter != type(self).__name__:
            raise ModelError("FRAMEWORK_MISMATCH", "模型规范与适配器不匹配。")
        params = validate_config(spec, spec.task_type, parameters, execution=execution)
        balanced_forest = spec.model_name == "RandomForestClassifier" and params.get("class_weight") == "balanced"
        if balanced_forest:
            params["class_weight"] = None
        preprocessing = spec.preprocessing_requirements
        transformers = []
        if schema.numeric_indices:
            steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
            if preprocessing.standardize:
                steps.append(("scale", StandardScaler()))
            transformers.append(("numeric", Pipeline(steps), list(schema.numeric_indices)))
        if schema.categorical_indices:
            transformers.append(("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=preprocessing.sparse_encoding, max_categories=64)),
            ]), list(schema.categorical_indices)))
        if not transformers:
            raise ModelError("EMPTY_FEATURES", "没有可用特征。")
        preprocess = ColumnTransformer(transformers, sparse_threshold=1.0 if preprocessing.sparse_encoding else 0.0, n_jobs=1)
        steps = [("preprocess", preprocess)]
        if execution.feature_selection_k is not None:
            score = f_classif if spec.task_type == TaskType.CLASSIFICATION else absolute_pearson
            steps.append(("select_features", SelectKBest(score_func=score, k=execution.feature_selection_k)))
        steps.append(("estimator", build_estimator(spec, params, execution)))
        model = Pipeline(steps)
        model.hpo_spec, model.hpo_execution = spec, execution
        model.hpo_feature_names = schema.names
        model.hpo_balanced_forest = balanced_forest
        model.hpo_dense_width = len(schema.numeric_indices) + 64 * len(schema.categorical_indices)
        return model

    def train(self, model, data: DataPartition, execution: ExecutionConfig, report):
        task = model.hpo_spec.task_type
        if task in {TaskType.CLASSIFICATION, TaskType.REGRESSION} and data.targets is None:
            raise ModelError("TARGET_REQUIRED", "监督学习训练需要目标值。")
        report("fit_started", {"rows": len(data.row_indices)})
        check_input(model, data.features)
        y = data.targets if task in {TaskType.CLASSIFICATION, TaskType.REGRESSION} else None
        selection = None
        with threadpool_limits(limits=execution.cpu_threads), warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                preprocess = model.named_steps["preprocess"]
                features = preprocess.fit_transform(data.features, y)
                check_input(model, features, transformed=True)
                selector = model.named_steps.get("select_features")
                if selector is not None:
                    before = features.shape[1]
                    selector.set_params(k=min(execution.feature_selection_k, before))
                    features = selector.fit_transform(features, y)
                    names = preprocess.get_feature_names_out(model.hpo_feature_names)
                    selection = {"input_count": before, "features": names[selector.get_support()].tolist()}
                options = {"sample_weight": compute_sample_weight("balanced", y)} if model.hpo_balanced_forest else {}
                model.named_steps["estimator"].fit(features, y, **options)
            except ValueError as error:
                raise ModelError("MODEL_INPUT_INVALID", f"{model.hpo_spec.model_name} 的输入或参数不满足模型要求：{str(error)[:240]}") from error
        messages = [{"category": item.category.__name__, "message": str(item.message)[:500]} for item in captured]
        details = {"warnings": messages}
        if selection is not None:
            details["feature_selection"] = selection
        report("fit_completed", details)
        return details

    def predict(self, model, features):
        if "predict" not in model.hpo_spec.capabilities:
            raise ModelError("UNSUPPORTED_OPERATION", "该模型无法向新样本分配预测值。")
        check_input(model, features)
        with threadpool_limits(limits=1):
            return model.predict(features)

    def predict_proba(self, model, features):
        if "predict_proba" not in model.hpo_spec.capabilities:
            raise ModelError("UNSUPPORTED_OPERATION", "该模型不提供预测概率。")
        check_input(model, features)
        with threadpool_limits(limits=1):
            return model.predict_proba(features)

    def submission_predictions(self, model, data, metric):
        if metric in PROBABILITY_SUBMISSION_METRICS:
            if len(model.classes_) != 2:
                raise ModelError("SUBMISSION_REQUIRES_BINARY_CLASSES", "概率提交需要二分类模型。")
            values = self.predict_proba(model, data.features)[:, 1]
        else:
            values = self.predict(model, data.features)
            if metric == "rmsle":
                values = np.maximum(values, 0)
        if len(values) != len(data.row_indices) or (values.dtype.kind in "fc" and not np.isfinite(values).all()):
            raise ModelError("INVALID_SUBMISSION", "预测行数不匹配或包含非有限值。")
        return values.tolist()

    def evaluate(self, model, data: DataPartition, metrics: tuple[str, ...]) -> EvaluationResult:
        spec = model.hpo_spec
        if not metrics or set(metrics) - set(spec.supported_metrics):
            raise ModelError("UNSUPPORTED_METRIC", "评价指标不在该模型支持范围内。")
        if spec.task_type in {TaskType.CLASSIFICATION, TaskType.REGRESSION} and data.targets is None:
            raise ModelError("TARGET_REQUIRED", "监督学习评价需要目标值。")
        check_input(model, data.features)
        with threadpool_limits(limits=1):
            if spec.task_type == TaskType.CLASSIFICATION:
                return self._classification(model, data, metrics)
            if spec.task_type == TaskType.REGRESSION:
                return self._regression(model, data, metrics)
            features = model.named_steps["preprocess"].transform(data.features)
            check_input(model, features, transformed=True)
            if spec.task_type == TaskType.CLUSTERING:
                return self._clustering(model, data, features, metrics)
            return self._embedding(model, features, metrics)

    def _classification(self, model, data, metrics):
        predictions = self.predict(model, data.features)
        classes = model.classes_
        precision, recall, f1, _ = precision_recall_fscore_support(
            data.targets, predictions, labels=classes, average="macro", zero_division=0,
        )
        scores = {"accuracy": float(accuracy_score(data.targets, predictions)), "precision_macro": float(precision),
                  "recall_macro": float(recall), "f1_macro": float(f1)}
        notes = {}
        ranking = None
        for metric, scoring in (("roc_auc", roc_auc_score), ("average_precision", average_precision_score),
                                ("normalized_gini", normalized_gini)):
            if metric not in metrics:
                continue
            if set(data.targets) != set(classes):
                scores[metric] = None
                notes[metric] = "评价分区未覆盖训练时的全部类别，排序指标不可计算。"
                continue
            if metric == "normalized_gini" and len(classes) != 2:
                scores[metric] = None
                notes[metric] = "DSBench 的 Normalized Gini 使用二分类正类分数。"
                continue
            if ranking is None:
                if "predict_proba" in model.hpo_spec.capabilities:
                    ranking = self.predict_proba(model, data.features)
                    ranking = ranking[:, 1] if len(classes) == 2 else ranking
                else:
                    ranking = model.decision_function(data.features)
            if len(classes) == 2:
                scores[metric] = float(scoring(data.targets == classes[1], ranking))
                notes[metric] = f"二分类正类为 classes_[1]={classes[1]}。"
            else:
                scores[metric] = float(np.mean([scoring(data.targets == label, ranking[:, i]) for i, label in enumerate(classes)]))
                notes[metric] = "多分类采用 one-vs-rest 宏平均。"
        return EvaluationResult(
            {metric: scores[metric] for metric in metrics}, notes, len(data.row_indices),
            predictions.tolist(), classes.tolist(), confusion_matrix(data.targets, predictions, labels=classes).tolist(),
        )

    def _regression(self, model, data, metrics):
        predicted = self.predict(model, data.features)
        actual = data.targets
        mse = float(mean_squared_error(actual, predicted))
        scores = {"mae": float(mean_absolute_error(actual, predicted)), "mse": mse, "rmse": math.sqrt(mse),
                  "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else None}
        notes = {}
        if "rmsle" in metrics:
            scores["rmsle"] = None
            if np.any(actual < 0):
                notes["rmsle"] = "真实目标含负值，RMSLE 不可用。"
            else:
                scores["rmsle"] = float(np.sqrt(np.mean((np.log1p(actual) - np.log1p(np.maximum(predicted, 0))) ** 2)))
                notes["rmsle"] = "计算指标及生成提交时将预测下限设为 0。"
        if "mape" in metrics:
            scores["mape"] = None
            if np.all(np.abs(actual) > 1e-8):
                scores["mape"] = float(np.mean(np.abs((actual - predicted) / actual)))
            else:
                notes["mape"] = "真实值含零或接近零，MAPE 不可用；可使用 MAE 或 RMSE。"
        return EvaluationResult({name: scores[name] for name in metrics}, notes, len(actual), predicted.tolist())

    def fit_predict(self, model, features):
        if "fit_predict" not in model.hpo_spec.capabilities:
            raise ModelError("UNSUPPORTED_OPERATION", "该模型不支持聚类的 fit_predict。")
        check_input(model, features)
        with threadpool_limits(limits=1):
            transformed = model.named_steps["preprocess"].fit_transform(features)
            check_input(model, transformed, transformed=True)
            return model.named_steps["estimator"].fit_predict(transformed)

    def _clustering(self, model, data, features, metrics):
        # Fit every candidate on the evaluation partition without labels. This gives
        # transductive and inductive algorithms the same comparison protocol.
        try:
            predicted = clone(model.named_steps["estimator"]).fit_predict(features)
        except ValueError:
            note = "评价分区样本不足或配置不适用于聚类。"
            return EvaluationResult(dict.fromkeys(metrics), {metric: note for metric in metrics}, features.shape[0], [])
        scores, notes = {}, {}
        fit_policy = "在评价分区重新聚类；真实标签不进入拟合。"
        valid = np.flatnonzero(predicted != -1)
        if len(valid) > 1000:
            valid = valid[np.linspace(0, len(valid) - 1, 1000, dtype=int)]
        labels = predicted[valid]
        internal = {"silhouette": silhouette_score, "calinski_harabasz": calinski_harabasz_score,
                    "davies_bouldin": davies_bouldin_score}
        external = {"ari": adjusted_rand_score, "nmi": normalized_mutual_info_score}
        for metric in metrics:
            scores[metric] = None
            if metric in external:
                if data.targets is None or any(is_missing(value) for value in data.targets):
                    notes[metric] = "需要完整的外部真实标签。"
                else:
                    scores[metric] = float(external[metric](data.targets, predicted))
                    notes[metric] = fit_policy + "噪声标签 -1 保留为单独组。"
                continue
            if not 2 <= len(np.unique(labels)) < len(labels):
                notes[metric] = "排除噪声后，有效样本需要至少两个簇，且簇数少于样本数。"
                continue
            sample = features[valid]
            if metric != "silhouette" and sparse.issparse(sample):
                check_input(model, sample, transformed=True)
                sample = sample.toarray()
            scores[metric] = float(internal[metric](sample, labels))
            notes[metric] = fit_policy + f"排除 {int(np.sum(predicted == -1))} 个噪声点，评价 {len(valid)} 行。"
        return EvaluationResult(scores, notes, len(predicted), predicted.tolist(), np.unique(predicted).tolist())

    def transform(self, model, features):
        if "transform" not in model.hpo_spec.capabilities:
            raise ModelError("UNSUPPORTED_OPERATION", "该模型不提供降维变换。")
        with threadpool_limits(limits=1):
            check_input(model, features)
            transformed = model.named_steps["preprocess"].transform(features)
            check_input(model, transformed, transformed=True)
            return model.named_steps["estimator"].transform(transformed)

    def inverse_transform(self, model, embedded):
        if "inverse_transform" not in model.hpo_spec.capabilities:
            raise ModelError("UNSUPPORTED_OPERATION", "该模型不提供逆变换。")
        with threadpool_limits(limits=1):
            return model.named_steps["estimator"].inverse_transform(embedded)

    def _embedding(self, model, features, metrics):
        estimator = model.named_steps["estimator"]
        embedded = estimator.transform(features)
        if embedded.ndim != 2 or not np.isfinite(embedded).all() or embedded.shape[1] < 1:
            raise ModelError("INVALID_EMBEDDING", "降维结果为空或包含非有限值。")
        scores, notes = {}, {}
        if "explained_variance_ratio" in metrics:
            if sparse.issparse(features):
                mean = np.asarray(features.mean(axis=0)).ravel()
                variance = float(np.sum(np.asarray(features.power(2).mean(axis=0)).ravel() - mean**2))
            else:
                variance = float(np.var(features, axis=0).sum())
            scores["explained_variance_ratio"] = float(np.var(embedded, axis=0).sum() / variance) if variance > 0 else None
            notes["explained_variance_ratio"] = "以训练得到的投影计算当前评价分区的解释方差比例。"
        if "reconstruction_error" in metrics:
            if sparse.issparse(features):
                # Inverse transforms are dense. Work on row batches to bound peak memory.
                error = 0.0
                for start in range(0, features.shape[0], 128):
                    stop = min(start + 128, features.shape[0])
                    decoded = self.inverse_transform(model, embedded[start:stop])
                    error += float(np.square(decoded - features[start:stop].toarray()).sum())
                scores["reconstruction_error"] = error / (features.shape[0] * features.shape[1])
            else:
                scores["reconstruction_error"] = float(mean_squared_error(features, self.inverse_transform(model, embedded)))
            notes["reconstruction_error"] = "在预处理后的特征空间计算均方重建误差。"
        if "trustworthiness" in metrics:
            indices = np.linspace(0, embedded.shape[0] - 1, min(600, embedded.shape[0]), dtype=int)
            neighbors = min(5, (len(indices) - 1) // 2)
            scores["trustworthiness"] = float(trustworthiness(features[indices], embedded[indices], n_neighbors=neighbors)) if neighbors else None
            notes["trustworthiness"] = f"以 {len(indices)} 行评价邻域保持程度。"
        return EvaluationResult(scores, notes, len(embedded), embedded.tolist())

    def save_model(self, model, output_dir: Path) -> Path:
        # This project writes trusted artifacts; never load user-supplied pickle/joblib.
        output = output_dir / "model.joblib"
        with output.open("xb") as destination:
            joblib.dump(model, destination)
        return output
