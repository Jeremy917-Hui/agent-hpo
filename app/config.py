"""All writable paths and resource limits are resolved here."""

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

SOURCE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPLOAD_MIB = 1024


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    log_dir: Path
    min_free_disk_gib: float = 2
    max_upload_mb: int = DEFAULT_UPLOAD_MIB
    max_dataset_rows: int | None = None
    max_dataset_columns: int | None = None
    operator_token: str = field(default="", repr=False)
    viewer_token: str = field(default="", repr=False)
    mlflow_tracking_uri: str = ""
    mlflow_ui_url: str = ""
    matpool_enabled: bool = False
    matpool_resource_tools: tuple[str, ...] = ()
    app_database_url: str = field(default="", repr=False)
    optuna_storage_url: str = field(default="", repr=False)
    worker_count: int = 1

    @classmethod
    def load(cls):
        values = {**dotenv_values(SOURCE_ROOT / ".env"), **os.environ}
        root = Path(values.get("PROJECT_ROOT") or SOURCE_ROOT).resolve()

        def path(key, default):
            value = Path(values.get(key) or default)
            return (value if value.is_absolute() else root / value).resolve()

        settings = cls(
            project_root=root,
            data_dir=path("DATA_DIR", "data"),
            log_dir=path("LOG_DIR", "logs"),
            min_free_disk_gib=float(values.get("MIN_FREE_DISK_GIB", 2)),
            max_upload_mb=int(values.get("MAX_UPLOAD_MB", DEFAULT_UPLOAD_MIB)),
            max_dataset_rows=int(values["MAX_DATASET_ROWS"]) if values.get("MAX_DATASET_ROWS") else None,
            max_dataset_columns=int(values["MAX_DATASET_COLUMNS"]) if values.get("MAX_DATASET_COLUMNS") else None,
            operator_token=values.get("HPO_OPERATOR_TOKEN") or "",
            viewer_token=values.get("HPO_VIEWER_TOKEN") or "",
            mlflow_tracking_uri=values.get("HPO_MLFLOW_TRACKING_URI") or "",
            mlflow_ui_url=values.get("HPO_MLFLOW_UI_URL") or "",
            matpool_enabled=values.get("HPO_MATPOOL_MCP_ENABLED") == "1",
            matpool_resource_tools=tuple(name.strip() for name in
                                         (values.get("HPO_MATPOOL_RESOURCE_TOOLS") or "").split(",") if name.strip()),
            app_database_url=values.get("HPO_APP_DATABASE_URL") or "",
            optuna_storage_url=values.get("HPO_OPTUNA_STORAGE_URL") or "",
            worker_count=int(values.get("HPO_LOCAL_WORKERS") or 1),
        )
        limits = (settings.max_upload_mb, settings.max_dataset_rows, settings.max_dataset_columns)
        if settings.min_free_disk_gib < 0 or any(limit is not None and limit <= 0 for limit in limits):
            raise ValueError("Resource limits must be positive; disk reserve may be zero")
        if not 1 <= settings.worker_count <= 8:
            raise ValueError("HPO_LOCAL_WORKERS must be between 1 and 8")
        if bool(settings.app_database_url) != bool(settings.optuna_storage_url):
            raise ValueError("Configure both PostgreSQL URLs together")
        if settings.worker_count > 1 and not settings.app_database_url:
            raise ValueError("Parallel workers require PostgreSQL")
        return settings

    @property
    def datasets_dir(self):
        return self.data_dir / "datasets"

    @property
    def database_path(self):
        return self.data_dir / "db" / "app.db"

    @property
    def tmp_dir(self):
        return self.project_root / "tmp"

    def prepare(self):
        for path in (
            self.project_root, self.datasets_dir, self.data_dir / "runs",
            self.database_path.parent, self.log_dir, self.tmp_dir,
            self.project_root / ".cache",
        ):
            path.mkdir(parents=True, exist_ok=True)
        # Keep dependency/runtime temporary files on the project drive.
        os.environ["TEMP"] = os.environ["TMP"] = str(self.tmp_dir)
        self.check_disk()

    def check_disk(self):
        free = shutil.disk_usage(self.project_root).free / 1024**3
        if free < self.min_free_disk_gib:
            raise OSError("Insufficient project disk space")
        return round(free, 2)
