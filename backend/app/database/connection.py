from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import DATABASE_URL

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    future=True,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

MIGRATION_COLUMNS = {
    "inspection_mode": "VARCHAR(32) NOT NULL DEFAULT 'classification'",
    "unified_status": "VARCHAR(48)",
    "anomaly_score": "FLOAT",
    "anomaly_detected": "INTEGER",
    "anomaly_threshold": "FLOAT",
    "anomaly_status": "VARCHAR(32)",
    "anomaly_severity": "VARCHAR(32)",
    "anomaly_heatmap_url": "VARCHAR(512)",
    "anomaly_overlay_url": "VARCHAR(512)",
    "suspicious_regions_json": "TEXT",
    "suspicious_regions_count": "INTEGER NOT NULL DEFAULT 0",
    "anomaly_model_version": "VARCHAR(64)",
    "anomaly_architecture": "VARCHAR(64)",
    "input_domain": "VARCHAR(64)",
    "raw_anomaly_score": "FLOAT",
    "calibration_available": "INTEGER",
    "threshold_source": "VARCHAR(64)",
    "optical_roi_applied": "INTEGER",
}


def ensure_schema_migrated(target_engine=engine) -> None:
    """
    Creates missing tables and safely appends new columns to existing SQLite
    `inspections` tables so prior inspection records stay intact.
    """
    Base.metadata.create_all(bind=target_engine)
    inspector = inspect(target_engine)
    if "inspections" not in inspector.get_table_names():
        return

    existing_cols = {col["name"] for col in inspector.get_columns("inspections")}
    with target_engine.begin() as conn:
        for col_name, col_def in MIGRATION_COLUMNS.items():
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE inspections ADD COLUMN {col_name} {col_def}"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
