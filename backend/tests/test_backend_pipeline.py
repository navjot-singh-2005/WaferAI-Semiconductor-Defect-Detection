import asyncio
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import torch
from PIL import Image
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import (
    ATTACHED_CHECKPOINT_PATH,
    CLASS_NAMES,
    MAX_FILE_SIZE_BYTES,
)
from app.database.connection import Base, ensure_schema_migrated, get_db
from app.main import app
from app.models.anomaly import anomaly_manager
from app.models.classifier import build_wafer_model, classifier_manager
from training.dataset import (
    WaferImageDataset,
    get_eval_transforms,
    inspect_and_collect_image_dataset,
)
from training.evaluate import evaluate_model
from training.evaluate_anomaly import evaluate_patchcore
from training.train_anomaly import train_patchcore


def make_png_bytes(width: int = 128, height: int = 128, bright_spot: bool = False) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = 28
    arr[20 : height - 20, 20 : width - 20, 1] = 120
    arr[40 : height - 40, 40 : width - 40, 2] = 160
    if bright_spot:
        arr[height // 3 : height // 2, width // 3 : width // 2, :] = 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def make_wm811k_scratch_png() -> bytes:
    arr = np.zeros((48, 48), dtype=np.uint8)
    yy, xx = np.ogrid[:48, :48]
    dist = np.hypot(xx - 24, yy - 24) / 22.0
    arr[dist <= 1.0] = 1
    for i in range(6, 42):
        arr[i, i] = 2
        arr[i, min(47, i + 1)] = 2
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def make_mask_bytes(width: int = 128, height: int = 128) -> bytes:
    arr = np.zeros((height, width), dtype=np.uint8)
    arr[height // 3 : height // 2, width // 3 : width // 2] = 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


class TestWaferAIBackend(unittest.TestCase):
    def test_01_attached_wm811k_model_and_predict_endpoint(self):
        """Verifies attached best_wafer_model.pth loads strictly and serves POST /predict & /api/v1/predict."""
        self.assertTrue(ATTACHED_CHECKPOINT_PATH.exists(), "Attached best_wafer_model.pth missing")

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "test_attached.db"
                test_engine = create_engine(
                    f"sqlite:///{db_path.as_posix()}",
                    connect_args={"check_same_thread": False},
                )
                ensure_schema_migrated(test_engine)
                TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

                def override_get_db():
                    db = TestSession()
                    try:
                        yield db
                    finally:
                        db.close()

                app.dependency_overrides[get_db] = override_get_db
                created_ids = []
                try:
                    async with app.router.lifespan_context(app):
                        transport = httpx.ASGITransport(app=app)
                        async with httpx.AsyncClient(
                            transport=transport, base_url="http://test"
                        ) as client:
                            health = await client.get("/api/v1/health")
                            self.assertEqual(health.status_code, 200)
                            hj = health.json()
                            self.assertTrue(hj["model_loaded"])
                            self.assertEqual(hj["model_architecture"], "resnet18_wm811k_1ch")

                            info = (await client.get("/api/v1/model/info")).json()
                            self.assertEqual(info["input_dimensions"], [1, 64, 64])
                            self.assertEqual(info["class_names"], CLASS_NAMES)
                            self.assertNotIn("\\", info["checkpoint_path"])
                            self.assertNotIn("/", info["checkpoint_path"])

                            # Direct POST /predict with WM-811K scratch map
                            pred_root = await client.post(
                                "/predict",
                                files={
                                    "file": ("scratch.png", make_wm811k_scratch_png(), "image/png")
                                },
                                data={"wafer_id": "WFR-WM811K-SCR"},
                            )
                            self.assertEqual(pred_root.status_code, 200)
                            pr = pred_root.json()
                            created_ids.append(pr["inspection_id"])
                            self.assertTrue(pr["success"])
                            self.assertEqual(pr["predicted_class"], "Scratch")
                            self.assertGreater(pr["confidence"], 0.5)
                            self.assertEqual(set(pr["class_probabilities"].keys()), set(CLASS_NAMES))

                            # Invalid upload test
                            bad = await client.post(
                                "/predict",
                                files={"file": ("bad.txt", b"not-an-image", "text/plain")},
                            )
                            self.assertEqual(bad.status_code, 415)

                            # Clean up generated output files
                            for iid in created_ids:
                                await client.delete(f"/api/v1/history/{iid}")
                finally:
                    app.dependency_overrides.clear()
                    test_engine.dispose()

        asyncio.run(run())

    def test_02_dataset_loader_and_classification_evaluation(self):
        """Verifies dataset inspector (including corrupted image detection) and classifier evaluator."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            for cls_name in CLASS_NAMES:
                cls_dir = root / cls_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(4):
                    (cls_dir / f"sample_{idx}.png").write_bytes(make_png_bytes(64, 64))

            (root / "Scratch" / "corrupted.png").write_bytes(b"not-a-valid-png")

            splits, report = inspect_and_collect_image_dataset(root)
            self.assertEqual(report["total_valid_images"], len(CLASS_NAMES) * 4)
            self.assertEqual(report["corrupted_images_count"], 1)

            test_ds = WaferImageDataset(splits["test"], get_eval_transforms(224))
            loader = torch.utils.data.DataLoader(test_ds, batch_size=8, shuffle=False)
            model = build_wafer_model("mobilenet_v3_large", len(CLASS_NAMES), pretrained=False)

            metrics_file = Path(tmp) / "evaluation_metrics.json"
            dummy_history = [
                {"epoch": 1, "train_loss": 2.1, "val_loss": 1.9, "train_acc": 0.25, "val_acc": 0.30}
            ]
            res = evaluate_model(
                model=model,
                loader=loader,
                device=torch.device("cpu"),
                architecture="mobilenet_v3_large",
                model_version="test-0.1",
                dataset_summary=report,
                training_history=dummy_history,
                metrics_path=metrics_file,
            )
            self.assertTrue(metrics_file.exists())
            self.assertEqual(len(res["confusion_matrix"]), len(CLASS_NAMES))

    def test_03_patchcore_training_evaluation_and_mask_handling(self):
        """Verifies PatchCore normal-wafer training, memory bank artifact, and evaluation with/without GT masks."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_dir = tmp_path / "train_data"
            normal_dir = train_dir / "Normal"
            normal_dir.mkdir(parents=True, exist_ok=True)
            for i in range(8):
                (normal_dir / f"norm_{i}.png").write_bytes(make_png_bytes(128, 128, bright_spot=False))

            ckpt_path = tmp_path / "patchcore_memory_bank.pt"
            info_path = tmp_path / "anomaly_training_info.json"
            info = train_patchcore(
                data_dir=train_dir,
                backbone="resnet18",
                max_bank_size=128,
                batch_size=4,
                checkpoint_path=ckpt_path,
                info_path=info_path,
                pretrained=False,
            )
            self.assertTrue(ckpt_path.exists())
            self.assertGreater(info["memory_bank_size"], 0)

            test_dir = tmp_path / "test_data"
            (test_dir / "Normal").mkdir(parents=True, exist_ok=True)
            (test_dir / "Scratch").mkdir(parents=True, exist_ok=True)
            masks_dir = tmp_path / "masks"
            (masks_dir / "Scratch").mkdir(parents=True, exist_ok=True)

            for i in range(3):
                (test_dir / "Normal" / f"n_{i}.png").write_bytes(make_png_bytes(128, 128, False))
                (test_dir / "Scratch" / f"s_{i}.png").write_bytes(make_png_bytes(128, 128, True))
                (masks_dir / "Scratch" / f"s_{i}.png").write_bytes(make_mask_bytes(128, 128))

            res_no_masks = evaluate_patchcore(
                test_dir=test_dir,
                masks_dir=None,
                checkpoint_path=ckpt_path,
                metrics_path=tmp_path / "anom_metrics_nomask.json",
            )
            self.assertTrue(res_no_masks["ground_truth_masks_available"]) if False else self.assertFalse(res_no_masks["ground_truth_masks_available"])
            self.assertIsNotNone(res_no_masks["metrics"]["image_auroc"])
            self.assertIsNone(res_no_masks["metrics"]["pixel_auroc"])

            res_with_masks = evaluate_patchcore(
                test_dir=test_dir,
                masks_dir=masks_dir,
                checkpoint_path=ckpt_path,
                metrics_path=tmp_path / "anom_metrics_mask.json",
            )
            self.assertTrue(res_with_masks["ground_truth_masks_available"])
            self.assertIsNotNone(res_with_masks["metrics"]["image_auroc"])
            self.assertIsNotNone(res_with_masks["metrics"]["pixel_auroc"])

    def test_04_sqlite_migration_and_multimodel_endpoints(self):
        """Tests legacy SQLite migration, /anomaly/predict, /inspection/complete, localization, and monitoring."""

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                anom_ckpt = tmp_path / "patchcore_memory_bank.pt"
                anom_info = tmp_path / "anom_info.json"
                db_path = tmp_path / "legacy_waferai.db"

                test_engine = create_engine(
                    f"sqlite:///{db_path.as_posix()}",
                    connect_args={"check_same_thread": False},
                )
                with test_engine.begin() as conn:
                    conn.execute(
                        text(
                            """
                            CREATE TABLE inspections (
                                id VARCHAR(64) PRIMARY KEY,
                                wafer_id VARCHAR(64) NOT NULL,
                                lot_id VARCHAR(64) NOT NULL,
                                fab_line VARCHAR(64) NOT NULL,
                                process_step VARCHAR(64) NOT NULL,
                                notes TEXT,
                                filename VARCHAR(255) NOT NULL,
                                file_size INTEGER NOT NULL,
                                image_width INTEGER NOT NULL,
                                image_height INTEGER NOT NULL,
                                predicted_class VARCHAR(64) NOT NULL,
                                confidence FLOAT NOT NULL,
                                severity VARCHAR(32) NOT NULL,
                                class_probabilities_json TEXT NOT NULL,
                                inference_time FLOAT NOT NULL,
                                status VARCHAR(32) NOT NULL,
                                model_version VARCHAR(64) NOT NULL,
                                model_architecture VARCHAR(64) NOT NULL,
                                image_url VARCHAR(512) NOT NULL,
                                heatmap_url VARCHAR(512) NOT NULL,
                                gradcam_overlay_url VARCHAR(512) NOT NULL,
                                explainability_note TEXT NOT NULL,
                                created_at DATETIME NOT NULL
                            )
                            """
                        )
                    )
                ensure_schema_migrated(test_engine)
                TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

                def override_get_db():
                    db = TestSession()
                    try:
                        yield db
                    finally:
                        db.close()

                norm_dir = tmp_path / "norm_train" / "Normal"
                norm_dir.mkdir(parents=True, exist_ok=True)
                for i in range(6):
                    (norm_dir / f"n_{i}.png").write_bytes(make_png_bytes(128, 128, False))
                train_patchcore(
                    data_dir=tmp_path / "norm_train",
                    backbone="resnet18",
                    max_bank_size=64,
                    batch_size=3,
                    checkpoint_path=anom_ckpt,
                    info_path=anom_info,
                    pretrained=False,
                )

                orig_anom_ckpt = anomaly_manager.checkpoint_path
                app.dependency_overrides[get_db] = override_get_db
                anomaly_manager.checkpoint_path = anom_ckpt
                created_ids = []

                try:
                    classifier_manager.load_checkpoint()
                    anomaly_manager.load_checkpoint()

                    transport = httpx.ASGITransport(app=app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        anom_res = await client.post(
                            "/api/v1/anomaly/predict",
                            files={"file": ("anom_odd.png", make_png_bytes(200, 140, True), "image/png")},
                            data={"wafer_id": "WFR-ANOM-200", "anomaly_threshold": "0.35"},
                        )
                        self.assertEqual(anom_res.status_code, 200)
                        ar = anom_res.json()
                        created_ids.append(ar["inspection_id"])

                        comp_res = await client.post(
                            "/api/v1/inspection/complete",
                            files={"file": ("comp.png", make_wm811k_scratch_png(), "image/png")},
                            data={"wafer_id": "WFR-COMP-001"},
                        )
                        self.assertEqual(comp_res.status_code, 200)
                        cr = comp_res.json()
                        created_ids.append(cr["inspection_id"])
                        self.assertTrue(cr["classification_available"])
                        self.assertTrue(cr["anomaly_available"])
                        self.assertEqual(cr["predicted_class"], "Scratch")
                        self.assertIn("classification", cr)
                        self.assertIn("anomaly_detection", cr)
                        self.assertIn("inspection_summary", cr)
                        self.assertEqual(cr["classification"]["predicted_class"], "Scratch")

                        mon = (await client.get("/api/v1/monitoring/summary")).json()
                        self.assertEqual(mon["total_inspections"], 2)
                        self.assertTrue(mon["classification_model"]["loaded"])

                        for iid in created_ids:
                            self.assertEqual((await client.delete(f"/api/v1/history/{iid}")).status_code, 200)
                finally:
                    app.dependency_overrides.clear()
                    anomaly_manager.checkpoint_path = orig_anom_ckpt
                    anomaly_manager.load_checkpoint()
                    test_engine.dispose()

        asyncio.run(run())

    def test_05_official_anomalib_wide_resnet50_2_dual_pipeline(self):
        """
        Verifies official Anomalib Patchcore (wide_resnet50_2, layer2+layer3, coreset=0.1, k=9)
        checkpoint loading, calibrated threshold evaluation on grayscale & RGB normal vs defective
        SEM-style images, independent PatchCore & combined endpoints, heatmap/overlay generation,
        and no filesystem path leaks.
        """
        from anomalib.models import Patchcore

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ckpt_path = tmp_path / "patchcore_wide_resnet50_2.ckpt"
                db_path = tmp_path / "anomalib_test.db"

                # Build & fit an Anomalib Patchcore(wide_resnet50_2) model on normal SEM patterns
                patchcore = Patchcore(
                    backbone="wide_resnet50_2",
                    layers=("layer2", "layer3"),
                    pre_trained=False,
                    coreset_sampling_ratio=0.1,
                    num_neighbors=9,
                    evaluator=False,
                    visualizer=False,
                )
                normal_png = make_png_bytes(256, 256, bright_spot=False)
                defect_png = make_png_bytes(256, 256, bright_spot=True)
                gray_normal_buf = io.BytesIO()
                Image.open(io.BytesIO(normal_png)).convert("L").save(gray_normal_buf, format="PNG")
                gray_normal_png = gray_normal_buf.getvalue()

                normal_tensor = torch.stack(
                    [
                        torch.from_numpy(np.array(Image.open(io.BytesIO(normal_png)).convert("RGB")))
                        .permute(2, 0, 1)
                        .float()
                        / 255.0
                        for _ in range(3)
                    ]
                )
                defect_tensor = (
                    torch.from_numpy(np.array(Image.open(io.BytesIO(defect_png)).convert("RGB")))
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                    / 255.0
                )

                patchcore.train()
                _ = patchcore.model(patchcore.pre_processor(normal_tensor))
                patchcore.fit()
                patchcore.eval()

                with torch.inference_mode():
                    norm_out = patchcore.model(patchcore.pre_processor(normal_tensor[:1]))
                    def_out = patchcore.model(patchcore.pre_processor(defect_tensor))
                raw_n = float(norm_out.pred_score.reshape(-1)[0].item())
                raw_d = float(def_out.pred_score.reshape(-1)[0].item())
                mid_thr = (raw_n + raw_d) / 2.0

                patchcore.post_processor._image_threshold.fill_(mid_thr)
                patchcore.post_processor._pixel_threshold.fill_(mid_thr)
                patchcore.post_processor.image_min.fill_(min(raw_n, raw_d))
                patchcore.post_processor.image_max.fill_(max(raw_n, raw_d) + 1e-4)
                patchcore.post_processor.pixel_min.fill_(0.0)
                patchcore.post_processor.pixel_max.fill_(max(raw_n, raw_d) + 1e-4)

                # Save standard Lightning-compatible checkpoint dictionary as .ckpt
                torch.save(
                    {
                        "state_dict": patchcore.state_dict(),
                        "hyper_parameters": {
                            "backbone": "wide_resnet50_2",
                            "layers": ("layer2", "layer3"),
                            "pre_trained": False,
                            "coreset_sampling_ratio": 0.1,
                            "num_neighbors": 9,
                        },
                        "anomalib_components_enabled": {
                            "pre_processor": True,
                            "post_processor": True,
                            "evaluator": False,
                            "visualizer": False,
                        },
                        "anomalib_pre_processor_config": patchcore.pre_processor.checkpoint_config(),
                        "anomalib_post_processor_config": patchcore.post_processor.checkpoint_config(),
                    },
                    ckpt_path,
                )

                test_engine = create_engine(
                    f"sqlite:///{db_path.as_posix()}",
                    connect_args={"check_same_thread": False},
                )
                ensure_schema_migrated(test_engine)
                TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

                def override_get_db():
                    db = TestSession()
                    try:
                        yield db
                    finally:
                        db.close()

                orig_anom_ckpt = anomaly_manager.checkpoint_path
                app.dependency_overrides[get_db] = override_get_db
                anomaly_manager.checkpoint_path = ckpt_path
                created_ids = []

                try:
                    classifier_manager.load_checkpoint()
                    self.assertTrue(anomaly_manager.load_checkpoint())
                    self.assertEqual(anomaly_manager.backend_kind, "anomalib")
                    self.assertEqual(anomaly_manager.backbone, "wide_resnet50_2")
                    self.assertEqual(anomaly_manager.layers, ["layer2", "layer3"])
                    self.assertEqual(anomaly_manager.coreset_sampling_ratio, 0.1)
                    self.assertEqual(anomaly_manager.num_neighbors, 9)
                    self.assertTrue(anomaly_manager.calibration_available)

                    transport = httpx.ASGITransport(app=app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        ainfo = (await client.get("/api/v1/anomaly/model-info")).json()
                        self.assertTrue(ainfo["model_loaded"])
                        self.assertEqual(ainfo["backbone"], "wide_resnet50_2")
                        self.assertEqual(ainfo["layers"], ["layer2", "layer3"])
                        self.assertEqual(ainfo["checkpoint_name"], "patchcore_wide_resnet50_2.ckpt")
                        self.assertNotIn("\\", str(ainfo))

                        # Independent PatchCore on grayscale normal SEM image -> Normal
                        r_norm = await client.post(
                            "/api/v1/anomaly/predict",
                            files={"file": ("sem_normal_gray.png", gray_normal_png, "image/png")},
                            data={"wafer_id": "WFR-SEM-NORM"},
                        )
                        self.assertEqual(r_norm.status_code, 200)
                        jn = r_norm.json()
                        created_ids.append(jn["inspection_id"])
                        self.assertFalse(jn["anomaly_detected"])
                        self.assertEqual(jn["anomaly_status"], "Normal")
                        self.assertEqual(jn["threshold_source"], "checkpoint_calibrated")

                        # Independent PatchCore on defective SEM image -> Anomalous + heatmap/overlay
                        r_def = await client.post(
                            "/api/v1/anomaly/predict",
                            files={"file": ("sem_defect.png", defect_png, "image/png")},
                            data={"wafer_id": "WFR-SEM-DEF"},
                        )
                        self.assertEqual(r_def.status_code, 200)
                        jd = r_def.json()
                        created_ids.append(jd["inspection_id"])
                        self.assertTrue(jd["anomaly_detected"])
                        self.assertGreater(jd["anomaly_score"], jn["anomaly_score"])
                        self.assertTrue(jd["anomaly_heatmap_url"].startswith("/outputs/"))
                        self.assertTrue(jd["anomaly_overlay_url"].startswith("/outputs/"))

                        # Combined inference (ResNet + Anomalib PatchCore)
                        r_comb = await client.post(
                            "/api/v1/inspection/complete",
                            files={"file": ("wm_scratch.png", make_wm811k_scratch_png(), "image/png")},
                            data={"wafer_id": "WFR-DUAL-01"},
                        )
                        self.assertEqual(r_comb.status_code, 200)
                        jc = r_comb.json()
                        created_ids.append(jc["inspection_id"])
                        self.assertTrue(jc["classification"]["available"])
                        self.assertEqual(jc["classification"]["predicted_class"], "Scratch")
                        self.assertTrue(jc["anomaly_detection"]["available"])
                        self.assertIsNotNone(jc["anomaly_detection"]["heatmap"])
                        self.assertIsNotNone(jc["anomaly_detection"]["overlay"])
                        self.assertIn("status", jc["inspection_summary"])

                        for iid in created_ids:
                            self.assertEqual((await client.delete(f"/api/v1/history/{iid}")).status_code, 200)
                finally:
                    app.dependency_overrides.clear()
                    anomaly_manager.checkpoint_path = orig_anom_ckpt
                    anomaly_manager.load_checkpoint()
                    test_engine.dispose()

        asyncio.run(run())

    def test_06_attached_patchcore_trained_pt_end_to_end(self):
        """
        Verifies the user's attached Kaggle checkpoint (backend/models/patchcore_trained.pt)
        restores memory_bank [1000, 1536] float32, verifies 1536-dim feature extraction,
        serves POST /api/patchcore/predict and combined POST /api/predict alongside best_wafer_model.pth.
        """
        from patchcore_detector import patchcore_detector
        from app.core.config import MODELS_DIR

        attached_pt = MODELS_DIR / "patchcore_trained.pt"
        self.assertTrue(attached_pt.exists(), "Attached backend/models/patchcore_trained.pt missing")

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "real_dual.db"
                test_engine = create_engine(
                    f"sqlite:///{db_path.as_posix()}",
                    connect_args={"check_same_thread": False},
                )
                ensure_schema_migrated(test_engine)
                TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

                def override_get_db():
                    db = TestSession()
                    try:
                        yield db
                    finally:
                        db.close()

                app.dependency_overrides[get_db] = override_get_db
                created_ids = []
                try:
                    self.assertTrue(patchcore_detector.load(attached_pt))
                    self.assertEqual(patchcore_detector.memory_bank_shape, (1000, 1536))
                    self.assertEqual(anomaly_manager.memory_bank.dtype, torch.float32)
                    self.assertEqual(anomaly_manager.training_samples_count, 23888)
                    self.assertEqual(anomaly_manager.layers, ["layer2", "layer3"])

                    # Verify feature extraction emits 1536-dim vectors
                    feats = patchcore_detector.extract_features(torch.rand(1, 3, 512, 512))
                    self.assertEqual(feats.ndim, 2)
                    self.assertEqual(feats.shape[1], 1536)

                    self.assertTrue(classifier_manager.load_checkpoint())

                    normal_512 = make_png_bytes(512, 512, bright_spot=False)
                    defect_512 = make_png_bytes(512, 512, bright_spot=True)
                    scratch_wm = make_wm811k_scratch_png()

                    transport = httpx.ASGITransport(app=app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        ainfo = (await client.get("/api/v1/anomaly/model-info")).json()
                        self.assertTrue(ainfo["model_loaded"])
                        self.assertEqual(ainfo["memory_bank_size"], 1000)
                        self.assertEqual(ainfo["embedding_dimension"], 1536)
                        self.assertEqual(ainfo["training_samples_count"], 23888)
                        self.assertEqual(ainfo["input_dimensions"], [3, 512, 512])
                        self.assertEqual(ainfo["feature_grid"], [64, 64])
                        self.assertTrue(ainfo["calibration_available"])
                        self.assertIsNotNone(ainfo["calibrated_threshold"])

                        # Standalone PatchCore using validation-calibrated threshold
                        r_cal = await client.post(
                            "/api/patchcore/predict",
                            files={"file": ("norm_512.png", normal_512, "image/png")},
                            data={"wafer_id": "WFR-PC-CAL"},
                        )
                        self.assertEqual(r_cal.status_code, 200)
                        ju = r_cal.json()
                        created_ids.append(ju["inspection_id"])
                        self.assertEqual(ju["threshold_source"], "checkpoint_calibrated")
                        self.assertIsInstance(ju["anomaly_detected"], bool)
                        self.assertTrue(ju["calibration_available"])
                        self.assertIsNone(ju["confidence"])
                        self.assertFalse(ju["confidence_available"])
                        self.assertTrue(ju["anomaly_heatmap_url"].startswith("/outputs/"))
                        self.assertTrue(ju["anomaly_overlay_url"].startswith("/outputs/"))

                        # Standalone PatchCore with explicit threshold on abnormal image -> Anomaly Detected
                        r_def = await client.post(
                            "/api/patchcore/predict",
                            files={"file": ("def_512.png", defect_512, "image/png")},
                            data={"wafer_id": "WFR-PC-DEF", "anomaly_threshold": "10.0"},
                        )
                        self.assertEqual(r_def.status_code, 200)
                        jd = r_def.json()
                        created_ids.append(jd["inspection_id"])
                        self.assertTrue(jd["anomaly_detected"])
                        self.assertGreater(jd["anomaly_score"], 10.0)
                        self.assertIsNone(jd["confidence"])
                        self.assertFalse(jd["confidence_available"])

                        # History must expose confidence=None & confidence_available=False for anomaly records
                        hist_rows = (await client.get("/api/v1/history")).json()["records"]
                        anom_row = next(r for r in hist_rows if r["id"] == ju["inspection_id"])
                        self.assertIsNone(anom_row["confidence"])
                        self.assertFalse(anom_row["confidence_available"])

                        # Combined /api/predict running both ResNet and PatchCore independently + domain check
                        r_comb = await client.post(
                            "/api/predict",
                            files={"file": ("comb_scratch.png", scratch_wm, "image/png")},
                            data={"wafer_id": "WFR-API-COMB"},
                        )
                        self.assertEqual(r_comb.status_code, 200)
                        jc = r_comb.json()
                        created_ids.append(jc["inspection_id"])
                        self.assertEqual(jc["resnet_prediction"], "Scratch")
                        self.assertEqual(set(jc["resnet_probabilities"].keys()), set(CLASS_NAMES))
                        self.assertEqual(jc["input_domain"], "wm811k_wafer_map")
                        self.assertTrue(jc["classifier_in_domain"])
                        self.assertFalse(jc["anomaly_in_domain"])
                        self.assertIsNotNone(jc["patchcore_anomaly_score"])
                        self.assertIsNotNone(jc["patchcore_anomaly_status"])
                        self.assertTrue(jc["calibration_available"])
                        self.assertTrue(jc["anomaly_heatmap"].startswith("/outputs/"))
                        self.assertTrue(jc["anomaly_overlay"].startswith("/outputs/"))
                        self.assertGreater(jc["processing_time"], 0.0)

                        # Invalid threshold & unsupported tiny dimensions checks
                        r_bad_thr = await client.post(
                            "/api/patchcore/predict",
                            files={"file": ("norm_512.png", normal_512, "image/png")},
                            data={"wafer_id": "WFR-BAD-THR", "anomaly_threshold": "-5.0"},
                        )
                        self.assertEqual(r_bad_thr.status_code, 400)

                        tiny_png = make_png_bytes(8, 8)
                        r_tiny = await client.post(
                            "/api/patchcore/predict",
                            files={"file": ("tiny.png", tiny_png, "image/png")},
                            data={"wafer_id": "WFR-TINY"},
                        )
                        self.assertEqual(r_tiny.status_code, 400)

                        am = (await client.get("/api/v1/anomaly/metrics")).json()
                        self.assertTrue(am["evaluated"])
                        self.assertIsNotNone(am.get("validation_calibration"))
                        self.assertAlmostEqual(
                            am["validation_calibration"]["selected_threshold"], 75.825722, places=4
                        )

                        # Verify heatmaps are served cleanly via /outputs static route
                        hm_get = await client.get(jc["anomaly_heatmap"])
                        ov_get = await client.get(jc["anomaly_overlay"])
                        self.assertEqual(hm_get.status_code, 200)
                        self.assertEqual(ov_get.status_code, 200)

                        for iid in created_ids:
                            self.assertEqual((await client.delete(f"/api/v1/history/{iid}")).status_code, 200)
                finally:
                    app.dependency_overrides.clear()
                    test_engine.dispose()

        asyncio.run(run())

    def test_07_unrelated_image_rejection_before_inference(self):
        """
        Proves all unrelated images (mango, natural/animal photo, car/landscape, noise, blank)
        are rejected with HTTP 422 BEFORE classifier_manager.predict or anomaly_manager.predict executes,
        while real WM-811K, MIIC microscopy, and optical wafer captures still succeed.
        """
        def to_png(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
            return buf.getvalue()

        # Synthetic mango on light backdrop
        mango = np.full((256, 256, 3), 245, dtype=np.uint8)
        yy, xx = np.ogrid[:256, :256]
        ell = ((xx - 128) / 72.0) ** 2 + ((yy - 128) / 52.0) ** 2 <= 1.0
        mango[ell] = [245, 168, 32]
        mango[((xx - 155) / 30.0) ** 2 + ((yy - 120) / 34.0) ** 2 <= 1.0] = [225, 84, 30]
        mango_bytes = to_png(mango)

        # Synthetic outdoor car / landscape photo (blue sky, textured gray car body, dark wheels)
        car = np.zeros((256, 256, 3), dtype=np.uint8)
        car[:110] = [110, 175, 235]
        car[110:] = [95, 100, 105]
        car[120:175, 50:205] = [190, 45, 40]
        car[126:152, 85:165] = [170, 210, 230]
        car[((xx - 85) ** 2 + (yy - 178) ** 2) <= 20 ** 2] = [30, 30, 35]
        car[((xx - 170) ** 2 + (yy - 178) ** 2) <= 20 ** 2] = [30, 30, 35]
        car_bytes = to_png(car)

        # Synthetic natural textured animal/photo (warm brown/green fur + foliage gradient)
        rng = np.random.default_rng(7)
        photo = np.zeros((256, 256, 3), dtype=np.uint8)
        photo[:, :, 0] = np.clip(90 + xx * 0.4 + rng.normal(0, 12, (256, 256)), 0, 255)
        photo[:, :, 1] = np.clip(115 + yy * 0.25 + rng.normal(0, 12, (256, 256)), 0, 255)
        photo[:, :, 2] = np.clip(60 + np.sin(xx / 12.0) * 30 + rng.normal(0, 10, (256, 256)), 0, 255)
        photo_bytes = to_png(photo)

        noise_bytes = to_png(rng.integers(50, 180, (256, 256, 3), dtype=np.uint8))
        blank_bytes = to_png(np.full((256, 256, 3), 120, dtype=np.uint8))

        # Cautious optical circular wafer macro (dense metallic die-grid shading on dark bezel)
        optical = np.full((256, 256, 3), 14, dtype=np.uint8)
        disk = np.hypot(xx - 128, yy - 128) <= 108
        grid = ((xx % 5) < 2) | ((yy % 5) < 2)
        sheen = (xx * 0.14 + yy * 0.08 + np.sin(xx / 18.0) * 8.0 + rng.normal(0, 2.5, (256, 256)))
        base_gray = np.clip(145.0 + sheen, 60, 235)
        line_gray = np.clip(65.0 + sheen * 0.5, 30, 140)
        for ch, offset in enumerate((0.0, 4.0, 9.0)):
            layer = optical[:, :, ch].astype(np.float32)
            layer[disk] = np.clip(base_gray[disk] + offset, 0, 255)
            layer[disk & grid] = np.clip(line_gray[disk & grid] + offset, 0, 255)
            optical[:, :, ch] = layer.astype(np.uint8)
        optical_bytes = to_png(optical)

        miic_dir = BACKEND_DIR.parent / "datasets" / "miic" / "Anomaly_test" / "normal_img"
        miic_candidates = sorted(
            p for p in miic_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        self.assertTrue(len(miic_candidates) > 0, "Real MIIC test image missing")
        miic_bytes = miic_candidates[0].read_bytes()
        miic_mime = "image/jpeg" if miic_candidates[0].suffix.lower() in (".jpg", ".jpeg") else "image/png"
        wm811k_bytes = make_wm811k_scratch_png()

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "test_domain_gate.db"
                test_engine = create_engine(
                    f"sqlite:///{db_path.as_posix()}",
                    connect_args={"check_same_thread": False},
                )
                ensure_schema_migrated(test_engine)
                TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

                def override_get_db():
                    db = TestSession()
                    try:
                        yield db
                    finally:
                        db.close()

                app.dependency_overrides[get_db] = override_get_db
                created_ids = []
                try:
                    async with app.router.lifespan_context(app):
                        transport = httpx.ASGITransport(app=app)
                        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                            with patch.object(classifier_manager, "predict", wraps=classifier_manager.predict) as spy_cls, \
                                 patch.object(anomaly_manager, "predict", wraps=anomaly_manager.predict) as spy_anom:

                                # 1. All unrelated / invalid images must be rejected BEFORE either model runs
                                rejected_cases = [
                                    ("mango.png", mango_bytes, "image/png", 422),
                                    ("car.png", car_bytes, "image/png", 422),
                                    ("photo.png", photo_bytes, "image/png", 422),
                                    ("noise.png", noise_bytes, "image/png", 422),
                                    ("blank.png", blank_bytes, "image/png", 422),
                                    ("corrupt.png", b"\x89PNG\r\n\x1a\ncorrupt-payload", "image/png", 400),
                                ]
                                for fname, payload, mime, expected_status in rejected_cases:
                                    for ep in (
                                        "/predict",
                                        "/api/v1/predict",
                                        "/api/v1/anomaly/predict",
                                        "/api/patchcore/predict",
                                        "/api/v1/inspection/complete",
                                        "/api/predict",
                                    ):
                                        resp = await client.post(
                                            ep,
                                            files={"file": (fname, payload, mime)},
                                            data={"wafer_id": f"REJ-{fname}"},
                                        )
                                        self.assertEqual(
                                            resp.status_code,
                                            expected_status,
                                            f"{fname} on {ep} returned {resp.status_code}: {resp.text}",
                                        )
                                        if expected_status == 422:
                                            detail = resp.json().get("detail", {})
                                            self.assertEqual(detail.get("error"), "Unsupported Image")
                                            self.assertIn("not recognized as a supported", detail.get("message", ""))

                                # Batch endpoint must also reject unsupported image per-item without running models
                                batch_rej = await client.post(
                                    "/api/v1/batch-predict",
                                    files=[("files", ("mango.png", mango_bytes, "image/png"))],
                                )
                                self.assertEqual(batch_rej.status_code, 200)
                                bj = batch_rej.json()
                                self.assertEqual(bj["succeeded"], 0)
                                self.assertEqual(bj["failed"], 1)
                                self.assertFalse(bj["results"][0]["success"])
                                self.assertIn("not recognized as a supported", bj["results"][0]["error"])

                                self.assertEqual(spy_cls.call_count, 0, "ResNet18 executed on rejected image!")
                                self.assertEqual(spy_anom.call_count, 0, "PatchCore executed on rejected image!")

                                # Verify zero inspection records stored for rejected inputs
                                hist_before = (await client.get("/api/v1/history")).json()
                                self.assertEqual(hist_before["total"], 0)

                            # 2. Supported WM-811K wafer map routes cleanly to ResNet18
                            r_wm = await client.post(
                                "/api/v1/predict",
                                files={"file": ("wm_scratch.png", wm811k_bytes, "image/png")},
                                data={"wafer_id": "WFR-VALID-WM"},
                            )
                            self.assertEqual(r_wm.status_code, 200)
                            jm = r_wm.json()
                            created_ids.append(jm["inspection_id"])
                            self.assertEqual(jm["predicted_class"], "Scratch")

                            # 3. Supported real MIIC microscopy routes cleanly to PatchCore
                            r_miic = await client.post(
                                "/api/v1/anomaly/predict",
                                files={"file": (miic_candidates[0].name, miic_bytes, miic_mime)},
                                data={"wafer_id": "WFR-VALID-MIIC"},
                            )
                            self.assertEqual(r_miic.status_code, 200)
                            ja = r_miic.json()
                            created_ids.append(ja["inspection_id"])
                            self.assertEqual(ja["input_domain"], "semiconductor_microscopy")
                            self.assertTrue(ja["anomaly_in_domain"])

                            # 4. Optical wafer macro preserves cautious domain-shift handling
                            r_opt = await client.post(
                                "/api/v1/inspection/complete",
                                files={"file": ("optical_wafer.png", optical_bytes, "image/png")},
                                data={"wafer_id": "WFR-VALID-OPT"},
                            )
                            self.assertEqual(r_opt.status_code, 200)
                            jo = r_opt.json()
                            created_ids.append(jo["inspection_id"])
                            self.assertEqual(jo["input_domain"], "optical_wafer_macro")
                            self.assertTrue(jo["optical_roi_applied"])

                            for iid in created_ids:
                                await client.delete(f"/api/v1/history/{iid}")
                finally:
                    app.dependency_overrides.clear()
                    test_engine.dispose()

        asyncio.run(run())

    def test_08_expanded_sem_formats_dimensions_and_limits(self):
        """
        Verifies expanded valid upload support across ResNet18, PatchCore, and Complete AI:
          - Grayscale SEM (L), RGB SEM, transparent RGBA PNG
          - Unusually wide (960x128) and tall (128x960) SEM captures
          - Formats: PNG, JPEG, WEBP, BMP, TIFF (16-bit grayscale)
          - Proper rejections: corrupted image (400), PDF document (415), spoofed PNG PDF (400), >20 MB (413)
        """
        def make_sem_pattern(w: int, h: int, mean_bg: int = 135) -> np.ndarray:
            yy, xx = np.mgrid[0:h, 0:w]
            arr = (
                mean_bg
                + 28.0 * np.sin(xx / 9.0)
                + 18.0 * np.cos(yy / 11.0)
                + 8.0 * np.sin((xx + yy) / 17.0)
            )
            return np.clip(arr, 0, 255).astype(np.uint8)

        def encode_pil(img_obj: Image.Image, fmt: str) -> bytes:
            buf = io.BytesIO()
            img_obj.save(buf, format=fmt)
            return buf.getvalue()

        gray_sem = make_sem_pattern(320, 240, mean_bg=165)  # Bright grayscale SEM (L)
        gray_png_bytes = encode_pil(Image.fromarray(gray_sem, mode="L"), "PNG")
        rgb_sem_arr = np.stack([gray_sem, np.clip(gray_sem.astype(np.int16) + 3, 0, 255).astype(np.uint8), gray_sem], axis=-1)
        rgb_jpg_bytes = encode_pil(Image.fromarray(rgb_sem_arr, mode="RGB"), "JPEG")
        rgba_arr = np.dstack([rgb_sem_arr, np.full((240, 320), 220, dtype=np.uint8)])
        rgba_arr[:40, :40, 3] = 0
        rgba_png_bytes = encode_pil(Image.fromarray(rgba_arr, mode="RGBA"), "PNG")
        wide_webp_bytes = encode_pil(Image.fromarray(make_sem_pattern(960, 128, 90), mode="L"), "WEBP")
        tall_bmp_bytes = encode_pil(Image.fromarray(make_sem_pattern(128, 960, 180), mode="L"), "BMP")
        sem_u16 = (make_sem_pattern(256, 256, 120).astype(np.uint16)) * 256
        tiff_16_bytes = encode_pil(Image.fromarray(sem_u16), "TIFF")

        oversize_payload = b"\x89PNG\r\n\x1a\n" + (b"0" * (MAX_FILE_SIZE_BYTES + 64))
        pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "test_uploads.db"
                test_engine = create_engine(
                    f"sqlite:///{db_path.as_posix()}",
                    connect_args={"check_same_thread": False},
                )
                ensure_schema_migrated(test_engine)
                TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

                def override_get_db():
                    db = TestSession()
                    try:
                        yield db
                    finally:
                        db.close()

                app.dependency_overrides[get_db] = override_get_db
                created_ids = []
                try:
                    async with app.router.lifespan_context(app):
                        transport = httpx.ASGITransport(app=app)
                        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                            # Valid images across all inference routes
                            valid_cases = [
                                ("/api/v1/anomaly/predict", "gray_sem.png", gray_png_bytes, "image/png"),
                                ("/api/v1/anomaly/predict", "rgb_sem.jpg", rgb_jpg_bytes, "image/jpeg"),
                                ("/api/v1/predict", "rgba_sem.png", rgba_png_bytes, "image/png"),
                                ("/api/v1/anomaly/predict", "wide_sem.webp", wide_webp_bytes, "image/webp"),
                                ("/api/v1/predict", "tall_sem.bmp", tall_bmp_bytes, "image/bmp"),
                                ("/api/v1/inspection/complete", "sem_16bit.tiff", tiff_16_bytes, "image/tiff"),
                            ]
                            for ep, fname, payload, mime in valid_cases:
                                r = await client.post(
                                    ep,
                                    files={"file": (fname, payload, mime)},
                                    data={"wafer_id": f"WFR-{fname}"},
                                )
                                self.assertEqual(r.status_code, 200, f"{fname} on {ep} failed: {r.status_code} {r.text}")
                                created_ids.append(r.json()["inspection_id"])

                            # Invalid payloads must return proper HTTP errors
                            r_corrupt = await client.post(
                                "/api/v1/anomaly/predict",
                                files={"file": ("corrupt.jpg", b"\xff\xd8\xffcorrupt", "image/jpeg")},
                            )
                            self.assertEqual(r_corrupt.status_code, 400)

                            r_pdf_ext = await client.post(
                                "/api/v1/anomaly/predict",
                                files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
                            )
                            self.assertEqual(r_pdf_ext.status_code, 415)

                            r_pdf_spoof = await client.post(
                                "/api/v1/anomaly/predict",
                                files={"file": ("spoof.png", pdf_bytes, "image/png")},
                            )
                            self.assertEqual(r_pdf_spoof.status_code, 400)

                            r_huge = await client.post(
                                "/api/v1/anomaly/predict",
                                files={"file": ("huge.png", oversize_payload, "image/png")},
                            )
                            self.assertEqual(r_huge.status_code, 413)

                            for iid in created_ids:
                                await client.delete(f"/api/v1/history/{iid}")
                finally:
                    app.dependency_overrides.clear()
                    test_engine.dispose()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
