import time
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.config import DEFAULT_CONFIDENCE_THRESHOLD
from app.database.connection import get_db
from app.schemas.prediction import (
    BatchPredictionItem,
    BatchPredictionResponse,
    PredictionResponse,
)
from app.services.inference import run_wafer_inference
from app.utils.file_validation import (
    validate_and_read_image,
    validate_optional_threshold,
    validate_semiconductor_domain_bytes,
)

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
async def predict_wafer(
    file: UploadFile = File(...),
    wafer_id: str = Form("WFR-300-0001A"),
    lot_id: str = Form("LOT-DEFAULT"),
    fab_line: str = Form("FAB-01 / Bay C"),
    process_step: str = Form("ETCH-POLY-04"),
    notes: Optional[str] = Form(None),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
    db: Session = Depends(get_db),
):
    raw_bytes, filename = await validate_and_read_image(file)
    validate_semiconductor_domain_bytes(raw_bytes, filename)
    checked_thr = validate_optional_threshold(confidence_threshold, "confidence_threshold")
    return await run_in_threadpool(
        run_wafer_inference,
        db=db,
        raw_bytes=raw_bytes,
        filename=filename,
        wafer_id=wafer_id,
        lot_id=lot_id,
        fab_line=fab_line,
        process_step=process_step,
        notes=notes,
        confidence_threshold=checked_thr if checked_thr is not None else DEFAULT_CONFIDENCE_THRESHOLD,
    )


@router.post("/batch-predict", response_model=BatchPredictionResponse)
async def batch_predict_wafers(
    files: List[UploadFile] = File(...),
    lot_id: str = Form("LOT-BATCH-01"),
    fab_line: str = Form("FAB-01 / Bay C"),
    process_step: str = Form("ETCH-POLY-04"),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
    db: Session = Depends(get_db),
):
    if not files:
        raise HTTPException(status_code=400, detail="At least one wafer image is required.")
    if len(files) > 50:
        raise HTTPException(
            status_code=400, detail="Batch size exceeds maximum limit of 50 images per request."
        )

    started = time.perf_counter()
    results: List[BatchPredictionItem] = []
    succeeded = 0
    failed = 0

    for idx, upload in enumerate(files):
        fname = upload.filename or f"wafer_{idx + 1}.png"
        generated_wafer_id = f"{lot_id}-W{idx + 1:02d}"
        try:
            raw_bytes, sanitized = await validate_and_read_image(upload)
            validate_semiconductor_domain_bytes(raw_bytes, sanitized)
            pred = await run_in_threadpool(
                run_wafer_inference,
                db=db,
                raw_bytes=raw_bytes,
                filename=sanitized,
                wafer_id=generated_wafer_id,
                lot_id=lot_id,
                fab_line=fab_line,
                process_step=process_step,
                confidence_threshold=confidence_threshold,
            )
            results.append(
                BatchPredictionItem(
                    filename=sanitized,
                    wafer_id=pred.wafer_id,
                    success=True,
                    prediction=pred,
                )
            )
            succeeded += 1
        except HTTPException as exc:
            failed += 1
            detail_msg = (
                exc.detail.get("message") or str(exc.detail)
                if isinstance(exc.detail, dict)
                else str(exc.detail)
            )
            results.append(
                BatchPredictionItem(
                    filename=fname,
                    wafer_id=generated_wafer_id,
                    success=False,
                    error=detail_msg,
                )
            )
        except Exception as exc:
            failed += 1
            results.append(
                BatchPredictionItem(
                    filename=fname,
                    wafer_id=generated_wafer_id,
                    success=False,
                    error=str(exc),
                )
            )

    total_time = round(time.perf_counter() - started, 4)
    return BatchPredictionResponse(
        total_files=len(files),
        succeeded=succeeded,
        failed=failed,
        total_inference_time=total_time,
        results=results,
    )
