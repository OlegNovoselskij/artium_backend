from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependency import limit_by_user, require_role
from app.models.user import User
from app.schemas.generation import ApproveRequest, GenerationOut, GenerationSummaryOut
from app.services import generation_service

router = APIRouter(tags=["generations"])

staff_only = require_role("teacher", "admin")


@router.post(
    "/materials/{material_id}/generations",
    response_model=GenerationOut,
    status_code=status.HTTP_202_ACCEPTED,  # accepted: the draft appears later
    # every generation is a paid call to the provider
    dependencies=[Depends(limit_by_user("llm-generate", limit=20, window_seconds=3600))],
)
def start_generation(material_id: int, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return generation_service.start(db, material_id, user)


@router.get("/materials/{material_id}/generations", response_model=list[GenerationSummaryOut])
def list_generations(material_id: int, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return generation_service.list_for_material(db, material_id, user)


@router.get("/generations/{generation_id}", response_model=GenerationOut)
def get_generation(generation_id: int, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return generation_service.get_for_edit(db, generation_id, user)


@router.post("/generations/{generation_id}/approve", response_model=GenerationOut)
def approve_generation(
    generation_id: int, data: ApproveRequest, user: User = Depends(staff_only), db: Session = Depends(get_db)
):
    return generation_service.approve(db, generation_id, user, data.question_indexes)


@router.post("/generations/{generation_id}/reject", response_model=GenerationOut)
def reject_generation(generation_id: int, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return generation_service.reject(db, generation_id, user)
