from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependency import limit_by_user, require_role
from app.models.user import User
from app.schemas.quiz_run import DecisionIn, QuizRunOut, QuizRunSummaryOut
from app.services import quiz_run_service

router = APIRouter(tags=["quiz-runs"])

staff_only = require_role("teacher", "admin")


@router.post(
    "/materials/{material_id}/quiz-runs",
    response_model=QuizRunOut,
    status_code=status.HTTP_202_ACCEPTED,  # accepted: the worker does the work, the draft appears later
    # every run is many paid calls to the model
    dependencies=[Depends(limit_by_user("quiz-run", limit=10, window_seconds=3600))],
)
def start_run(material_id: int, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return QuizRunOut.from_run(quiz_run_service.start(db, material_id, user))


@router.get("/materials/{material_id}/quiz-runs", response_model=list[QuizRunSummaryOut])
def list_runs(material_id: int, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return quiz_run_service.list_for_material(db, material_id, user)


@router.get("/quiz-runs/{run_id}", response_model=QuizRunOut)
def get_run(run_id: int, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return QuizRunOut.from_run(quiz_run_service.get_for_edit(db, run_id, user))


@router.post("/quiz-runs/{run_id}/decision", response_model=QuizRunOut, status_code=status.HTTP_202_ACCEPTED)
def decide(run_id: int, data: DecisionIn, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return QuizRunOut.from_run(quiz_run_service.decide(db, run_id, user, data))


@router.post("/quiz-runs/{run_id}/retry", response_model=QuizRunOut, status_code=status.HTTP_202_ACCEPTED)
def retry_run(run_id: int, user: User = Depends(staff_only), db: Session = Depends(get_db)):
    return QuizRunOut.from_run(quiz_run_service.retry(db, run_id, user))
