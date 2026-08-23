from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class StudySession(BaseModel):
    id: int
    date: str
    time: str
    subject: str
    topic: str
    duration_hours: float
    type: str
    status: str


class ProgressStats(BaseModel):
    total_sessions: int
    completed_sessions: int
    pending_sessions: int
    completion_percentage: float
    subject_progress: dict
    subjects_needing_attention: list


class QuizQuestion(BaseModel):
    question: str
    options: List[str]
    correct_answer: str
    explanation: str


class QuizResult(BaseModel):
    topic: str
    difficulty: str
    questions: List[QuizQuestion]


class SyllabusInfo(BaseModel):
    subject: str
    unit: Optional[str]
    topics: List[str]
    description: str
