from typing import List, Dict, Optional
from datetime import datetime, timedelta
import re
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from rag import retrieve_syllabus
from data import load_study_plan
from models import StudySession, ProgressStats, QuizResult, QuizQuestion

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")


STUDY_PLAN: List[Dict] = load_study_plan()
STUDY_PLAN_LOCK = False


def get_study_plan(date: Optional[str] = None, subject: Optional[str] = None, status: Optional[str] = None) -> List[Dict]:
    result = STUDY_PLAN
    if date:
        result = [s for s in result if s["date"] == date]
    if subject:
        result = [s for s in result if s["subject"].lower() == subject.lower()]
    if status:
        result = [s for s in result if s["status"].lower() == status.lower()]
    return result


def update_study_plan(action: str, session_data: Dict) -> str:
    global STUDY_PLAN_LOCK
    if STUDY_PLAN_LOCK:
        return "Sorry, the study plan is currently locked. Please try again later."
    STUDY_PLAN_LOCK = True
    try:
        if action == "add":
            new_id = max((s["id"] for s in STUDY_PLAN), default=0) + 1
            session_data["id"] = new_id
            session_data.setdefault("status", "pending")
            session_data.setdefault("duration_hours", 1)
            session_data.setdefault("type", "Study")
            STUDY_PLAN.append(session_data)
            return f"Added new session: {session_data.get('subject')} - {session_data.get('topic')} on {session_data.get('date')} at {session_data.get('time')}."
        elif action == "complete":
            for s in STUDY_PLAN:
                if s["id"] == session_data.get("id"):
                    s["status"] = "completed"
                    return f"Marked session {s['id']} ({s['subject']} - {s['topic']}) as completed."
            return "Session not found."
        elif action == "remove":
            for idx, s in enumerate(STUDY_PLAN):
                if s["id"] == session_data.get("id"):
                    removed = STUDY_PLAN.pop(idx)
                    return f"Removed session: {removed['subject']} - {removed['topic']}."
            return "Session not found."
        elif action == "update":
            for s in STUDY_PLAN:
                if s["id"] == session_data.get("id"):
                    s.update({k: v for k, v in session_data.items() if v is not None})
                    return f"Updated session {s['id']}."
            return "Session not found."
        else:
            return "Invalid action."
    finally:
        STUDY_PLAN_LOCK = False


def analyze_progress(api_key: str) -> Dict:
    total = len(STUDY_PLAN)
    completed = sum(1 for s in STUDY_PLAN if s["status"] == "completed")
    pending = total - completed
    completion_pct = (completed / total * 100) if total > 0 else 0.0
    subject_stats: Dict[str, Dict[str, int]] = {}
    for s in STUDY_PLAN:
        subj = s["subject"]
        if subj not in subject_stats:
            subject_stats[subj] = {"total": 0, "completed": 0}
        subject_stats[subj]["total"] += 1
        if s["status"] == "completed":
            subject_stats[subj]["completed"] += 1
    subject_progress = {}
    subjects_needing_attention = []
    for subj, stats in subject_stats.items():
        pct = (stats["completed"] / stats["total"] * 100) if stats["total"] > 0 else 0.0
        subject_progress[subj] = {
            "total": stats["total"],
            "completed": stats["completed"],
            "pending": stats["total"] - stats["completed"],
            "percentage": round(pct, 2),
        }
        if pct < 40:
            subjects_needing_attention.append(subj)
    return {
        "total_sessions": total,
        "completed_sessions": completed,
        "pending_sessions": pending,
        "completion_percentage": round(completion_pct, 2),
        "subject_progress": subject_progress,
        "subjects_needing_attention": subjects_needing_attention,
    }


def generate_quiz(topic: str, num_questions: int = 3, difficulty: str = "medium", api_key: str = "") -> Dict:
    syllabus_context = retrieve_syllabus(topic, api_key, k=3)
    if not syllabus_context or "No relevant" in syllabus_context:
        return {
            "topic": topic,
            "difficulty": difficulty,
            "questions": [],
            "error": "Could not find relevant syllabus content for this topic.",
        }
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=api_key, temperature=0.7)
    prompt = (
        f"Generate {num_questions} {difficulty}-level multiple-choice quiz questions about '{topic}' "
        f"based on the following syllabus content:\n\n{syllabus_context}\n\n"
        "Return the response in JSON format with this structure:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question": "string",\n'
        '      "options": ["A) ...", "B) ...", "C) ...", "D) ..."],\n'
        '      "correct_answer": "A) ...",\n'
        '      "explanation": "string"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Do not include any markdown formatting or code fences. Return raw JSON only."
    )
    try:
        response = llm.invoke(prompt)
        import json
        text = response.content.strip()
        if text.startswith("```json"):
            text = text.replace("```json", "").replace("```", "").strip()
        quiz_data = json.loads(text)
        questions = []
        for q in quiz_data.get("questions", []):
            questions.append(QuizQuestion(
                question=q.get("question", ""),
                options=q.get("options", []),
                correct_answer=q.get("correct_answer", ""),
                explanation=q.get("explanation", ""),
            ))
        return QuizResult(topic=topic, difficulty=difficulty, questions=questions).dict()
    except Exception:
        return {
            "topic": topic,
            "difficulty": difficulty,
            "questions": [],
            "error": "Failed to generate quiz. Please try again.",
        }


def recommend_next_study(api_key: str) -> Dict:
    progress = analyze_progress(api_key)
    low_subjects = progress.get("subjects_needing_attention", [])
    upcoming = get_study_plan(status="pending")[:5]
    syllabus_context = ""
    if low_subjects:
        syllabus_context = retrieve_syllabus(low_subjects[0], api_key, k=2)
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=api_key, temperature=0.5)
    prompt = (
        "You are an AI study planner. Based on the student's progress and syllabus, recommend what they should study next.\n\n"
        f"Progress summary: {progress}\n\n"
        f"Low-performing subjects: {low_subjects}\n\n"
        f"Upcoming sessions: {upcoming}\n\n"
        f"Relevant syllabus context: {syllabus_context}\n\n"
        "Provide a concise recommendation including:\n"
        "1. Priority subject\n"
        "2. Specific topic to study\n"
        "3. Reason\n"
        "4. Suggested time slot (if available)"
    )
    try:
        response = llm.invoke(prompt)
        return {
            "recommendation": response.content,
            "progress": progress,
            "low_subjects": low_subjects,
            "upcoming": upcoming,
        }
    except Exception:
        return {
            "recommendation": "Focus on your weakest subjects and review upcoming sessions.",
            "progress": progress,
            "low_subjects": low_subjects,
            "upcoming": upcoming,
        }
