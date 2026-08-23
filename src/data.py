from datetime import datetime, timedelta
from typing import List, Dict, Optional
import random


def generate_sample_study_plan(days: int = 30) -> List[Dict]:
    plan = []
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    subjects = [
        {"subject": "DBMS", "topics": ["SQL Joins", "Normalization", "ER Model", "Transactions", "B+ Trees", "Recovery"]},
        {"subject": "Operating Systems", "topics": ["CPU Scheduling", "Deadlocks", "Memory Management", "Paging", "Semaphores"]},
        {"subject": "Artificial Intelligence", "topics": ["BFS/DFS", "A* Search", "Minimax", "Neural Networks", "Knowledge Representation"]},
    ]
    event_types = ["Study", "Revision", "Practice", "Mock Test"]
    statuses = ["pending", "completed", "pending", "pending"]

    for i in range(days):
        date = today + timedelta(days=i)
        if random.random() < 0.3:
            continue
        subj = random.choice(subjects)
        topic = random.choice(subj["topics"])
        event_type = random.choice(event_types)
        hour = random.choice([9, 11, 14, 16, 18, 20])
        minute = random.choice([0, 30])
        duration = random.choice([1, 1.5, 2])
        status = random.choice(statuses) if i < 7 else "pending"
        plan.append({
            "id": i + 1,
            "date": date.strftime("%Y-%m-%d"),
            "time": f"{hour:02d}:{minute:02d}",
            "subject": subj["subject"],
            "topic": topic,
            "duration_hours": duration,
            "type": event_type,
            "status": status,
        })
    return plan


def load_study_plan() -> List[Dict]:
    return generate_sample_study_plan(30)
