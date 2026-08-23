import os
import json
from datetime import datetime, timedelta
from typing import TypedDict, Annotated, List, Dict, Optional
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import ToolNode

from tools import (
    get_study_plan,
    update_study_plan,
    analyze_progress,
    generate_quiz,
    recommend_next_study,
    retrieve_syllabus,
)

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")


def normalize_date(date_str: Optional[str]) -> Optional[str]:
    if not date_str:
        return None
    date_str = date_str.lower().strip()
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    if date_str == "today":
        return today.strftime("%Y-%m-%d")
    elif date_str == "tomorrow":
        return (today + timedelta(days=1)).strftime("%Y-%m-%d")
    elif date_str == "yesterday":
        return (today - timedelta(days=1)).strftime("%Y-%m-%d")
    return date_str


@tool
def tool_get_study_plan(date: Optional[str] = None, subject: Optional[str] = None, status: Optional[str] = None) -> str:
    """Retrieve the student's current study schedule.

    Args:
        date: Filter by date (YYYY-MM-DD format, or 'today', 'tomorrow', 'yesterday').
        subject: Filter by subject name (e.g., 'DBMS', 'Operating Systems').
        status: Filter by status ('pending', 'completed').
    """
    date = normalize_date(date)
    results = get_study_plan(date=date, subject=subject, status=status)
    if results:
        lines = [f"Date: {s['date']} | Time: {s['time']} | Subject: {s['subject']} | Topic: {s['topic']} | Status: {s['status']}" for s in results]
        return "Here is your study plan:\n" + "\n".join(lines)
    return "No study sessions found for the specified criteria."


@tool
def tool_get_syllabus(query: str) -> str:
    """Retrieve relevant syllabus information from the knowledge base using RAG.

    Args:
        query: The topic or question to search for in the syllabus.
    """
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    context = retrieve_syllabus(query, api_key)
    return f"Syllabus information:\n{context}"


@tool
def tool_update_study_plan(action: str, subject: str, topic: str, date: str, time: str, duration_hours: float = 1.0, session_type: str = "Study") -> str:
    """Add, update, remove, or complete a study session.

    Args:
        action: The action to perform ('add', 'complete', 'remove', 'update').
        subject: The subject name (e.g., 'DBMS').
        topic: The topic to study (e.g., 'Normalization').
        date: The date in YYYY-MM-DD format (or 'today', 'tomorrow').
        time: The time in HH:MM format (e.g., '18:00').
        duration_hours: Duration in hours (default 1.0).
        session_type: Type of session ('Study', 'Revision', 'Practice', 'Mock Test').
    """
    date = normalize_date(date)
    session_data = {
        "subject": subject,
        "topic": topic,
        "date": date,
        "time": time,
        "duration_hours": duration_hours,
        "type": session_type,
    }
    if action == "complete":
        matching = [s for s in get_study_plan(subject=subject, date=date, status="pending") if topic.lower() in s["topic"].lower()]
        if matching:
            session_data["id"] = matching[0]["id"]
        else:
            return f"No pending {subject} session found for {topic} on {date}."
    return update_study_plan(action, session_data)


@tool
def tool_analyze_progress() -> str:
    """Analyze study progress and completion statistics."""
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    stats = analyze_progress(api_key)
    return (
        f"Total sessions: {stats['total_sessions']}\n"
        f"Completed: {stats['completed_sessions']}\n"
        f"Pending: {stats['pending_sessions']}\n"
        f"Completion: {stats['completion_percentage']}%\n"
        f"Subject progress: {json.dumps(stats['subject_progress'], indent=2)}\n"
        f"Needs attention: {', '.join(stats['subjects_needing_attention']) if stats['subjects_needing_attention'] else 'None'}"
    )


@tool
def tool_generate_quiz(topic: str, num_questions: int = 3, difficulty: str = "medium") -> str:
    """Generate a quiz on a topic from syllabus content.

    Args:
        topic: The topic to generate questions about.
        num_questions: Number of questions (default 3).
        difficulty: Difficulty level ('easy', 'medium', 'hard').
    """
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    result = generate_quiz(topic, num_questions, difficulty, api_key)
    if "error" in result:
        return result["error"]
    output = f"Quiz on {topic} ({difficulty}):\n\n"
    for idx, q in enumerate(result.get("questions", []), 1):
        output += f"{idx}. {q['question']}\n"
        for opt in q.get("options", []):
            output += f"   {opt}\n"
        output += f"   Answer: {q['correct_answer']}\n"
        output += f"   Explanation: {q['explanation']}\n\n"
    return output


@tool
def tool_recommend_next_study() -> str:
    """Recommend what the student should study next based on progress and syllabus."""
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    result = recommend_next_study(api_key)
    return result.get("recommendation", "No recommendation available.")


tools = [
    tool_get_study_plan,
    tool_get_syllabus,
    tool_update_study_plan,
    tool_analyze_progress,
    tool_generate_quiz,
    tool_recommend_next_study,
]


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


def agent_node(state: AgentState) -> AgentState:
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=os.environ.get("GOOGLE_API_KEY", ""), temperature=0)
    llm_with_tools = llm.bind_tools(tools)
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END


builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))
builder.set_entry_point("agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")
agent = builder.compile()
