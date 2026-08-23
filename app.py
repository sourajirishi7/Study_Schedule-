import os
import sys
import json
from datetime import datetime, timedelta
from dotenv import load_dotenv
import pandas as pd
import streamlit as st

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from tools import get_study_plan, analyze_progress, update_study_plan
from agent import agent
from rag import load_and_index_syllabus, get_syllabus_retriever
from langchain_core.messages import HumanMessage


def fallback_agent(prompt: str) -> str:
    prompt_lower = prompt.lower()
    if any(k in prompt_lower for k in ["upcoming", "scheduled", "tomorrow", "today", "what do i have", "next plan", "my plan", "next session", "next study"]):
        sessions = get_study_plan(status="pending")
        if not sessions:
            return "You have no upcoming study sessions."
        lines = [f"Date: {s['date']} | Time: {s['time']} | Subject: {s['subject']} | Topic: {s['topic']}" for s in sessions[:10]]
        return "Here are your upcoming sessions:\n" + "\n".join(lines)
    elif any(k in prompt_lower for k in ["completed", "finished", "done"]):
        sessions = get_study_plan(status="completed")
        if not sessions:
            return "You have no completed study sessions yet."
        lines = [f"Date: {s['date']} | Time: {s['time']} | Subject: {s['subject']} | Topic: {s['topic']}" for s in sessions[:10]]
        return "Here are your completed sessions:\n" + "\n".join(lines)
    elif any(k in prompt_lower for k in ["progress", "how am i doing", "completion"]):
        stats = analyze_progress(st.session_state.google_api_key)
        return (
            f"Total sessions: {stats['total_sessions']}\n"
            f"Completed: {stats['completed_sessions']}\n"
            f"Pending: {stats['pending_sessions']}\n"
            f"Completion: {stats['completion_percentage']}%\n"
            f"Subject progress: {json.dumps(stats['subject_progress'], indent=2)}\n"
            f"Needs attention: {', '.join(stats['subjects_needing_attention']) if stats['subjects_needing_attention'] else 'None'}"
        )
    elif any(k in prompt_lower for k in ["add a", "schedule a", "new session", "create a", "book a"]):
        return "I can help you add a study session. Please use the 'Study Plan' tab to add it directly, or tell me the subject, topic, date, and time."
    elif any(k in prompt_lower for k in ["quiz", "question", "test"]):
        return "I can generate a quiz for you. Please use the 'Study Plan' tab or wait for the AI service to be available."
    return "I am currently experiencing high demand. Please try again in a minute, or use the 'Study Plan' tab to manage your schedule directly."


st.set_page_config(page_title="AI Study & Exam Planner", page_icon="📚", layout="wide")

if "google_api_key" not in st.session_state:
    st.session_state.google_api_key = os.environ.get("GOOGLE_API_KEY", "")
if "messages" not in st.session_state:
    st.session_state.messages = []
if "study_plan" not in st.session_state:
    st.session_state.study_plan = get_study_plan()


def ensure_rag_index():
    if not st.session_state.google_api_key:
        return None
    try:
        return get_syllabus_retriever(st.session_state.google_api_key)
    except Exception:
        try:
            return load_and_index_syllabus(st.session_state.google_api_key)
        except Exception:
            return None


st.title("📚 AI Study & Exam Planner")
st.caption("Your personal AI assistant for exam preparation")

with st.sidebar:
    st.header("📊 Progress")
    try:
        progress = analyze_progress(st.session_state.google_api_key)
        st.metric("Completion", f"{progress['completion_percentage']}%")
        st.metric("Completed", progress['completed_sessions'])
        st.metric("Pending", progress['pending_sessions'])
        for subj, data in progress['subject_progress'].items():
            st.progress(data['percentage'] / 100, text=f"{subj}: {data['percentage']}%")
    except Exception:
        st.warning("Progress data unavailable.")

    st.header("📅 Upcoming")
    upcoming = get_study_plan(status="pending")[:5]
    for s in upcoming:
        st.write(f"**{s['date']} {s['time']}**\n{s['subject']} - {s['topic']}")

tab1, tab2 = st.tabs(["💬 Chat", "📋 Study Plan"])

with tab1:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask me anything about your studies..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = None
                try:
                    if not st.session_state.google_api_key:
                        response = "Please configure your Google API key to use the AI assistant."
                    else:
                        state = {
                            "messages": [HumanMessage(content=prompt)],
                        }
                        result = agent.invoke(state)
                        final_msg = result["messages"][-1]
                        if isinstance(final_msg.content, list):
                            response = "".join(block.get("text", "") for block in final_msg.content if isinstance(block, dict))
                        else:
                            response = final_msg.content
                except Exception as e:
                    error_message = str(e)
                    if "quota" in error_message.lower() or "rate limit" in error_message.lower() or "429" in error_message:
                        response = fallback_agent(prompt)
                    elif "api key" in error_message.lower() or "invalid" in error_message.lower():
                        response = "The AI service is not properly configured. Please contact support."
                    else:
                        response = "Sorry, I encountered an error. Please try again."
                if response:
                    st.markdown(response)
        if response:
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.rerun()

with tab2:
    st.subheader("Current Study Plan")
    plan = get_study_plan()
    if plan:
        df = pd.DataFrame(plan)
        df = df.sort_values(by=["date", "time"])
        st.dataframe(df[["date", "time", "subject", "topic", "duration_hours", "type", "status"]], use_container_width=True)
    else:
        st.info("No study sessions found.")

    col1, col2, col3 = st.columns(3)
    with col1:
        subject = st.text_input("Subject")
    with col2:
        topic = st.text_input("Topic")
    with col3:
        date = st.date_input("Date", value=datetime.now() + timedelta(days=1))
    time = st.time_input("Time", value=datetime.strptime("14:00", "%H:%M").time())
    duration = st.number_input("Duration (hours)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
    session_type = st.selectbox("Type", ["Study", "Revision", "Practice", "Mock Test"])

    if st.button("Add Session"):
        session_data = {
            "date": date.strftime("%Y-%m-%d"),
            "time": time.strftime("%H:%M"),
            "subject": subject,
            "topic": topic,
            "duration_hours": duration,
            "type": session_type,
            "status": "pending",
        }
        result = update_study_plan("add", session_data)
        st.success(result)
        st.session_state.study_plan = get_study_plan()
        st.rerun()
