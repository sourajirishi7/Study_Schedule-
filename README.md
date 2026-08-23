# AI Study & Exam Planner

An Agentic RAG-based AI study assistant built with LangGraph, ChromaDB, LangChain, and Streamlit. It helps students understand their syllabus, create and manage study plans, track progress, and generate quizzes.

## Problem & Objective

Students struggle with organizing exam preparation, understanding complex syllabus topics, and tracking study progress. This application provides an AI agent that retrieves syllabus information using RAG, manages study schedules, analyzes progress, and generates quizzes.

## Features

- Natural-language interaction
- RAG-powered syllabus retrieval using ChromaDB
- Study plan creation, modification, and tracking
- Progress analysis and recommendations
- Quiz generation from syllabus content
- Multi-tool agent workflow using LangGraph

## Architecture

```
User Input
    ↓
Intent Understanding (LangGraph Router)
    ↓
Agent Decision
    ↓
Tool Execution
    ↓
RAG / Data Processing
    ↓
Agent Re-evaluation
    ↓
Final Answer
```

## Tools

| Tool | Purpose |
|------|---------|
| `get_study_plan` | Retrieve current study schedule |
| `get_syllabus` | Retrieve syllabus info via ChromaDB |
| `update_study_plan` | Add, update, remove, complete sessions |
| `analyze_progress` | Calculate completion stats |
| `generate_quiz` | Generate topic-based quizzes |
| `recommend_next_study` | Recommend what to study next |

## RAG Implementation

Syllabus documents are embedded using Google Generative AI embeddings and stored in ChromaDB. The `get_syllabus` tool retrieves the most relevant syllabus chunks using vector similarity search.

## LangGraph Workflow

The agent uses a StateGraph with three nodes:
1. `router` - Decides which tool to use
2. `tool_executor` - Executes the chosen tool
3. `synthesizer` - Generates the final response

## Technologies

- Python
- Streamlit
- LangChain
- LangGraph
- ChromaDB
- Google Generative AI (Gemini)
- Pandas

## Installation

```bash
git clone <repo-url>
cd ai-study-planner
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file:

```
GOOGLE_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.6-flash
```

## Running Locally

```bash
streamlit run app.py
```

## Render Deployment

1. Push to GitHub
2. Create a new Web Service on Render
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`
5. Add environment variable `GOOGLE_API_KEY`

## Demo Queries

1. "What topics are included in DBMS Unit 3?"
2. "What do I have scheduled tomorrow?"
3. "How is my preparation going?"
4. "Add DBMS normalization tomorrow at 6 PM."
5. "Give me 3 medium questions on deadlocks."
6. "I am weak in normalization. What should I study next?"

## Future Improvements

- Voice input/output
- Export study plans to PDF/CSV
- Reminder notifications
- More subjects and deeper syllabus coverage
- User accounts and persistence
