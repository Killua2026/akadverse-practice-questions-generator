"""
AkadVerse Practice Questions Generator (Exam Prep)
Tier 5 | Microservice Port: 8010
========================================================================
v1.0 - Initial build.

What this service does:
  A student-facing exam preparation tool. Students request practice
  questions on a topic, and the service:

    1. RAG PIPELINE: Queries a FAISS index built from the Sample Questions
       Generator's database to retrieve existing questions on that topic
       as structural exemplars (templates). These exemplars tell Gemini
       exactly what style, format, and difficulty to mirror.

    2. GENERATION: Passes the exemplars + student request to Gemini, which
       generates new, unique questions that mirror the exemplars' structure
       but contain completely different content. Students cannot predict the
       exact questions but will recognise the pattern from exam practice.

    3. TIMED SESSION: The generated questions form a practice exam session
       with a configurable time limit (default 30 minutes). The session
       tracks state: active → submitted → completed.

    4. GRADING: On submission, MCQ and True/False are graded by exact match.
       Short answer, calculation, and essay are graded by Gemini, which
       returns a mark out of the available marks and brief feedback.

    5. FEEDBACK: A per-question feedback report is returned immediately
       with correct answers, student answers, marks, and explanations.

    6. INSIGHT ENGINE: Results are published as a Kafka mock event
       'assessment.completed' for exam readiness tracking.

Architecture:
  - FAISS index built at startup from akadverse_questions.db
    (the Sample Questions Generator's database, port 8009).
  - If akadverse_questions.db is empty or missing, RAG falls back
    gracefully to generating questions without exemplars.
  - Practice sessions and results stored in a separate SQLite database:
    akadverse_practice.db (simulates PostgreSQL).
  - Three session states: active / submitted / completed.
  - Timer enforced server-side. Late submissions are accepted but flagged.
  - Port: 8010

Endpoints:
  POST /generate-practice      — Generate questions + create a session
  POST /submit-session/{id}    — Submit answers and receive graded feedback
  GET  /session/{id}           — Retrieve a session (questions or results)
  GET  /sessions               — List practice sessions for a student
  GET  /health                 — Service status including RAG index state
"""

import json
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from typing import AsyncIterator, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

# Unified Google GenAI SDK for embeddings and LLM grading
from google import genai

# LangChain for structured generation and embeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate


# Load variables from .env before constants are resolved.
load_dotenv()


# =========================================================
# CONSTANTS
# =========================================================

# Path to the Sample Questions Generator's database.
# This service READS from it to build the RAG index.
# It never writes to it.
# Allows overriding the source DB path via .env, with a safe default.
SAMPLE_QUESTIONS_DB = os.getenv(
    "SAMPLE_QUESTIONS_DB_PATH",
    "akadverse_questions.db" # fallback if .env is missing
)

# Path to this service's own session and results database.
PRACTICE_DB = "akadverse_practice.db"

# Default session duration in minutes if none is specified.
DEFAULT_SESSION_MINUTES = 30

# Maximum number of questions per practice session.
MAX_SESSION_QUESTIONS = 30

# Number of exemplar questions retrieved from FAISS per generation request.
# More exemplars = better style calibration, but longer prompt.
RAG_TOP_K = 5

# Minimum characters of question text required to be worth embedding.
# Very short questions (e.g. corrupted data) are skipped during indexing.
MIN_QUESTION_TEXT_LENGTH = 10

# Grading thresholds: below PARTIAL_CREDIT_THRESHOLD, no marks awarded.
# Between threshold and 1.0, partial marks are awarded.
PARTIAL_CREDIT_THRESHOLD = 0.3

# Threading locks for concurrent database writes
session_db_lock = threading.Lock()

# Module-level FAISS index reference. Populated at startup.
# If the sample questions database is empty, this remains None
# and generation proceeds without RAG exemplars.
_faiss_index: Optional[FAISS] = None
_faiss_index_size: int = 0


# =========================================================
# PYDANTIC SCHEMAS
# =========================================================

class GeneratePracticeRequest(BaseModel):
    """
    Request body for POST /generate-practice.
    Specifies what practice questions to generate and session settings.
    """
    student_id: str = Field(
        description="Student identifier, e.g. their username or matriculation number."
    )
    course_code: str = Field(
        description="Course code to generate questions for, e.g. 'CSC 301'."
    )
    topic: str = Field(
        description=(
            "Topic to focus questions on, e.g. 'Binary Search Trees'. "
            "Should match a topic in the question bank for best RAG retrieval."
        )
    )
    question_count: int = Field(
        default=10,
        ge=1,
        le=MAX_SESSION_QUESTIONS,
        description=f"Number of practice questions to generate (1–{MAX_SESSION_QUESTIONS})."
    )
    formats: List[str] = Field(
        default=["MCQ", "SHORT_ANSWER"],
        description=(
            "Question formats to include. Supported: MCQ, SHORT_ANSWER, "
            "CALCULATION, ESSAY, TRUE_FALSE."
        )
    )
    difficulty_level: str = Field(
        default="MIXED",
        description=(
            "Difficulty level: KNOWLEDGE, COMPREHENSION, APPLICATION, "
            "ANALYSIS, SYNTHESIS, or MIXED for a balanced distribution."
        )
    )
    session_duration_minutes: int = Field(
        default=DEFAULT_SESSION_MINUTES,
        ge=5,
        le=180,
        description="Time limit for the practice session in minutes (5–180)."
    )
    google_api_key: str = Field(
        description="Your Google Gemini API key."
    )


class StudentAnswer(BaseModel):
    """A single answer submitted by the student for one question."""
    question_id: str = Field(description="The ID of the question being answered.")
    student_answer: str = Field(
        description=(
            "The student's answer. For MCQ, provide the option letter (A/B/C/D). "
            "For True/False, provide 'True' or 'False'. "
            "For all other formats, provide the full answer text."
        )
    )


class SubmitSessionRequest(BaseModel):
    """Request body for POST /submit-session/{session_id}."""
    student_id: str = Field(description="Must match the student_id from session creation.")
    answers: List[StudentAnswer] = Field(
        description="The student's answers, one per question in the session."
    )
    google_api_key: str = Field(
        description="Your Google Gemini API key. Used for LLM-graded questions."
    )


class QuestionFeedback(BaseModel):
    """Graded feedback for a single question."""
    question_id: str
    question_text: str
    question_format: str
    student_answer: str
    correct_answer: str
    marks_awarded: float
    marks_available: int
    is_correct: bool
    feedback: str
    explanation: str


class SessionResult(BaseModel):
    """Complete graded result for a practice session."""
    session_id: str
    student_id: str
    course_code: str
    topic: str
    total_marks_awarded: float
    total_marks_available: int
    percentage_score: float
    time_taken_seconds: Optional[int]
    late_submission: bool
    question_feedback: List[QuestionFeedback]
    overall_feedback: str
    submitted_at: str


# =========================================================
# DATABASE HELPERS
# =========================================================

def init_practice_db() -> None:
    """
    Creates the practice sessions database tables on startup.

    Tables:
      practice_sessions   — one row per session (metadata and state)
      session_questions   — one row per question within a session,
                            including the student's answer after submission
      practice_results    — one row per completed session (graded summary)
    """
    try:
        with get_practice_db() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS practice_sessions (
                    session_id          TEXT PRIMARY KEY,
                    student_id          TEXT NOT NULL,
                    course_code         TEXT NOT NULL,
                    topic               TEXT NOT NULL,
                    state               TEXT NOT NULL DEFAULT 'active',
                    question_count      INTEGER NOT NULL,
                    duration_minutes    INTEGER NOT NULL,
                    deadline_utc        TEXT NOT NULL,
                    rag_exemplars_used  INTEGER NOT NULL DEFAULT 0,
                    created_at          TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_questions (
                    id              TEXT PRIMARY KEY,
                    session_id      TEXT NOT NULL REFERENCES practice_sessions(session_id),
                    question_order  INTEGER NOT NULL,
                    question_text   TEXT NOT NULL,
                    question_format TEXT NOT NULL,
                    options_json    TEXT,
                    correct_answer  TEXT NOT NULL,
                    marks_available INTEGER NOT NULL,
                    explanation     TEXT NOT NULL,
                    student_answer  TEXT,
                    submitted_at    TEXT
                );

                CREATE TABLE IF NOT EXISTS practice_results (
                    session_id              TEXT PRIMARY KEY REFERENCES practice_sessions(session_id),
                    student_id              TEXT NOT NULL,
                    course_code             TEXT NOT NULL,
                    topic                   TEXT NOT NULL,
                    total_marks_awarded     REAL NOT NULL,
                    total_marks_available   INTEGER NOT NULL,
                    percentage_score        REAL NOT NULL,
                    time_taken_seconds      INTEGER,
                    late_submission         INTEGER NOT NULL DEFAULT 0,
                    overall_feedback        TEXT NOT NULL,
                    completed_at            TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ps_student ON practice_sessions(student_id);
                CREATE INDEX IF NOT EXISTS idx_sq_session ON session_questions(session_id);
                CREATE INDEX IF NOT EXISTS idx_pr_student ON practice_results(student_id);
            """)
            conn.commit()
        print("[DB] Practice sessions database initialised successfully.")
    except sqlite3.Error as e:
        print(f"[DB ERROR] Initialisation failed: {e}")
        raise


@contextmanager
def get_practice_db():
    """
    Context manager for the practice sessions SQLite database.
    Guarantees the connection is always closed, enables column-name row access.
    """
    conn = None
    try:
        conn = sqlite3.connect(PRACTICE_DB)
        conn.row_factory = sqlite3.Row
        yield conn
    except sqlite3.Error as e:
        if conn:
            conn.rollback()
        print(f"[DB ERROR] {e}")
        raise
    finally:
        if conn:
            conn.close()


@contextmanager
def get_sample_db():
    """
    Context manager for the Sample Questions Generator's read-only database.
    Opens in read-only URI mode to prevent accidental writes.
    Falls back to normal connection if URI mode fails (e.g. older SQLite).
    """
    conn = None
    try:
        try:
            # Open read-only via URI to prevent any accidental writes
            conn = sqlite3.connect(
                f"file:{SAMPLE_QUESTIONS_DB}?mode=ro", uri=True
            )
        except sqlite3.OperationalError:
            # URI mode not supported on this SQLite build -- fall back to normal
            conn = sqlite3.connect(SAMPLE_QUESTIONS_DB)
        conn.row_factory = sqlite3.Row
        yield conn
    except sqlite3.Error as e:
        print(f"[SampleDB ERROR] {e}")
        raise
    finally:
        if conn:
            conn.close()


# =========================================================
# MODEL DISCOVERY
# =========================================================

def get_valid_model_name(api_key_str: str) -> str:
    """
    Dynamically discovers the best available Gemini generative model.
    Consistent with the pattern used across all Tier 5 microservices.
    Falls back to 'gemini-1.5-flash' if discovery fails.
    """
    try:
        client = genai.Client(api_key=api_key_str)
        all_models = [
            m.name.replace("models/", "")
            for m in client.models.list()
            if m.name
        ]
        priority = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-pro"]
        for preferred in priority:
            if preferred in all_models:
                print(f"[Model] Using generative model: {preferred}")
                return preferred
        if all_models:
            return all_models[0]
    except Exception as e:
        print(f"[Model WARNING] Discovery failed ({e}). Defaulting to 'gemini-1.5-flash'.")
    return "gemini-1.5-flash"


def get_valid_embedding_model(api_key_str: str) -> str:
    """
    Dynamically discovers the best available Gemini embedding model.
    Filters the model list for models that support 'embedContent'.
    Falls back to 'models/gemini-embedding-001' if discovery fails.
    """
    try:
        client = genai.Client(api_key=api_key_str)
        embedding_models = []
        for m in client.models.list():
            if m.name and m.supported_actions:
                if "embedContent" in m.supported_actions:
                    embedding_models.append(m.name)

        priority = [
            "models/gemini-embedding-001",
            "models/text-embedding-004",
            "models/embedding-001",
        ]
        for preferred in priority:
            if preferred in embedding_models:
                print(f"[Model] Using embedding model: {preferred}")
                return preferred

        if embedding_models:
            print(f"[Model] Using first available embedding model: {embedding_models[0]}")
            return embedding_models[0]

    except Exception as e:
        print(f"[Model WARNING] Embedding model discovery failed ({e}). Using fallback.")

    return "models/gemini-embedding-001"


# =========================================================
# RAG INDEX BUILDER
# =========================================================

def build_faiss_index(api_key: str) -> tuple[Optional[FAISS], int]:
    """
    Builds a FAISS vector index from the Sample Questions Generator's database.

    Each question's text is embedded using Gemini embeddings and stored
    with its metadata (format, difficulty, topic, correct answer) as
    LangChain Document metadata. This allows retrieval to be filtered
    by topic, format, and difficulty at query time.

    Called once at service startup. Returns (None, 0) gracefully if:
      - akadverse_questions.db does not exist
      - The questions table is empty
      - Embedding fails for any reason

    The caller (lifespan handler) stores the result in module-level globals
    so all request handlers can access the index without rebuilding it.

    Returns:
        Tuple of (FAISS index or None, count of indexed questions)
    """
    import os

    # Check if the sample questions database exists before attempting to open it
    if not os.path.exists(SAMPLE_QUESTIONS_DB):
        print(
            f"[RAG] '{SAMPLE_QUESTIONS_DB}' not found. "
            "RAG will be disabled. Run the Sample Questions Generator (port 8009) "
            "and generate at least one batch to enable RAG."
        )
        return None, 0

    try:
        with get_sample_db() as conn:
            rows = conn.execute(
                """
                SELECT question_id, topic, format, difficulty,
                       question_text, correct_answer, explanation
                FROM questions
                WHERE LENGTH(question_text) >= ?
                ORDER BY created_at DESC
                """,
                (MIN_QUESTION_TEXT_LENGTH,)
            ).fetchall()

        if not rows:
            print(
                "[RAG] Questions table is empty. Generate questions via the "
                "Sample Questions Generator (port 8009) to enable RAG."
            )
            return None, 0

        print(f"[RAG] Building FAISS index from {len(rows)} questions...")

        # Convert each question row into a LangChain Document.
        # The page_content is what gets embedded.
        # The metadata is stored alongside and returned with retrieved docs.
        documents = [
            Document(
                page_content=(
                    f"Topic: {row['topic']}\n"
                    f"Format: {row['format']}\n"
                    f"Difficulty: {row['difficulty']}\n"
                    f"Question: {row['question_text']}"
                ),
                metadata={
                    "question_id":   row["question_id"],
                    "topic":         row["topic"],
                    "format":        row["format"],
                    "difficulty":    row["difficulty"],
                    "question_text": row["question_text"],
                    "correct_answer": row["correct_answer"],
                    "explanation":   row["explanation"],
                }
            )
            for row in rows
        ]

        # Discover the embedding model dynamically
        embedding_model_name = get_valid_embedding_model(api_key)

        embeddings = GoogleGenerativeAIEmbeddings(
            model=embedding_model_name,
            api_key=SecretStr(api_key)
        )

        # Build the FAISS index -- this embeds all documents
        index = FAISS.from_documents(documents, embeddings)
        print(
            f"[RAG] FAISS index built successfully: {len(documents)} questions indexed "
            f"using '{embedding_model_name}'."
        )
        return index, len(documents)

    except Exception as e:
        print(
            f"[RAG WARNING] Failed to build FAISS index: {e}. "
            "Practice questions will be generated without RAG exemplars."
        )
        return None, 0


def retrieve_exemplars(
    topic: str,
    formats: List[str],
    difficulty: str,
    api_key: str,
    k: int = RAG_TOP_K
) -> List[Dict]:
    """
    Queries the FAISS index to retrieve structurally similar example questions.

    The retrieval query embeds the topic + format + difficulty combination
    to find questions that serve as the best structural templates for generation.

    If the index is not available (empty database at startup), returns an
    empty list and generation proceeds without exemplars.

    Args:
        topic:      The topic to retrieve examples for.
        formats:    List of requested question formats.
        difficulty: Requested difficulty level.
        api_key:    Gemini API key for the query embedding.
        k:          Number of exemplars to retrieve.

    Returns:
        List of question metadata dictionaries, or [] if RAG unavailable.
    """
    global _faiss_index

    if _faiss_index is None:
        print("[RAG] Index not available. Generating without exemplars.")
        return []

    try:
        # Compose the retrieval query to find the most structurally similar questions
        formats_str = ", ".join(formats)
        query = (
            f"Topic: {topic}\n"
            f"Format: {formats_str}\n"
            f"Difficulty: {difficulty}"
        )

        # Retrieve top-k most similar documents
        results = _faiss_index.similarity_search(query, k=k)

        exemplars = [doc.metadata for doc in results]
        print(
            f"[RAG] Retrieved {len(exemplars)} exemplar(s) for topic='{topic}', "
            f"formats={formats}, difficulty='{difficulty}'."
        )
        return exemplars

    except Exception as e:
        print(f"[RAG WARNING] Retrieval failed: {e}. Generating without exemplars.")
        return []


# =========================================================
# GENERATION PROMPT
# =========================================================

GENERATION_PROMPT = PromptTemplate(
    template="""You are an expert exam question writer for Nigerian universities.
Your task is to generate practice exam questions that MIRROR the style, structure,
and difficulty of the exemplar questions provided below. Students will use these
to prepare for their actual examinations.

COURSE: {course_code}
TOPIC: {topic}
REQUESTED FORMATS: {formats}
DIFFICULTY LEVEL: {difficulty_level}
NUMBER OF QUESTIONS TO GENERATE: {question_count}

{exemplar_section}

GENERATION RULES:
1. Mirror the structural DNA of the exemplars: sentence patterns, complexity,
   depth of reasoning required, and marking conventions.
2. Generate COMPLETELY NEW content — do not reuse any question text, numbers,
   or examples from the exemplars.
3. MCQ: exactly 4 options (A/B/C/D), one clearly correct, plausible distractors.
4. SHORT_ANSWER: answerable in 2-4 sentences with a clear model answer.
5. CALCULATION: state all working steps clearly in the correct_answer field.
6. ESSAY: scoped for the stated level, key marking points in correct_answer.
7. TRUE_FALSE: a clear declarative statement with True or False answer.
8. The 'explanation' field must educate the student on WHY the answer is correct.
9. Mark allocation: MCQ=1-2, SHORT_ANSWER=3-5, CALCULATION=5-10,
   TRUE_FALSE=1-2, ESSAY=10-20.
10. CRITICAL — use these EXACT strings for 'format' field:
    "MCQ" / "SHORT_ANSWER" / "CALCULATION" / "ESSAY" / "TRUE_FALSE"

Respond with a JSON object with a 'questions' array of exactly {question_count} objects.
Each object must have these fields:
  - format: string (one of the exact values above)
  - question_text: string
  - options: array of 4 strings for MCQ (null for all other formats)
  - correct_answer: string
  - marks_available: integer
  - explanation: string
""",
    input_variables=[
        "course_code", "topic", "formats", "difficulty_level",
        "question_count", "exemplar_section"
    ]
)


def build_exemplar_section(exemplars: List[Dict]) -> str:
    """
    Formats the retrieved exemplar questions into the prompt section that
    instructs Gemini on what structural pattern to mirror.

    If no exemplars are available, returns a fallback instruction telling
    Gemini to generate questions appropriate for the stated level without
    a specific structural template.
    """
    if not exemplars:
        return (
            "STYLE REFERENCE: No exemplar questions are available in the bank yet. "
            "Generate questions appropriate for Nigerian 300-level university exams, "
            "using clear academic English and exam conventions."
        )

    lines = [
        "EXEMPLAR QUESTIONS (mirror the structure and difficulty of these — "
        "generate NEW questions with the same pattern):\n"
    ]
    for i, ex in enumerate(exemplars, start=1):
        lines.append(f"--- Exemplar {i} ---")
        lines.append(f"Format:     {ex.get('format', 'UNKNOWN')}")
        lines.append(f"Difficulty: {ex.get('difficulty', 'UNKNOWN')}")
        lines.append(f"Question:   {ex.get('question_text', '')}")
        lines.append(f"Answer:     {ex.get('correct_answer', '')}")
        lines.append("")

    return "\n".join(lines)


# =========================================================
# GRADING LOGIC
# =========================================================

def grade_exact_match(student_answer: str, correct_answer: str) -> tuple[bool, float]:
    """
    Grades MCQ and True/False questions by normalised exact string comparison.
    Case-insensitive, strips whitespace.

    Returns:
        Tuple of (is_correct: bool, score_fraction: float 0.0 or 1.0)
    """
    normalised_student = student_answer.strip().upper()
    normalised_correct = correct_answer.strip().upper()

    # For MCQ, also accept just the letter if the correct answer contains a letter
    # e.g. student submits "B" when correct answer is "B. O(log n)"
    if len(normalised_correct) > 1 and normalised_student == normalised_correct[0]:
        return True, 1.0

    is_correct = normalised_student == normalised_correct
    return is_correct, 1.0 if is_correct else 0.0


def grade_with_llm(
    question_text: str,
    student_answer: str,
    correct_answer: str,
    question_format: str,
    marks_available: int,
    api_key: str,
    model_name: str
) -> tuple[float, str]:
    """
    Grades short answer, calculation, and essay questions using Gemini.

    Gemini is given the question, the model answer, and the student's answer.
    It returns a mark out of the available marks and brief constructive feedback.

    The response is parsed expecting JSON with 'marks_awarded' and 'feedback' fields.
    Falls back to awarding 0 marks with an error message if parsing fails.

    Args:
        question_text:    The full question text.
        student_answer:   What the student wrote.
        correct_answer:   The model answer or key marking points.
        question_format:  The question type (SHORT_ANSWER, CALCULATION, ESSAY).
        marks_available:  Maximum marks for this question.
        api_key:          Gemini API key.
        model_name:       The model to use for grading.

    Returns:
        Tuple of (marks_awarded: float, feedback: str)
    """
    grading_prompt = f"""You are an experienced university lecturer grading a student's answer.

Question ({question_format}): {question_text}

Model Answer / Key Points: {correct_answer}

Student's Answer: {student_answer}

Marks Available: {marks_available}

Grade the student's answer fairly. Award full marks if the answer demonstrates
complete understanding. Award partial marks for partially correct responses.
Award 0 if the answer is incorrect, irrelevant, or not attempted.

Respond with ONLY a JSON object in this exact format:
{{"marks_awarded": <number>, "feedback": "<brief constructive feedback for the student>"}}

The marks_awarded must be between 0 and {marks_available} (decimals allowed).
The feedback must be 1-2 sentences, constructive, and mention what was missing if not full marks."""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=grading_prompt
        )

        # Clean the response text to extract JSON
        response_text = (response.text or "").strip()
        # Remove markdown code fences if present
        if response_text.startswith("```"):
            lines = response_text.splitlines()
            response_text = "\n".join(
                line for line in lines
                if not line.strip().startswith("```")
            )

        result = json.loads(response_text)
        marks = float(result.get("marks_awarded", 0))
        feedback = str(result.get("feedback", "No feedback provided."))

        # Clamp marks to valid range
        marks = max(0.0, min(float(marks_available), marks))
        return marks, feedback

    except json.JSONDecodeError as e:
        print(f"[Grade WARNING] Failed to parse LLM grading response: {e}. Awarding 0.")
        return 0.0, "Could not parse grading response. Please check your answer manually."
    except Exception as e:
        print(f"[Grade WARNING] LLM grading failed: {e}. Awarding 0.")
        return 0.0, f"Automated grading encountered an error. Please review manually."


# =========================================================
# FASTAPI APPLICATION
# =========================================================

@asynccontextmanager
async def lifespan(_: "FastAPI") -> AsyncIterator[None]:
    """
    Startup: initialises the practice database and builds the FAISS RAG index.
    Shutdown: logs a clean stop message.

    The FAISS index requires an API key. We use a startup sentinel approach:
    the index is built lazily on the first request if an API key was not
    available at startup. However, if akadverse_questions.db already exists
    and is populated, we try to build at startup to surface any issues early.
    """
    global _faiss_index, _faiss_index_size

    print("[Startup] AkadVerse Practice Questions Generator initialising...")
    init_practice_db()

    # Check if the sample questions DB exists for startup logging
    import os
    if os.path.exists(SAMPLE_QUESTIONS_DB):
        print(
            f"[Startup] Found '{SAMPLE_QUESTIONS_DB}'. "
            "RAG index will be built on the first /generate-practice request "
            "(requires API key from request payload)."
        )
    else:
        print(
            f"[Startup] '{SAMPLE_QUESTIONS_DB}' not found. "
            "RAG disabled until the Sample Questions Generator (port 8009) "
            "has generated at least one batch of questions."
        )

    print(
        "[Startup] Ready. Run with: "
        "uvicorn practice_questions_generator:app --host 127.0.0.1 --port 8010 --reload"
    )
    yield
    print("[Shutdown] AkadVerse Practice Questions Generator stopped.")


app = FastAPI(
    title="AkadVerse — Practice Questions Generator API",
    description=(
        "Tier 5 student exam prep tool. Generates practice questions that mirror "
        "the style and difficulty of instructor-provided sample questions. "
        "Supports timed sessions with instant graded feedback."
    ),
    version="1.0",
    lifespan=lifespan
)


# =========================================================
# ENDPOINT 1: Generate practice questions and create a session
# =========================================================

@app.post("/generate-practice", tags=["Practice"])
async def generate_practice(request: GeneratePracticeRequest):
    """
    Generates practice questions using the RAG pipeline and creates a timed
    practice session for the student.

    Pipeline:
      1. Retrieve exemplar questions from FAISS (or skip if index unavailable)
      2. Generate new questions mirroring the exemplars using Gemini
      3. Store questions in the practice sessions database
      4. Return the session ID, questions (without answers), and deadline

    The student should call POST /submit-session/{session_id} when done.
    Answers and explanations are NOT returned here -- only questions.
    """
    global _faiss_index, _faiss_index_size

    # -- Validate formats --
    valid_formats = {"MCQ", "SHORT_ANSWER", "ESSAY", "CALCULATION", "TRUE_FALSE"}
    invalid = [f for f in request.formats if f.upper() not in valid_formats]
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid format(s): {invalid}. Valid: {list(valid_formats)}"
        )
    formats_upper = [f.upper() for f in request.formats]

    # -- Build RAG index lazily on first request if not yet built --
    if _faiss_index is None:
        print("[RAG] Building FAISS index on first request...")
        _faiss_index, _faiss_index_size = build_faiss_index(request.google_api_key)

    # -- Step 1: Retrieve exemplar questions --
    exemplars = retrieve_exemplars(
        topic=request.topic,
        formats=formats_upper,
        difficulty=request.difficulty_level,
        api_key=request.google_api_key,
        k=RAG_TOP_K
    )

    # -- Step 2: Build and invoke generation prompt --
    selected_model = get_valid_model_name(request.google_api_key)
    llm = ChatGoogleGenerativeAI(
        model=selected_model,
        api_key=request.google_api_key,
        temperature=0.6,
        # Force JSON-formatted responses for reliable parsing.
        response_mime_type="application/json"
    )

    # Parse the model output directly into Python dictionaries/lists.
    parser = JsonOutputParser()
    chain = llm | parser

    exemplar_section = build_exemplar_section(exemplars)

    prompt_text = GENERATION_PROMPT.format(
        course_code=request.course_code,
        topic=request.topic,
        formats=", ".join(formats_upper),
        difficulty_level=request.difficulty_level,
        question_count=request.question_count,
        exemplar_section=exemplar_section
    )

    print(
        f"[Generate] {request.question_count} practice questions for "
        f"'{request.topic}' ({request.course_code}) | "
        f"Exemplars: {len(exemplars)} | Model: {selected_model}"
    )

    try:
        # Invoke the model+parser pipeline; parsing errors surface as exceptions.
        result = chain.invoke(prompt_text)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini generation failed: {e}"
        )

    # Guard against unexpected payloads that do not include the expected key.
    questions_data = result.get("questions", []) if isinstance(result, dict) else []

    if not questions_data:
        raise HTTPException(
            status_code=500,
            detail="Gemini returned an empty questions list. Please try again."
        )

    # -- Step 3: Create the session in the database --
    session_id = uuid4().hex[:16]
    now_utc = datetime.now(timezone.utc)
    deadline_utc = datetime.fromtimestamp(
        now_utc.timestamp() + (request.session_duration_minutes * 60),
        tz=timezone.utc
    )

    questions_for_student = []   # No answers -- what the student sees
    questions_for_db = []        # Full data including answers -- stored securely

    for i, q in enumerate(questions_data):
        q_id = f"{session_id}-Q{i+1:02d}"

        # Safely extract fields with defaults to handle unexpected Gemini output
        fmt           = str(q.get("format", "MCQ")).upper()
        question_text = str(q.get("question_text", ""))
        options       = q.get("options") if fmt == "MCQ" else None
        correct_ans   = str(q.get("correct_answer", ""))
        marks         = int(q.get("marks_available", 2))
        explanation   = str(q.get("explanation", ""))

        if not question_text or not correct_ans:
            continue   # Skip malformed questions silently

        questions_for_db.append({
            "id": q_id,
            "order": i + 1,
            "question_text": question_text,
            "format": fmt,
            "options_json": json.dumps(options) if options else None,
            "correct_answer": correct_ans,
            "marks_available": marks,
            "explanation": explanation
        })

        # Student view: no correct_answer, no explanation
        student_q = {
            "question_id": q_id,
            "question_number": i + 1,
            "format": fmt,
            "question_text": question_text,
            "marks_available": marks,
        }
        if options:
            student_q["options"] = options
        questions_for_student.append(student_q)

    if not questions_for_db:
        raise HTTPException(
            status_code=500,
            detail="No valid questions could be parsed from the generation response."
        )

    # -- Persist session and questions --
    try:
        with session_db_lock:
            with get_practice_db() as conn:
                conn.execute(
                    """
                    INSERT INTO practice_sessions
                      (session_id, student_id, course_code, topic, state,
                       question_count, duration_minutes, deadline_utc,
                       rag_exemplars_used, created_at)
                    VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id, request.student_id, request.course_code,
                        request.topic, len(questions_for_db),
                        request.session_duration_minutes,
                        deadline_utc.isoformat(),
                        len(exemplars),
                        now_utc.isoformat()
                    )
                )
                for q in questions_for_db:
                    conn.execute(
                        """
                        INSERT INTO session_questions
                          (id, session_id, question_order, question_text, question_format,
                           options_json, correct_answer, marks_available, explanation)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            q["id"], session_id, q["order"], q["question_text"],
                            q["format"], q["options_json"], q["correct_answer"],
                            q["marks_available"], q["explanation"]
                        )
                    )
                conn.commit()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save session to database: {e}"
        )

    print(
        f"[Session] Created session '{session_id}' for student '{request.student_id}' | "
        f"{len(questions_for_db)} questions | "
        f"Deadline: {deadline_utc.strftime('%H:%M UTC')}"
    )

    # -- Return session to student (no answers) --
    return {
        "session_id": session_id,
        "student_id": request.student_id,
        "course_code": request.course_code,
        "topic": request.topic,
        "question_count": len(questions_for_student),
        "duration_minutes": request.session_duration_minutes,
        "deadline_utc": deadline_utc.isoformat(),
        "rag_exemplars_used": len(exemplars),
        "instructions": (
            f"You have {request.session_duration_minutes} minutes to complete "
            f"this practice session. Answer all {len(questions_for_student)} questions "
            f"and submit via POST /submit-session/{session_id}."
        ),
        "questions": questions_for_student
    }


# =========================================================
# ENDPOINT 2: Submit answers and receive graded feedback
# =========================================================

@app.post("/submit-session/{session_id}", response_model=SessionResult, tags=["Practice"])
async def submit_session(session_id: str, request: SubmitSessionRequest):
    """
    Accepts a student's answers, grades them, and returns instant feedback.

    Grading logic:
      - MCQ and True/False: exact string match (case-insensitive)
      - Short Answer, Calculation, Essay: Gemini LLM grading with
        per-question mark and feedback

    The session state moves from 'active' to 'completed' after submission.
    Late submissions (after deadline) are accepted but flagged in the result.

    A Kafka mock event 'assessment.completed' is published with the result
    for ingestion by the Insight Engine.
    """
    # -- Load and validate the session --
    with get_practice_db() as conn:
        session = conn.execute(
            "SELECT * FROM practice_sessions WHERE session_id = ?",
            (session_id,)
        ).fetchone()

    if not session:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found."
        )
    if session["student_id"] != request.student_id:
        raise HTTPException(
            status_code=403,
            detail="Student ID does not match the session owner."
        )
    if session["state"] == "completed":
        raise HTTPException(
            status_code=409,
            detail="This session has already been submitted and graded."
        )

    # -- Check if submission is late --
    now_utc = datetime.now(timezone.utc)
    deadline = datetime.fromisoformat(session["deadline_utc"])
    # Ensure deadline is timezone-aware for comparison
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    is_late = now_utc > deadline

    if is_late:
        print(
            f"[Submit] Session '{session_id}': LATE submission by "
            f"'{request.student_id}'. Accepting but flagging."
        )

    # -- Load the session questions (with correct answers) --
    with get_practice_db() as conn:
        db_questions = conn.execute(
            """
            SELECT id, question_order, question_text, question_format,
                   options_json, correct_answer, marks_available, explanation
            FROM session_questions
            WHERE session_id = ?
            ORDER BY question_order
            """,
            (session_id,)
        ).fetchall()

    if not db_questions:
        raise HTTPException(
            status_code=500,
            detail="No questions found for this session. The session may be corrupted."
        )

    # -- Build a lookup from question_id to db row for O(1) access --
    question_map = {row["id"]: row for row in db_questions}

    # Build a lookup from question_id to student answer
    answer_map = {a.question_id: a.student_answer for a in request.answers}

    # -- Grade each question --
    selected_model = get_valid_model_name(request.google_api_key)
    feedback_list: List[QuestionFeedback] = []
    total_marks_awarded = 0.0
    total_marks_available = 0
    submission_time = now_utc

    for db_q in db_questions:
        q_id = db_q["id"]
        fmt = db_q["question_format"]
        marks_available = db_q["marks_available"]
        correct_answer = db_q["correct_answer"]
        student_answer = answer_map.get(q_id, "").strip()
        total_marks_available += marks_available

        if not student_answer:
            # No answer provided -- award 0 marks
            marks_awarded = 0.0
            feedback_text = "No answer was provided for this question."
            is_correct = False
        elif fmt in ("MCQ", "TRUE_FALSE"):
            # Exact match grading
            is_correct, score_fraction = grade_exact_match(student_answer, correct_answer)
            marks_awarded = marks_available * score_fraction
            feedback_text = (
                "Correct!" if is_correct
                else f"Incorrect. The correct answer is: {correct_answer}"
            )
        else:
            # LLM grading for open-ended questions
            marks_awarded, feedback_text = grade_with_llm(
                question_text=db_q["question_text"],
                student_answer=student_answer,
                correct_answer=correct_answer,
                question_format=fmt,
                marks_available=marks_available,
                api_key=request.google_api_key,
                model_name=selected_model
            )
            is_correct = marks_awarded >= (marks_available * 0.5)

        total_marks_awarded += marks_awarded

        feedback_list.append(QuestionFeedback(
            question_id=q_id,
            question_text=db_q["question_text"],
            question_format=fmt,
            student_answer=student_answer,
            correct_answer=correct_answer,
            marks_awarded=round(marks_awarded, 1),
            marks_available=marks_available,
            is_correct=is_correct,
            feedback=feedback_text,
            explanation=db_q["explanation"]
        ))

    # -- Compute overall statistics --
    percentage_score = (
        (total_marks_awarded / total_marks_available * 100)
        if total_marks_available > 0 else 0.0
    )

    # Time taken only meaningful for on-time submissions
    created_at = datetime.fromisoformat(session["created_at"])
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    time_taken_seconds = int((submission_time - created_at).total_seconds())

    # -- Generate overall feedback using Gemini --
    try:
        llm_for_feedback = ChatGoogleGenerativeAI(
            model=selected_model,
            api_key=request.google_api_key,
            temperature=0.3
        )
        overall_prompt = (
            f"A student scored {percentage_score:.1f}% ({total_marks_awarded:.1f}/"
            f"{total_marks_available}) on a practice exam for {session['course_code']} "
            f"covering '{session['topic']}'. "
            f"Write 2-3 sentences of constructive overall feedback: "
            f"acknowledge their performance, identify one strength if score > 50%, "
            f"and give one specific improvement suggestion."
        )
        overall_feedback_response = llm_for_feedback.invoke(overall_prompt)
        feedback_content = overall_feedback_response.content
        if isinstance(feedback_content, str):
            overall_feedback = feedback_content.strip()
        elif isinstance(feedback_content, list):
            parts: List[str] = []
            for chunk in feedback_content:
                if isinstance(chunk, str):
                    parts.append(chunk)
                elif isinstance(chunk, dict):
                    text_value = chunk.get("text")
                    if isinstance(text_value, str):
                        parts.append(text_value)
            overall_feedback = " ".join(parts).strip()
        else:
            overall_feedback = ""

        if not overall_feedback:
            raise ValueError("Model returned empty overall feedback content.")
    except Exception as e:
        print(f"[Grade WARNING] Overall feedback generation failed: {e}.")
        if percentage_score >= 70:
            overall_feedback = (
                f"Well done! You scored {percentage_score:.1f}% -- a strong result. "
                "Review any questions you missed and you will be well prepared."
            )
        elif percentage_score >= 50:
            overall_feedback = (
                f"You scored {percentage_score:.1f}% -- a passing performance. "
                "Focus on the questions you answered incorrectly to improve further."
            )
        else:
            overall_feedback = (
                f"You scored {percentage_score:.1f}% -- more revision is needed. "
                f"Review the explanations for each question and revisit the topic materials."
            )

    # -- Persist answers, update session state, save result --
    try:
        with session_db_lock:
            with get_practice_db() as conn:
                # Update each session question with the student's answer
                for q in request.answers:
                    conn.execute(
                        """
                        UPDATE session_questions
                        SET student_answer = ?, submitted_at = ?
                        WHERE id = ? AND session_id = ?
                        """,
                        (q.student_answer, submission_time.isoformat(), q.question_id, session_id)
                    )

                # Update session state to completed
                conn.execute(
                    "UPDATE practice_sessions SET state = 'completed' WHERE session_id = ?",
                    (session_id,)
                )

                # Insert the graded result record
                conn.execute(
                    """
                    INSERT OR REPLACE INTO practice_results
                      (session_id, student_id, course_code, topic,
                       total_marks_awarded, total_marks_available,
                       percentage_score, time_taken_seconds, late_submission,
                       overall_feedback, completed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id, request.student_id,
                        session["course_code"], session["topic"],
                        round(total_marks_awarded, 1), total_marks_available,
                        round(percentage_score, 1), time_taken_seconds,
                        int(is_late), overall_feedback,
                        submission_time.isoformat()
                    )
                )
                conn.commit()
    except Exception as e:
        # Grading is complete even if DB write fails -- return result to student
        print(f"[DB WARNING] Failed to persist session result: {e}.")

    # -- Publish Kafka mock event --
    print(
        f"[KAFKA MOCK] Published event 'assessment.completed' — "
        f"student: '{request.student_id}', course: '{session['course_code']}', "
        f"topic: '{session['topic']}', "
        f"score: {total_marks_awarded:.1f}/{total_marks_available} "
        f"({percentage_score:.1f}%), late: {is_late}"
    )

    print(
        f"[Submit] Session '{session_id}' completed. "
        f"Score: {total_marks_awarded:.1f}/{total_marks_available} "
        f"({percentage_score:.1f}%)"
    )

    return SessionResult(
        session_id=session_id,
        student_id=request.student_id,
        course_code=session["course_code"],
        topic=session["topic"],
        total_marks_awarded=round(total_marks_awarded, 1),
        total_marks_available=total_marks_available,
        percentage_score=round(percentage_score, 1),
        time_taken_seconds=time_taken_seconds,
        late_submission=is_late,
        question_feedback=feedback_list,
        overall_feedback=overall_feedback,
        submitted_at=submission_time.isoformat()
    )


# =========================================================
# ENDPOINT 3: Retrieve a session
# =========================================================

@app.get("/session/{session_id}", tags=["Practice"])
async def get_session(session_id: str, student_id: str = Query(...)):
    """
    Retrieves a session by ID.

    If the session is still active (not yet submitted), returns the questions
    without correct answers and the remaining time.

    If the session is completed, returns the full graded result.
    """
    with get_practice_db() as conn:
        session = conn.execute(
            "SELECT * FROM practice_sessions WHERE session_id = ?",
            (session_id,)
        ).fetchone()

    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    if session["student_id"] != student_id:
        raise HTTPException(status_code=403, detail="Access denied for this student ID.")

    if session["state"] == "active":
        # Return questions only (no answers)
        with get_practice_db() as conn:
            questions = conn.execute(
                """
                SELECT id, question_order, question_text, question_format,
                       options_json, marks_available
                FROM session_questions
                WHERE session_id = ?
                ORDER BY question_order
                """,
                (session_id,)
            ).fetchall()

        now_utc = datetime.now(timezone.utc)
        deadline = datetime.fromisoformat(session["deadline_utc"])
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        seconds_remaining = max(0, int((deadline - now_utc).total_seconds()))

        return {
            "session_id": session_id,
            "state": "active",
            "topic": session["topic"],
            "seconds_remaining": seconds_remaining,
            "questions": [
                {
                    "question_id":     q["id"],
                    "question_number": q["question_order"],
                    "format":          q["question_format"],
                    "question_text":   q["question_text"],
                    "options":         json.loads(q["options_json"]) if q["options_json"] else None,
                    "marks_available": q["marks_available"]
                }
                for q in questions
            ]
        }

    else:
        # Session completed -- return the graded result
        with get_practice_db() as conn:
            result = conn.execute(
                "SELECT * FROM practice_results WHERE session_id = ?",
                (session_id,)
            ).fetchone()

        if not result:
            raise HTTPException(
                status_code=500,
                detail="Session is marked completed but result record is missing."
            )

        return {
            "session_id": session_id,
            "state": "completed",
            "student_id": student_id,
            "course_code": session["course_code"],
            "topic": session["topic"],
            "total_marks_awarded": result["total_marks_awarded"],
            "total_marks_available": result["total_marks_available"],
            "percentage_score": result["percentage_score"],
            "time_taken_seconds": result["time_taken_seconds"],
            "late_submission": bool(result["late_submission"]),
            "overall_feedback": result["overall_feedback"],
            "completed_at": result["completed_at"]
        }


# =========================================================
# ENDPOINT 4: List sessions for a student
# =========================================================

@app.get("/sessions", tags=["Practice"])
async def list_sessions(
    student_id: str = Query(..., description="Student ID to list sessions for."),
    course_code: Optional[str] = Query(default=None, description="Filter by course code."),
    state: Optional[str] = Query(
        default=None,
        description="Filter by state: active, completed."
    ),
    limit: int = Query(default=10, ge=1, le=50),
    offset: int = Query(default=0, ge=0)
):
    """
    Lists practice sessions for a student, most recent first.
    Includes score summary for completed sessions.
    """
    try:
        conditions = ["ps.student_id = ?"]
        params: list = [student_id]

        if course_code:
            conditions.append("ps.course_code LIKE ?")
            params.append(f"%{course_code}%")
        if state:
            conditions.append("ps.state = ?")
            params.append(state.lower())

        where = "WHERE " + " AND ".join(conditions)
        params.extend([limit, offset])

        with get_practice_db() as conn:
            rows = conn.execute(
                f"""
                SELECT ps.session_id, ps.course_code, ps.topic, ps.state,
                       ps.question_count, ps.duration_minutes, ps.deadline_utc,
                       ps.rag_exemplars_used, ps.created_at,
                       pr.percentage_score, pr.total_marks_awarded,
                       pr.total_marks_available, pr.late_submission
                FROM practice_sessions ps
                LEFT JOIN practice_results pr ON ps.session_id = pr.session_id
                {where}
                ORDER BY ps.created_at DESC
                LIMIT ? OFFSET ?
                """,
                params
            ).fetchall()

        if not rows:
            return {"sessions": [], "message": "No sessions found."}

        return {
            "sessions": [
                {
                    "session_id":          row["session_id"],
                    "course_code":         row["course_code"],
                    "topic":               row["topic"],
                    "state":               row["state"],
                    "question_count":      row["question_count"],
                    "duration_minutes":    row["duration_minutes"],
                    "deadline_utc":        row["deadline_utc"],
                    "rag_exemplars_used":  row["rag_exemplars_used"],
                    "created_at":          row["created_at"],
                    "percentage_score":    row["percentage_score"],
                    "total_marks_awarded": row["total_marks_awarded"],
                    "total_marks_available": row["total_marks_available"],
                    "late_submission":     bool(row["late_submission"]) if row["late_submission"] is not None else None
                }
                for row in rows
            ],
            "total_returned": len(rows)
        }

    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database query error: {e}")


# =========================================================
# ENDPOINT 5: Health check
# =========================================================

@app.get("/health", tags=["System"])
async def health_check():
    """
    Reports service status, RAG index state, and session statistics.
    Use this first to confirm the service started correctly and to check
    whether the RAG index has been built.
    """
    global _faiss_index, _faiss_index_size

    import os

    try:
        with get_practice_db() as conn:
            total_sessions   = conn.execute("SELECT COUNT(*) FROM practice_sessions").fetchone()[0]
            active_sessions  = conn.execute(
                "SELECT COUNT(*) FROM practice_sessions WHERE state = 'active'"
            ).fetchone()[0]
            completed_sessions = conn.execute(
                "SELECT COUNT(*) FROM practice_sessions WHERE state = 'completed'"
            ).fetchone()[0]
            avg_score = conn.execute(
                "SELECT AVG(percentage_score) FROM practice_results"
            ).fetchone()[0]
    except Exception:
        total_sessions = active_sessions = completed_sessions = 0
        avg_score = None

    rag_status = "not_built"
    if _faiss_index is not None:
        rag_status = f"ready — {_faiss_index_size} questions indexed"
    elif os.path.exists(SAMPLE_QUESTIONS_DB):
        rag_status = "pending — will build on first request"
    else:
        rag_status = (
            "disabled — akadverse_questions.db not found. "
            "Run Sample Questions Generator (port 8009) first."
        )

    return {
        "status":               "ok",
        "version":              "1.0",
        "rag_index_status":     rag_status,
        "sample_questions_db":  os.path.exists(SAMPLE_QUESTIONS_DB),
        "total_sessions":       total_sessions,
        "active_sessions":      active_sessions,
        "completed_sessions":   completed_sessions,
        "average_score_pct":    round(avg_score, 1) if avg_score else None,
        "endpoints": {
            "POST /generate-practice":         "Generate practice questions and start a session.",
            "POST /submit-session/{id}":       "Submit answers and receive graded feedback.",
            "GET  /session/{id}":              "Retrieve a session (active or completed).",
            "GET  /sessions":                  "List sessions for a student.",
            "GET  /health":                    "This endpoint."
        }
    }


# =========================================================
# Run: uvicorn practice_questions_generator:app --host 127.0.0.1 --port 8010 --reload
# =========================================================