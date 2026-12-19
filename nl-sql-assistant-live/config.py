from pathlib import Path

CHAT_MODEL = "gemini-3.5-flash-lite"

DB_PATH = Path(__file__).parent / "sample_data" / "SAMPLE_odisha_students.db"

MAX_ROWS = 200
MAX_SQL_CHARS = 1000
SAMPLE_ROWS_IN_PROMPT = 3
MAX_RESULT_ROWS_IN_PROMPT = 30
TIMEOUT = 3

PII_COLUMNS = {"name"}