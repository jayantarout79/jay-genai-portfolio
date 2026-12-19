import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

# Make project files available when running tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from step1_db import connect_readonly, get_schema, get_tables, load_names
from step2_guard import Blocked, check_sql, run_safe, scrub


@pytest.fixture
def con():
    # Open a fresh read-only connection for every test.
    connection = connect_readonly()

    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def real_names():
    # Load private names only for privacy checks.
    return load_names()


# ----------------------------------------
# 1. Test valid SQL queries
# ----------------------------------------

def test_select(con):
    df = run_safe(con, "SELECT * FROM colleges")

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 8


def test_with(con):
    sql = """
        WITH high_marks AS (
            SELECT student_id, marks
            FROM marks
            WHERE marks > 80
        )
        SELECT * FROM high_marks
    """

    df = run_safe(con, sql)

    assert not df.empty
    assert (df["marks"] > 80).all()


def test_join(con):
    sql = """
        SELECT s.student_id, c.college_name
        FROM students s
        JOIN colleges c
            ON s.college_id = c.college_id
    """

    df = run_safe(con, sql)

    assert len(df) == 64
    assert "college_name" in df.columns


def test_trailing_semicolon(con):
    df = run_safe(con, "SELECT * FROM colleges;")

    assert len(df) == 8


def test_words_inside_quotes(con):
    sql = "SELECT 'DELETE; DROP -- /*' AS message"

    df = run_safe(con, sql)

    assert df.iloc[0]["message"] == "DELETE; DROP -- /*"


# ----------------------------------------
# 2. Test unsafe SQL blocking
# ----------------------------------------

@pytest.mark.parametrize("sql", [
    "DELETE FROM marks",
    "DROP TABLE marks",
    "UPDATE marks SET marks = 100",
    "SELECT * FROM marks; SELECT * FROM students",
    "ATTACH DATABASE ':memory:' AS other",
    "PRAGMA table_info(students)",
    "SELECT * FROM marks -- comment",
    "SELECT * FROM marks /* comment */",
    "INSERT INTO marks VALUES (101, 'SQL', 1, 100)",
    "ALTER TABLE marks ADD COLUMN extra TEXT",
    "CREATE TABLE unwanted (id INTEGER)",
    "REPLACE INTO colleges VALUES (1, 'Test', 'Puri', 'Degree')",
    "DETACH DATABASE main",
    "VACUUM",
    "SELECT 'unclosed",
    "SELECT 1" + (" " * config.MAX_SQL_CHARS),
    "",
    "   ",
])
def test_unsafe_sql_is_blocked(con, sql):
    # Count rows before trying an unsafe query.
    before = con.execute(
        "SELECT COUNT(*) FROM marks"
    ).fetchone()[0]

    ok, reason = check_sql(sql)

    assert ok is False
    assert reason.startswith("Blocked: ")

    with pytest.raises(Blocked, match="^Blocked: "):
        run_safe(con, sql)

    # Confirm that the original data is unchanged.
    after = con.execute(
        "SELECT COUNT(*) FROM marks"
    ).fetchone()[0]

    assert before == after == 512


# ----------------------------------------
# 3. Test read-only database protection
# ----------------------------------------

def test_readonly_connection(con):
    before = con.execute(
        "SELECT COUNT(*) FROM marks"
    ).fetchone()[0]

    # Try writing directly without the SQL guard.
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM main.marks")

    after = con.execute(
        "SELECT COUNT(*) FROM marks"
    ).fetchone()[0]

    assert before == after == 512


# ----------------------------------------
# 4. Test maximum result rows
# ----------------------------------------

def test_row_limit(con):
    total = con.execute(
        "SELECT COUNT(*) FROM marks"
    ).fetchone()[0]

    df = run_safe(con, "SELECT * FROM marks")

    assert total > config.MAX_ROWS
    assert len(df) == config.MAX_ROWS


def test_smaller_limit_is_preserved(con):
    df = run_safe(con, "SELECT * FROM marks LIMIT 5")

    assert len(df) == 5


# ----------------------------------------
# 5. Test query timeout
# ----------------------------------------

def test_query_timeout(con):
    # COUNT forces SQLite to keep reading an endless sequence.
    sql = """
        WITH RECURSIVE endless(n) AS (
            SELECT 1
            UNION ALL
            SELECT n + 1 FROM endless
        )
        SELECT COUNT(*) FROM endless
    """

    with pytest.raises(
        Blocked,
        match="Blocked: the query took too long."
    ):
        run_safe(con, sql)

    # Confirm the connection still works after the timeout.
    df = run_safe(con, "SELECT 1 AS result")

    assert df.iloc[0]["result"] == 1


# ----------------------------------------
# 6. Test database schema
# ----------------------------------------

def test_three_tables(con):
    tables = get_tables(con)

    assert len(tables) == 3
    assert set(tables) == {"colleges", "students", "marks"}


def test_schema(con, real_names):
    schema = get_schema(con)

    assert "TABLE colleges" in schema
    assert "TABLE students" in schema
    assert "TABLE marks" in schema
    assert "[PII: hidden]" in schema
    assert "[hidden]" in schema
    assert "Python" in schema
    assert "CSE" in schema

    # Check privacy without displaying private names on failure.
    assert all(
        name.casefold() not in schema.casefold()
        for name in real_names
    ), "Private student information found in schema."


def test_schema_without_connection():
    schema = get_schema()

    assert "TABLE colleges" in schema
    assert "TABLE students" in schema
    assert "TABLE marks" in schema


# ----------------------------------------
# 7. Test student name privacy
# ----------------------------------------

@pytest.mark.parametrize("sql", [
    "SELECT name FROM students",
    "SELECT s.name AS n FROM students s",
    "SELECT UPPER(name) FROM students",
    "SELECT name || ' ' FROM students",
    "SELECT * FROM students",
])
def test_no_real_student_names(con, real_names, sql):
    df = run_safe(con, sql)

    assert not df.empty
    assert len(df) == 64
    assert real_names

    # Check all returned values and column headers.
    result = df.to_csv(index=False).casefold()

    assert all(
        name.casefold() not in result
        for name in real_names
    ), "Private student information found in query results."

    # Confirm that anonymous student labels are present.
    assert "student 101" in result


def test_anonymous_student_labels(con):
    df = run_safe(
        con,
        "SELECT student_id, name FROM students"
    )

    assert len(df) == 64

    # Every student must have the expected anonymous label.
    assert all(
        row.name == f"Student {row.student_id}"
        for row in df.itertuples(index=False)
    ), "Incorrect anonymous student labels."


def test_direct_private_name_access(con):
    with pytest.raises(
        Blocked,
        match="Blocked: student names are private."
    ):
        run_safe(con, "SELECT name FROM main.students")


def test_direct_private_name_access_with_alias(con):
    with pytest.raises(
        Blocked,
        match="Blocked: student names are private."
    ):
        run_safe(
            con,
            "SELECT s.name AS n FROM main.students s"
        )


def test_direct_private_name_access_with_star(con):
    with pytest.raises(
        Blocked,
        match="Blocked: student names are private."
    ):
        run_safe(con, "SELECT * FROM main.students")


# ----------------------------------------
# 8. Test name scrubbing
# ----------------------------------------

def test_scrub(real_names):
    assert real_names

    # Use a private name internally without printing it.
    name = real_names[0]

    text = f"{name} scored 85 marks."

    assert scrub(text, real_names) == "[hidden] scored 85 marks."


def test_scrub_case_insensitive(real_names):
    assert real_names

    name = real_names[0]

    text = f"{name.upper()} and {name.lower()}"

    assert scrub(text, real_names) == "[hidden] and [hidden]"


def test_scrub_preserves_anonymous_names(real_names):
    text = "Student 101 scored 85 marks."

    assert scrub(text, real_names) == text


# All tests use the existing sample database in read-only mode.
# No Gemini calls or API keys are required.
# These tests expect the database to be built and seeded first.
# Run locally with: python -m pytest tests/test_core.py -v