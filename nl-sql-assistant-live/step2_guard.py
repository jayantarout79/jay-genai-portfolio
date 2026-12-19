import re
import sqlite3
import time

import pandas as pd

import config


class Blocked(ValueError):
    pass


FORBIDDEN_WORDS = {
    "ATTACH", "DETACH", "PRAGMA", "INSERT", "UPDATE",
    "DELETE", "DROP", "ALTER", "CREATE", "REPLACE",
    "VACUUM"
}


def check_sql(sql):
    # Reject empty SQL.
    if not isinstance(sql, str) or not sql.strip():
        return False, "Blocked: SQL is empty."

    # Reject very long SQL.
    if len(sql) > config.MAX_SQL_CHARS:
        return False, "Blocked: SQL is too long."

    sql = sql.strip()
    outside_quotes = []
    quote = None
    i = 0

    # Examine SQL without reading words inside quotes.
    while i < len(sql):
        char = sql[i]

        if quote is not None:
            if char == quote:
                # Handle escaped quotes, such as 'It''s'.
                if (
                    quote != "]"
                    and i + 1 < len(sql)
                    and sql[i + 1] == quote
                ):
                    i += 2
                    continue

                quote = None

            i += 1
            continue

        # Recognize SQLite quoting styles.
        if char in ("'", '"', "`", "["):
            quote = "]" if char == "[" else char
            outside_quotes.append(" ")
            i += 1
            continue

        # Block SQL comments.
        if sql[i:i + 2] in ("--", "/*"):
            return False, "Blocked: SQL comments are not allowed."

        # Only allow a semicolon at the very end.
        if char == ";" and i != len(sql) - 1:
            return False, "Blocked: only one statement is allowed."

        outside_quotes.append(char)
        i += 1

    # Reject unclosed quotes.
    if quote is not None:
        return False, "Blocked: a quote is not closed."

    clean_sql = "".join(outside_quotes)

    # Find SQL words outside quotes.
    words = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", clean_sql.upper())

    # Reject forbidden SQL commands.
    for word in words:
        if word in FORBIDDEN_WORDS:
            return (
                False,
                f"Blocked: only SELECT is allowed ({word} found)."
            )

    # SQL must begin with SELECT or WITH.
    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        return False, "Blocked: only SELECT or WITH is allowed."

    return True, ""


def run_safe(con, sql) -> pd.DataFrame:
    # Validate SQL before execution.
    ok, reason = check_sql(sql)

    if not ok:
        raise Blocked(reason)

    sql = sql.strip()

    if sql.endswith(";"):
        sql = sql[:-1].rstrip()

    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        33  # SQLITE_RECURSIVE
    }

    blocked_reason = None
    timed_out = False

    # SQLite checks every database action before allowing it.
    def authorizer(action, arg1, arg2, database, source):
        nonlocal blocked_reason

        # Block direct access to real student names.
        if (
            action == sqlite3.SQLITE_READ
            and (database or "").lower() == "main"
            and (arg1 or "").lower() == "students"
            and (arg2 or "").lower() in config.PII_COLUMNS
        ):
            blocked_reason = "Blocked: student names are private."
            return sqlite3.SQLITE_DENY

        # Block functions that can access files or load extensions.
        if action == sqlite3.SQLITE_FUNCTION:
            function_name = (arg2 or "").lower()

            if function_name in {
                "load_extension", "readfile", "writefile"
            }:
                blocked_reason = "Blocked: unsafe SQL function."
                return sqlite3.SQLITE_DENY

        # Allow only approved read operations.
        if action in allowed_actions:
            return sqlite3.SQLITE_OK

        blocked_reason = "Blocked: unsafe database operation."
        return sqlite3.SQLITE_DENY

    # Start the query timer.
    start_time = time.monotonic()

    def progress_handler():
        nonlocal timed_out

        if time.monotonic() - start_time >= config.TIMEOUT:
            timed_out = True
            return 1

        return 0

    try:
        # Activate database protection.
        con.set_authorizer(authorizer)

        # Check the timeout every 1,000 SQLite instructions.
        con.set_progress_handler(progress_handler, 1000)

        # Limit the maximum number of returned rows.
        limited_sql = (
            f"SELECT * FROM (\n{sql}\n) "
            f"LIMIT {config.MAX_ROWS}"
        )

        # Execute the protected query.
        cursor = con.execute(limited_sql)

        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchall()

        return pd.DataFrame(rows, columns=columns)

    except sqlite3.Error as error:
        # Convert timeout errors into friendly messages.
        if timed_out:
            raise Blocked(
                "Blocked: the query took too long."
            ) from error

        # Convert denied actions into friendly messages.
        if blocked_reason:
            raise Blocked(blocked_reason) from error

        # Let normal SQL errors pass through.
        raise

    finally:
        # Remove temporary execution restrictions.
        con.set_progress_handler(None, 0)
        con.set_authorizer(None)


def scrub(text, names):
    # Remove real student names from text, ignoring case.
    if text is None:
        return ""

    text = str(text)

    # Remove longer names first.
    for name in sorted(
        {name for name in names if name},
        key=len,
        reverse=True
    ):
        text = re.sub(
            re.escape(name),
            "[hidden]",
            text,
            flags=re.IGNORECASE
        )

    return text