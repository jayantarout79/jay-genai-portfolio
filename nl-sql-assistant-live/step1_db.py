import sqlite3

import config


def _open_readonly():
    # Open the database without allowing any file changes.
    return sqlite3.connect(
        f"{config.DB_PATH.resolve().as_uri()}?mode=ro",
        uri=True
    )


def _quote_identifier(name):
    # Safely quote table and column names.
    return '"' + name.replace('"', '""') + '"'


def connect_readonly():
    # Create a temporary view that hides real student names.
    con = _open_readonly()

    try:
        con.execute("""
            CREATE TEMP VIEW students AS
            SELECT
                student_id,
                'Student ' || student_id AS name,
                gender,
                college_id,
                branch,
                year
            FROM main.students
        """)

        # Block database changes and new temporary objects.
        con.execute("PRAGMA query_only = ON;")

        return con

    except Exception:
        con.close()
        raise


def load_names() -> list[str]:
    # Load real names only for removing them from text.
    # Never display these names or send them to Gemini.
    con = _open_readonly()

    try:
        rows = con.execute("""
            SELECT DISTINCT name
            FROM main.students
            WHERE name IS NOT NULL
        """).fetchall()

        return [row[0] for row in rows if row[0]]

    finally:
        con.close()


def get_tables(con):
    # Get table names from the original database.
    rows = con.execute("""
        SELECT name
        FROM main.sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
        ORDER BY name
    """).fetchall()

    tables = {}

    # Get column names and data types for each table.
    for (table,) in rows:
        safe_table = _quote_identifier(table)

        columns = con.execute(
            f"PRAGMA main.table_info({safe_table})"
        ).fetchall()

        tables[table] = [
            (column[1], column[2])
            for column in columns
        ]

    return tables


def get_schema(con=None) -> str:
    # Open a connection only if one was not provided.
    own_connection = con is None

    if own_connection:
        con = connect_readonly()

    try:
        tables = get_tables(con)
        lines = []

        for table, columns in tables.items():
            safe_table = _quote_identifier(table)

            lines.append(f"TABLE {table}")

            # Describe each column and mark private columns.
            for column, data_type in columns:
                pii_label = (
                    " [PII: hidden]"
                    if column.lower() in config.PII_COLUMNS
                    else ""
                )

                lines.append(
                    f"  {column}: {data_type}{pii_label}"
                )

            # Replace private values before reading sample rows.
            select_columns = []

            for column, _ in columns:
                safe_column = _quote_identifier(column)

                if column.lower() in config.PII_COLUMNS:
                    select_columns.append(
                        f"'[hidden]' AS {safe_column}"
                    )
                else:
                    select_columns.append(safe_column)

            select_list = ", ".join(select_columns)

            # Get a few safe sample rows.
            sample_rows = con.execute(
                f"SELECT {select_list} "
                f"FROM {safe_table} LIMIT ?",
                (config.SAMPLE_ROWS_IN_PROMPT,)
            ).fetchall()

            lines.append("  Sample rows:")

            for row in sample_rows:
                lines.append(f"    {tuple(row)}")

            # List possible values for small TEXT categories.
            for column, data_type in columns:
                if column.lower() in config.PII_COLUMNS:
                    continue

                if data_type.upper() != "TEXT":
                    continue

                safe_column = _quote_identifier(column)

                values = con.execute(f"""
                    SELECT DISTINCT {safe_column}
                    FROM {safe_table}
                    WHERE {safe_column} IS NOT NULL
                    ORDER BY {safe_column}
                    LIMIT 13
                """).fetchall()

                if 0 < len(values) <= 12:
                    value_list = ", ".join(
                        repr(row[0]) for row in values
                    )

                    lines.append(
                        f"  Allowed values for {column}: {value_list}"
                    )

            lines.append("")

        return "\n".join(lines).strip()

    finally:
        if own_connection:
            con.close()


# Important: the temporary view hides names in normal queries.
# It does not block direct access to main.students.
# step2_guard.py must enforce this restriction before execution.