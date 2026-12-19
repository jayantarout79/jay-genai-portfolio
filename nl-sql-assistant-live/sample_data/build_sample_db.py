import sqlite3
from pathlib import Path


def main():
    # Set the database path next to this Python script.
    db_path = Path(__file__).resolve().parent / "SAMPLE_odisha_students.db"

    # Stop if the database already exists.
    if db_path.exists():
        print(f"Database already exists: {db_path}")
        print("Stopped. No changes were made.")
        return

    # Create the SQLite database.
    conn = sqlite3.connect(db_path)

    try:
        # Enable foreign key enforcement.
        conn.execute("PRAGMA foreign_keys = ON;")

        # Create the three tables.
        conn.executescript("""
            CREATE TABLE colleges (
                college_id INTEGER PRIMARY KEY,
                college_name TEXT,
                district TEXT,
                college_type TEXT
            );

            CREATE TABLE students (
                student_id INTEGER PRIMARY KEY,
                name TEXT,
                gender TEXT,
                college_id INTEGER REFERENCES colleges(college_id),
                branch TEXT,
                year INTEGER
            );

            CREATE TABLE marks (
                student_id INTEGER REFERENCES students(student_id),
                subject TEXT,
                semester INTEGER,
                marks INTEGER
            );
        """)

        # Save the changes.
        conn.commit()

        # Retrieve the table names.
        tables = conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name;
        """).fetchall()

    finally:
        # Close the database connection.
        conn.close()

    # Print the database creation status.
    print("Database created successfully!")
    print(f"Database path: {db_path}")

    print("\nTables created:")
    for table in tables:
        print(f" - {table[0]}")

    print("\nAll tables are empty. No data inserted.")


if __name__ == "__main__":
    main()