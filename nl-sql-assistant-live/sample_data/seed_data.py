import csv
import random
import sqlite3
from pathlib import Path


random.seed(6)

colleges = [
    (1, "Sample Engineering College A", "Khordha", "Engineering"),
    (2, "Sample Engineering College B", "Cuttack", "Engineering"),
    (3, "Sample Engineering College C", "Balasore", "Engineering"),
    (4, "Sample Engineering College D", "Ganjam", "Engineering"),
    (5, "Sample Degree College E", "Sambalpur", "Degree"),
    (6, "Sample Degree College F", "Mayurbhanj", "Degree"),
    (7, "Sample Degree College G", "Koraput", "Degree"),
    (8, "Sample Degree College H", "Puri", "Degree"),
]
first = ["Aditya","Ankita","Bikash","Chinmayee","Debasish","Elina","Gyanaranjan","Ipsita","Jagannath","Lipsa",
         "Manas","Nibedita","Omkar","Pragyan","Rashmi","Sagar","Smruti","Subham","Tapaswini","Umakanta",
         "Bhagyashree","Satyajit","Sonali","Prasant","Monalisa","Abhishek","Swagatika","Rakesh","Priyanka","Soumya"]
last = ["Behera","Mohanty","Sahoo","Nayak","Das","Pradhan","Rout","Panda","Swain","Mishra","Jena","Patra","Sethi","Barik"]
eng_branches = ["CSE","IT","ECE","Mechanical","Civil"]
deg_branches = ["BSc Physics","BCom","BA Economics","BSc Maths"]
subjects_eng = ["Python","SQL","Maths","English"]
subjects_deg = ["Python","Statistics","English","Maths"]

students, marks = [], []
sid = 101
for cid, _, district, ctype in colleges:
    for _ in range(8):
        name = f"{random.choice(first)} {random.choice(last)}"
        gender = "F" if name.split()[0] in {"Ankita","Chinmayee","Elina","Ipsita","Lipsa","Nibedita","Rashmi","Smruti","Tapaswini","Bhagyashree","Sonali","Monalisa","Swagatika","Priyanka"} else "M"
        branch = random.choice(eng_branches if ctype == "Engineering" else deg_branches)
        year = random.choice([1, 2, 3, 4] if ctype == "Engineering" else [1, 2, 3])
        students.append((sid, name, gender, cid, branch, year))
        base = random.randint(45, 88)
        for subj in (subjects_eng if ctype == "Engineering" else subjects_deg):
            for sem in (1, 2):
                m = max(20, min(99, base + random.randint(-15, 12)))
                marks.append((sid, subj, sem, m))
        sid += 1


def main():
    # Locate the existing database beside this script.
    folder = Path(__file__).resolve().parent
    db_path = folder / "SAMPLE_odisha_students.db"

    # Never create a new database from this script.
    if not db_path.is_file():
        raise SystemExit("Database not found. Run build_sample_db.py first.")

    tables = ("colleges", "students", "marks")
    exports = {}

    # Open the existing database in read-write mode.
    conn = sqlite3.connect(
        db_path.as_uri() + "?mode=rw",
        uri=True
    )

    try:
        # Enable foreign key enforcement.
        conn.execute("PRAGMA foreign_keys = ON;")

        # Start a transaction before checking and inserting data.
        conn.execute("BEGIN IMMEDIATE;")

        # Stop if any table already contains data.
        for table in tables:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            if count > 0:
                raise SystemExit(
                    f"Table '{table}' already contains data. "
                    "Stopped without modifying the database."
                )

        # Insert colleges first.
        conn.executemany(
            """
            INSERT INTO colleges
            (college_id, college_name, district, college_type)
            VALUES (?, ?, ?, ?)
            """,
            colleges
        )

        # Insert students second.
        conn.executemany(
            """
            INSERT INTO students
            (student_id, name, gender, college_id, branch, year)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            students
        )

        # Insert marks last.
        conn.executemany(
            """
            INSERT INTO marks
            (student_id, subject, semester, marks)
            VALUES (?, ?, ?, ?)
            """,
            marks
        )

        # Save all inserts together.
        conn.commit()

        # Collect column headers and rows for CSV export.
        for table in tables:
            cursor = conn.execute(f"SELECT * FROM {table}")
            headers = [column[0] for column in cursor.description]
            rows = cursor.fetchall()

            exports[table] = (headers, rows)

    except BaseException:
        conn.rollback()
        raise

    finally:
        conn.close()

    # Export each table after closing the database.
    # These CSV files contain fictional source data, including
    # private student names. Do not expose them through the app.
    for table, (headers, rows) in exports.items():
        csv_path = folder / f"SAMPLE_{table}.csv"

        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(rows)

    # Print only the actual database row counts.
    for table, (_, rows) in exports.items():
        print(f"{table}: {len(rows)}")


if __name__ == "__main__":
    main()