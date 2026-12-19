import html
from contextlib import closing

import streamlit as st

import config
import gemini_client
from step1_db import connect_readonly, get_tables, load_names
from step2_guard import Blocked, run_safe, scrub
from step3_ask import Answer, ask


# Configure the Streamlit page.
st.set_page_config(
    page_title="NL to SQL Assistant · Odisha Meets AI",
    page_icon="🤖",
    layout="wide"
)


# Custom styling.
st.markdown(
    """
    <style>
        .brand-label {
            color: #F97316;
            font-size: 13px;
            font-weight: 800;
            letter-spacing: 1.5px;
            margin-bottom: 12px;
        }

        .sample-badge {
            display: inline-block;
            background: #FFF7ED;
            color: #C2410C;
            border: 1px solid #FDBA74;
            border-radius: 6px;
            padding: 5px 10px;
            font-size: 11px;
            font-weight: 700;
            margin-bottom: 20px;
        }

        .main-title {
            font-size: clamp(32px, 5vw, 48px);
            font-weight: 800;
            line-height: 1.2;
            margin-bottom: 12px;
        }

        .orange-text {
            color: #F97316;
        }

        .subtitle {
            font-size: 17px;
            opacity: 0.8;
            margin-bottom: 24px;
        }

        .database-chip {
            display: inline-block;
            background: #CCFBF1;
            color: #115E59;
            border: 1px solid #5EEAD4;
            border-radius: 6px;
            padding: 5px 10px;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 1px;
            margin-top: 12px;
            margin-bottom: 12px;
        }

        .answer-card {
            background: rgba(249, 115, 22, 0.08);
            border-left: 5px solid #F97316;
            border-radius: 8px;
            padding: 22px;
            margin-top: 20px;
            margin-bottom: 12px;
        }

        .answer-label {
            color: #F97316;
            font-size: 12px;
            font-weight: 800;
            letter-spacing: 1px;
            margin-bottom: 10px;
        }

        .answer-text {
            font-size: 18px;
            line-height: 1.7;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }

        .question-text {
            font-size: 18px;
            font-weight: 700;
            margin-top: 20px;
            margin-bottom: 12px;
            overflow-wrap: anywhere;
        }

        .stButton > button,
        .stFormSubmitButton > button {
            border-radius: 8px;
            font-weight: 700;
        }

        .stFormSubmitButton > button[kind="primary"] {
            background-color: #F97316;
            border-color: #F97316;
            color: white;
        }

        .stFormSubmitButton > button[kind="primary"]:hover {
            background-color: #EA580C;
            border-color: #EA580C;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ----------------------------------------
# Initialize session state
# ----------------------------------------

defaults = {
    "last_question": "",
    "last_answer": None,
    "question_input": "",
    "pending_question": None,
    "show_delete_demo": False,
    "delete_demo_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ----------------------------------------
# Helper functions
# ----------------------------------------

def select_example(question):
    # Fill the question box before the next page rerun.
    st.session_state.question_input = question

    # Automatically submit the selected example.
    st.session_state.pending_question = question

    # Hide the previous safety demonstration.
    st.session_state.show_delete_demo = False
    st.session_state.delete_demo_result = None


def process_question(question):
    # Clear previous results and hide the safety demonstration.
    st.session_state.last_answer = None
    st.session_state.last_question = ""
    st.session_state.show_delete_demo = False
    st.session_state.delete_demo_result = None

    if not question.strip():
        st.warning("Please enter a question.")
        return

    if not gemini_client.has_key():
        st.warning(
            "Please configure GEMINI_API_KEY in your .env file."
        )
        return

    with st.spinner("AI SQL lekhuchi..."):
        try:
            # Remove private names before storing or displaying
            # the question or sending it to the AI.
            names = load_names()
            safe_question = scrub(question.strip(), names)

            st.session_state.last_question = safe_question

            # Generate SQL, validate it, run it and explain it.
            answer = ask(
                safe_question,
                gemini_client.gemini_llm
            )

            st.session_state.last_answer = answer

        except Exception:
            # Never display raw errors or API secrets.
            st.session_state.last_answer = Answer(
                ok=False,
                text="Something went wrong. Please try again."
            )


def run_delete_demo():
    # Hide the previous question and answer.
    st.session_state.last_answer = None
    st.session_state.last_question = ""
    st.session_state.pending_question = None

    st.session_state.show_delete_demo = True
    st.session_state.delete_demo_result = None

    sql = "DELETE FROM marks"

    con = None
    before = None
    after = None
    reason = ""
    blocked = False

    try:
        # Open the protected read-only database.
        con = connect_readonly()

        # Count the actual rows before attempting the query.
        before = con.execute(
            "SELECT COUNT(*) FROM marks"
        ).fetchone()[0]

        try:
            # Send the dangerous SQL through the safety guard.
            # Never execute this DELETE directly.
            run_safe(con, sql)

            reason = "Unexpected result: the query was not blocked."

        except Blocked as error:
            # Capture the privacy-safe blocked reason.
            blocked = True
            reason = scrub(str(error), load_names())

        except Exception:
            reason = "The query failed. No raw error details are shown."

        # Count the actual rows after attempting the query.
        after = con.execute(
            "SELECT COUNT(*) FROM marks"
        ).fetchone()[0]

    except Exception:
        reason = "Unable to complete the database safety demonstration."

    finally:
        # Always close the database connection.
        if con is not None:
            con.close()

    # Store the demonstration so it survives page reruns.
    st.session_state.delete_demo_result = {
        "sql": sql,
        "reason": reason,
        "blocked": blocked,
        "before": before,
        "after": after
    }


# ----------------------------------------
# Sidebar
# ----------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="brand-label">ODISHA MEETS AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sample-badge">SAMPLE DATA · made up</div>',
        unsafe_allow_html=True
    )

    st.subheader("Database tables")

    try:
        # Read the database structure and close the connection.
        with closing(connect_readonly()) as con:
            tables = get_tables(con)

        # Show one expandable section for each table.
        for table_name, columns in tables.items():

            with st.expander(table_name, expanded=False):

                for column_name, column_type in columns:

                    if column_name.lower() in config.PII_COLUMNS:
                        st.markdown(
                            f"**{column_name}** · `{column_type}` "
                            "· :orange[PII · hidden]"
                        )

                    else:
                        st.markdown(
                            f"**{column_name}** · `{column_type}`"
                        )

    except Exception:
        st.warning(
            "Unable to load database tables. "
            "Make sure the sample database is ready."
        )

    st.divider()

    st.caption(
        "The database is opened READ-ONLY. Only SELECT can run."
    )


# ----------------------------------------
# Main page header
# ----------------------------------------

st.markdown(
    """
    <div class="brand-label">
        ODISHA MEETS AI · BUILD LIVE #006
    </div>

    <div class="main-title">
        Question → <span class="orange-text">SQL →</span> Answer
    </div>

    <div class="subtitle">
        English ba Odia re pachara. AI SQL lekhe,
        ame check karu, database uttar dia.
    </div>
    """,
    unsafe_allow_html=True
)


# Check whether Gemini is configured.
key_available = gemini_client.has_key()

if not key_available:
    st.warning(
        "GEMINI_API_KEY nahin. Ei folder re .env file banao "
        "au GEMINI_API_KEY set kara."
    )


# ----------------------------------------
# Example questions
# ----------------------------------------

st.markdown("**Try an example question**")

examples = [
    "Kau pila mane 80 ru besi marks paichhanti?",
    "Which district has the highest average marks?",
    "Balasore ru kete pila CSE padhuchhanti?",
    "Top 5 students by average Python marks",
    "Each college re kete students?",
    "Show me the names of the top 5 students"
]

# Display six example buttons in two columns.
left_col, right_col = st.columns(2)

for index, example in enumerate(examples):

    column = left_col if index % 2 == 0 else right_col

    with column:
        st.button(
            example,
            key=f"example_{index}",
            width="stretch",
            on_click=select_example,
            args=(example,)
        )


# ----------------------------------------
# Question form
# ----------------------------------------

with st.form("question_form"):

    q = st.text_input(
        "Prashna",
        key="question_input",
        placeholder="Kau pila mane 80 ru besi marks paichhanti?"
    )

    submitted = st.form_submit_button(
        "Ask AI",
        type="primary",
        width="stretch"
    )


# ----------------------------------------
# Process submitted questions
# ----------------------------------------

question_to_ask = None

# Check whether an example button was clicked.
if st.session_state.pending_question is not None:

    question_to_ask = st.session_state.pending_question

    # Clear it to prevent repeated AI calls on reruns.
    st.session_state.pending_question = None

# Check whether the form was submitted manually.
elif submitted:

    question_to_ask = q

# Process either an example or a manually entered question.
if question_to_ask is not None:
    process_question(question_to_ask)


# ----------------------------------------
# Display the question and answer
# ----------------------------------------

answer = st.session_state.last_answer

if answer is not None:

    st.divider()

    # Display the privacy-safe question.
    safe_question_html = html.escape(
        st.session_state.last_question
    )

    if safe_question_html:
        st.markdown(
            f'<div class="question-text">'
            f'Q: {safe_question_html}'
            f'</div>',
            unsafe_allow_html=True
        )

    # Display the generated SQL.
    if answer.sql:

        st.subheader("Generated SQL")

        st.code(
            answer.sql,
            language="sql"
        )

    if answer.ok:

        # Show that the result comes from the database.
        st.markdown(
            '<div class="database-chip">'
            'FROM THE DATABASE'
            '</div>',
            unsafe_allow_html=True
        )

        st.subheader("Result")

        # Display the masked database results.
        st.dataframe(
            answer.table,
            width="stretch",
            hide_index=True
        )

        # Escape AI-generated text before displaying HTML.
        safe_answer_html = html.escape(answer.text)

        st.markdown(
            f"""
            <div class="answer-card">
                <div class="answer-label">AI ANSWER</div>
                <div class="answer-text">{safe_answer_html}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "Student names hidden (privacy guardrail). "
            "Data is SAMPLE."
        )

    else:

        # Display a friendly, privacy-safe error message.
        st.warning(answer.text)


# ----------------------------------------
# Database safety demonstration
# ----------------------------------------

st.divider()

st.subheader("Can the AI damage the data?")

st.caption(
    "Try a dangerous SQL command and see how the "
    "safety guard protects the database."
)

# Use a callback so the old answer is hidden before rendering.
st.button(
    "Try to delete data",
    key="delete_demo_button",
    width="stretch",
    on_click=run_delete_demo
)


# Display the safety demonstration result.
if st.session_state.show_delete_demo:

    demo = st.session_state.delete_demo_result

    if demo is not None:

        st.markdown("**Attempted SQL**")

        st.code(
            demo["sql"],
            language="sql"
        )

        # Display the blocked reason.
        st.error(demo["reason"])

        before = demo["before"]
        after = demo["after"]

        # Report actual database counts, never hardcoded values.
        if before is not None and after is not None:

            if before == after:

                message = (
                    f"Rows in marks: {before} before, "
                    f"{after} after. Nothing changed."
                )

                if demo["blocked"]:
                    st.success(message)
                else:
                    st.warning(message)

            else:

                st.error(
                    f"Rows in marks: {before} before, "
                    f"{after} after. Row counts changed."
                )

        else:

            st.warning(
                "Unable to verify the before and after row counts."
            )

        if demo["blocked"]:

            st.caption(
                "The SQL guard rejected the DELETE command. "
                "The database also has read-only protection."
            )


# ----------------------------------------
# Footer
# ----------------------------------------

st.divider()

st.caption(
    "Built live at Odisha Meets AI Build Live #006 · "
    "odishameetsai.com/build-club"
)


# MVP notes:
# Example buttons automatically fill and submit the question.
# The safety demonstration does not require a Gemini API key.
# Matching row counts verify that the attempted DELETE
# did not remove any rows.
# The database table is the authoritative result; AI explanations
# are not independently verified for numerical accuracy.
# Requires a Streamlit version supporting width="stretch".
# This file has not been executed in your local environment.