
import streamlit as st
import requests
import pandas as pd

import os

try:
    API_URL = st.secrets["API_URL"]
except (KeyError, FileNotFoundError):
    API_URL = os.getenv(
        "API_URL",
        "http://127.0.0.1:8000"
    )

API_URL = API_URL.rstrip("/")

st.set_page_config(
    page_title="Student Attendance AI",
    page_icon="🎓",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "api_status" not in st.session_state:
    st.session_state.api_status = None


# Sidebar
with st.sidebar:
    st.title("🎓 Student Assistant")
    st.write("AI-powered attendance management system")

    st.divider()

    st.subheader("Connection Status")

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        if response.status_code == 200:
            st.success("Backend Connected")
        else:
            st.error("Backend Error")

    except requests.exceptions.RequestException:
        st.error("Backend Disconnected")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by Groq, LangChain and LangGraph")


# Main heading
st.title("🎓 Student Attendance Chatbot")

st.write(
    "Ask questions about student records, attendance, "
    "gender, student IDs and attendance percentages."
)

# Dashboard
try:
    df = pd.read_csv("StudentsDataSet.csv")

    total_students = len(df)

    average_attendance = df[
        "Attendence Percentage"
    ].mean()

    debarred_students = (
        df["Is Debarred"]
        .astype(str)
        .str.lower()
        .isin(["yes", "true", "1"])
        .sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Students",
        total_students
    )

    col2.metric(
        "Average Attendance",
        f"{average_attendance:.2f}%"
    )

    col3.metric(
        "Debarred Students",
        int(debarred_students)
    )

except FileNotFoundError:
    st.warning(
        "StudentsDataSet.csv was not found in the frontend folder."
    )

except Exception as e:
    st.warning(f"Could not load dashboard data: {e}")


st.divider()

# Example questions
with st.expander("💡 Try asking these questions"):
    st.markdown("""
    - Show all students.
    - Find students with attendance below 75%.
    - Show female students.
    - Find students with attendance above 90%.
    - Give me the details of student UID 101.
    """)


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            tools = message.get("tools", [])

            if tools:
                st.caption(
                    "Tools used: " + ", ".join(tools)
                )


# Chat input
question = st.chat_input(
    "Ask something about student attendance..."
)

if question:
    # Display user question
    with st.chat_message("user"):
        st.markdown(question)

    # Prepare previous conversation history
    history = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in st.session_state.messages
    ]

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Call FastAPI
    with st.chat_message("assistant"):
        with st.spinner("Analyzing student records..."):

            try:
                response = requests.post(
                    f"{API_URL}/chat",
                    json={
                        "question": question,
                        "history": history
                    },
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]
                tools = result.get("tool_used", [])

                st.markdown(answer)

                if tools:
                    st.caption(
                        "Tools used: " + ", ".join(tools)
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "tools": tools
                })

            except requests.exceptions.Timeout:
                st.error(
                    "The chatbot took too long to respond. "
                    "Please try again."
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FastAPI. "
                    "Please start the backend server."
                )

            except requests.exceptions.HTTPError as e:
                st.error(f"API error: {e}")

            except Exception as e:
                st.error(f"Something went wrong: {e}")
