
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

import numpy as np
import pandas as pd

from langgraph.graph import (
    START,
    END,
    StateGraph,
    MessagesState
)

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool



BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")



df = pd.read_csv(BASE_DIR / "StudentsDataSet.csv")

df.columns = df.columns.str.strip()



api_key = os.getenv("Groq_API")

if not api_key:
    raise ValueError(
        "Groq_API not found. Please add it to your .env file."
    )

llm = ChatGroq(
    api_key=api_key,
    model="openai/gpt-oss-120b",
    temperature=0.2
)


def show(results):

    if results.empty:
        return "No matching records found."

    else:
        return results.to_string(index=False)




@tool
def search_student(
    name: str = "",
    gender: str = "",
    min_percentage: float = 0.0,
    max_percentage: float = 100.0
) -> str:
    """
    Search for students based on name, gender, and attendance percentage.
    """

    results = df.copy()

    if name.strip():

        results = results[
            results["Name"].astype(str).str.contains(
                name,
                case=False,
                na=False,
                regex=False
            )
        ]

    if gender != "":

        results = results[
            results["Gender"].astype(str).str.lower()
            == gender.strip().lower()
        ]

    results = results[
        results["Attendence Percentage"] >= min_percentage
    ]

    results = results[
        results["Attendence Percentage"] <= max_percentage
    ]

    return show(results)



@tool
def get_student(uid: int) -> str:
    """Get the details of a specific student using their numeric UID."""

    return show(df[df["UID"] == uid])



SystemPrompt = """
    You are an attendence helping system, which helps on student data having columns: UID,Name, Gender,  Total Classes,  Attended Classes,  Absent Classes,  Attendence Percentage, Is Debarred
    here: 
    UID: student id
    name: name of the student
    gender: male or female
    Total Classes: total classes conducted
    Attended Classes: classes attended by the student
    Absent Classes: classes missed by the student
    Attendence Percentage: percentage of classes attended by the student
    Is Debarred: whether the student is debarred or not
    You can use the following tools to help answer questions about students:
    - search_student: Search for a student by name, gender, and attendance percentage.
    - get_student: Get the details of a student by their UID.
"""



tools = [
    search_student,
    get_student
]

llm_with_tools = llm.bind_tools(tools)




def chatbot(state: MessagesState):

    system_message = SystemMessage(content=SystemPrompt)

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {
        "messages": [response]
    }




graph = StateGraph(MessagesState)

graph.add_node("MasterBot", chatbot)

graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "MasterBot")

graph.add_conditional_edges(
    "MasterBot",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)

graph.add_edge("tools", "MasterBot")


# Compile Graph
app = graph.compile()




def ask(question, history=None):

    messages = []

    # Rebuild conversation history
    for item in history or []:

        if item["role"] == "user":

            messages.append(
                HumanMessage(content=item["content"])
            )

        elif item["role"] == "assistant":

            messages.append(
                AIMessage(content=item["content"])
            )

    messages.append(
        HumanMessage(content=question)
    )

    response = app.invoke({
        "messages": messages
    })

    final_message = response["messages"][-1]

    answer = final_message.content

    if isinstance(answer, list):

        answer = " ".join(
            block.get("text", "")
            for block in answer
            if isinstance(block, dict)
        )

    tool_used = []

    for message in response["messages"]:

        for tool_call in getattr(message, "tool_calls", []):

            if tool_call["name"] not in tool_used:

                tool_used.append(
                    tool_call["name"]
                )

    return tool_used, answer


def start_chatbot():

    print("============Student Chatbot============")

    while True:

        question = input("You: ")

        if question.lower().strip() in ("quit", "exit"):

            print("Bot: Goodbye!")

            break

        try:

            tool_used, answer = ask(question)

            print(f"Bot: {answer}")

            if tool_used:

                print(
                    "Tools used:",
                    ", ".join(tool_used)
                )

        except Exception as e:

            print("Error:", str(e))




if __name__ == "__main__":

    start_chatbot()
