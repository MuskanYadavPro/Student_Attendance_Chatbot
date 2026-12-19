from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

# Import chatbot function from RAGAgent.py
from RAGAgent import ask


# --------------------------------------------------
# Initialize FastAPI
# --------------------------------------------------

app = FastAPI(
    title="Student Attendance Chatbot API",
    description="AI-powered student attendance assistant",
    version="1.0"
)


# --------------------------------------------------
# Request Models
# --------------------------------------------------

class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str


class ChatRequest(BaseModel):

    question: str = Field(min_length=1)

    history: list[ChatMessage] = Field(
        default_factory=list
    )


# --------------------------------------------------
# Home Endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Student Attendance Chatbot API is running!"
    }


# --------------------------------------------------
# Health Endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# --------------------------------------------------
# Chat Endpoint
# --------------------------------------------------

@app.post("/chat")
def chat(data: ChatRequest):

    try:

        # Convert history into dictionary format
        history = [
            message.model_dump()
            for message in data.history
        ]

        # Call LangGraph chatbot
        tool_used, answer = ask(
            data.question,
            history
        )

        # Return chatbot response
        return {
            "tool_used": tool_used,
            "answer": answer
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
