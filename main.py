
import os
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="JB AI CORE")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {
        "name": "JB AI",
        "status": "online",
        "version": "1.0"
    }

@app.post("/chat")
def chat(data: ChatRequest):
    token = os.getenv("HF_TOKEN")

    if not token:
        return {"reply": "Ошибка: токен HF_TOKEN не настроен."}

    headers = {
        "Authorization": f"Bearer {token}"
    }

    payload = {
        "messages": [
            {"role": "user", "content": data.message}
        ],
        "max_tokens": 500
    }

    try:
        response = requests.post(
            "https://router.huggingface.co/v1/chat/completions",
            headers=headers,
            json={
                **payload,
                "model": "Qwen/Qwen2.5-3B-Instruct"
            },
            timeout=60
        )

        response.raise_for_status()
        result = response.json()

        return {
            "reply": result["choices"][0]["message"]["content"]
        }

    except Exception as error:
        return {
            "reply": "JB AI временно не смог получить ответ. Попробуй ещё раз.",
            "error": str(error)
        }
