import requests
import os

def generate_llm_response(prompt: str, model: str = None):
    model = model or os.getenv("LLM_MODEL", "qwen2.5:0.5b")

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False}
    )
    data = response.json()
    return data.get("response", "")
