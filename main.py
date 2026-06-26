from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from anthropic import Anthropic
import anthropic
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()
client = Anthropic()

class ChatRequest(BaseModel):
    question: str

@app.get("/health")
def health_check():
    return {"status": "alive"}

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            messages=[{"role": "user", "content": request.question}]
        )
        return {"answer": response.content[0].text}

    except anthropic.AuthenticationError:
        logger.error("Authentication failed - check ANTHROPIC_API_KEY")
        raise HTTPException(status_code=500, detail="Server configuration error")

    except anthropic.RateLimitError:
        logger.warning("Rate limit hit")
        raise HTTPException(status_code=429, detail="Too many requests, please try again shortly")

    except anthropic.APIConnectionError:
        logger.error("Could not reach Anthropic API")
        raise HTTPException(status_code=503, detail="Could not reach the AI service")

    except anthropic.APIError as e:
        logger.error(f"Anthropic API error: {e}")
        raise HTTPException(status_code=502, detail="The AI service returned an error")

    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="An unexpected error occurred")

# Mounted last so /health and /chat are matched first — anything else falls through to static files
app.mount("/", StaticFiles(directory="static", html=True), name="static")