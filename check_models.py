import os
import httpx
from dotenv import load_dotenv

load_dotenv(".env", override=True)

response = httpx.get(
    "https://api.groq.com/openai/v1/models",
    headers={
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"
    },
    timeout=30
)

print("Status:", response.status_code)
print("Response:", response.text)