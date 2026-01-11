import requests
import json

model = ''
from openai import OpenAI

client = OpenAI(
    api_key="I21wLV5ihkoCB6CU1P505EEwjfC6kBk2Wm30BJ37WxIX1EyI",
    base_url="https://api.yourouter.ai/v1"
)

# Target OpenAI's gpt-4o model
response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
    ],
    extra_headers={"vendor": "GoogleVertexAI"}
)

print(response.choices[0].message.content)