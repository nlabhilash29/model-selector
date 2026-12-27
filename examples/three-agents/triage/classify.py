from openai import OpenAI

client = OpenAI()


def classify_request(text: str) -> str:
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Classify the request. " + text}],
    )
    return response.choices[0].message.content
