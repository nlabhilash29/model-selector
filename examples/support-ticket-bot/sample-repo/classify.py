from openai import OpenAI

client = OpenAI()


def classify_ticket(text: str):
    return client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": text}],
    )
