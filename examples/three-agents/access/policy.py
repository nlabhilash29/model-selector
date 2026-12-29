from openai import OpenAI

client = OpenAI()


def check_access_policy(request: str) -> str:
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Check the access policy. " + request}],
    )
    return response.choices[0].message.content
