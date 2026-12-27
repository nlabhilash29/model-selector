from openai import OpenAI

client = OpenAI()


def diagnose_root_cause(notes: str) -> str:
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Diagnose the root cause. " + notes}],
    )
    return response.choices[0].message.content
