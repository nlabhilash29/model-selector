from openai import OpenAI

client = OpenAI()


def summarise_handover(notes: str) -> str:
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Summarise for handover. " + notes}],
    )
    return response.choices[0].message.content
