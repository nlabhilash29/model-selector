from openai import OpenAI

client = OpenAI()


def classify(text):
    response = client.chat.completions.create(
        model="openai/gpt-4o",
        messages=[{"role": "user", "content": "Is this a Service Request or an Incident? " + text}],
    )
    return response.choices[0].message.content
