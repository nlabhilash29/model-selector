"""Call site for needs_review."""


class Client:
    class chat:
        class completions:
            @staticmethod
            def create(*, model: str, messages: list) -> dict:
                return {"model": model, "messages": messages}


client = Client()


def needs_review(utterance: str) -> dict:
    return client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": utterance}],
    )
