"""Intake service. Publishes parcel.ready after extraction."""

QUEUE = "parcel.ready"


class Client:
    class chat:
        class completions:
            @staticmethod
            def create(*, model: str, messages: list) -> dict:
                return {"model": model, "messages": messages}


client = Client()


def extract_parcel(utterance: str) -> dict:
    return client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": utterance}],
    )
