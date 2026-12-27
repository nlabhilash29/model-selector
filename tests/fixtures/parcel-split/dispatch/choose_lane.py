"""Dispatch service. Reads parcel.ready and chooses a lane."""

QUEUE = "parcel.ready"
ROUTE = "/lanes/choose"


class Client:
    class chat:
        class completions:
            @staticmethod
            def create(*, model: str, messages: list) -> dict:
                return {"model": model, "messages": messages}


client = Client()


def choose_lane(utterance: str) -> dict:
    return client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": utterance}],
    )
