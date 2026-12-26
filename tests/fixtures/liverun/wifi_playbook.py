import os
from openai import OpenAI

client = OpenAI()
ANCHOR_MODEL = os.environ.get("WIFI_ANCHOR_MODEL", "openai/gpt-4o")


def extract_anchors(text):
    return client.chat.completions.create(model=ANCHOR_MODEL, messages=[{"role": "user", "content": text}])


def classify_symptom(text):
    return client.chat.completions.create(model="openai/gpt-4o", messages=[{"role": "user", "content": text}])


def locate_fault(readings):
    return client.chat.completions.create(model="anthropic/claude-sonnet-4", messages=[{"role": "user", "content": str(readings)}])


def check_fix_policy(action):
    return client.chat.completions.create(model="openai/gpt-4o", messages=[{"role": "user", "content": str(action)}])


def pick_fix(fault):
    return client.chat.completions.create(model="openai/gpt-4o", messages=[{"role": "user", "content": str(fault)}])


def handover_summary(record):
    return client.chat.completions.create(model="openai/gpt-4o", messages=[{"role": "user", "content": str(record)}])
