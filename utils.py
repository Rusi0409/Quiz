# utils.py
import json


def pretty_display_quiz(questions):
    # simple formatter
    return json.dumps(questions, indent=2, ensure_ascii=False)