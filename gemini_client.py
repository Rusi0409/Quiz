# gemini_client.py
import os
import re
from typing import List, Dict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

try:
    from google import genai
except Exception:
    raise ImportError("google-genai package is required. Run: pip install google-genai")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


class GeminiClient:
    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash"):
        self.api_key = api_key or GEMINI_API_KEY
        if not self.api_key:
            raise ValueError(
                "No GEMINI_API_KEY found in environment. Set GEMINI_API_KEY or use ADC/service account."
            )
        self.client = genai.Client(api_key=self.api_key)
        self.model = model

    def generate_quiz_from_passages(
        self, passages: List[str], topic: str | None = None, max_questions: int = 5, difficulty: str = "medium"
    ) -> List[Dict]:
        """
        Ask Gemini to produce multiple choice questions based on passages.
        Returns a list of dicts: {question, category, options, correct_answer, explanation}
        """
        prompt = self._build_prompt(passages, topic, max_questions, difficulty)
        resp = self.client.models.generate_content(model=self.model, contents=prompt)

        text = getattr(resp, "text", None) or str(resp)
        return self.parse_quiz(text)

    def _build_prompt(self, passages: List[str], topic: str | None, max_q: int, difficulty: str) -> str:
        """
        Build the structured prompt to send to Gemini.
        Uses the focused question prompt format.
        """
        joined_passages = "\n\n---\n\n".join(passages[:10])
        topic_line = f"Topic: {topic}\n" if topic else ""

        focused_prompt = f"""
Generate {max_q} multiple-choice quiz questions at {difficulty} difficulty level.

Use the following data as context for question generation:
{joined_passages}

Follow this exact format strictly:

Q1: [Question text]
Category: [category_name]
A) option 1
B) option 2
C) option 3
D) option 4
Answer: [Letter] (short explanation)

Rules:
- Create exactly {max_q} questions.
- Each question must have 4 answer choices labeled A, B, C, and D.
- Only one correct answer per question.
- The "Answer" line must specify the correct letter and include a brief explanation in parentheses.
- Number the questions sequentially (Q1, Q2, Q3...).
- Base the questions strictly on the given data.
- Keep explanations clear and concise.

Begin the quiz now:
"""
        return f"{topic_line}{focused_prompt}"

    def parse_quiz(self, text: str) -> List[Dict]:
        """
        Parse Gemini's raw quiz text into structured format.
        
        Args:
            text (str): Raw quiz text from Gemini API.
        
        Returns:
            List[Dict]: List of structured quiz questions.
        """
        if not text:
            print("Empty text provided to parse_quiz")
            return []

        quiz = []

        # Regex patterns for standard and alternative formats
        patterns = [
            # Standard format with Category
            r"Q\d+: (.*?)\nCategory: (.*?)\nA\) (.*?)\nB\) (.*?)\nC\) (.*?)\nD\) (.*?)\nAnswer: ([A-D])\s*\((.*?)\)",
            # Alternative format with optional explanation
            r"Q\d+: (.*?)\nCategory: (.*?)\nA\) (.*?)\nB\) (.*?)\nC\) (.*?)\nD\) (.*?)\nAnswer: ([A-D])",
            # Format without Category
            r"Q\d+: (.*?)\nA\) (.*?)\nB\) (.*?)\nC\) (.*?)\nD\) (.*?)\nAnswer: ([A-D])\s*\(?([^\)]*)\)?",
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            if matches:
                for i, match in enumerate(matches, 1):
                    if "Category:" in pattern:
                        question, category, a, b, c, d, answer, explanation = match if len(match) == 8 else (*match, "")
                    else:
                        question, a, b, c, d, answer, explanation = match if len(match) == 7 else (*match, "")
                        category = "Not specified"

                    quiz.append({
                        "id": i,
                        "question": question.strip(),
                        "category": category.strip() if category else "Not specified",
                        "options": {"A": a.strip(), "B": b.strip(), "C": c.strip(), "D": d.strip()},
                        "correct_answer": answer.strip(),
                        "explanation": explanation.strip()
                    })
                break  # Stop after first successful pattern match

        # Backup parsing if regex fails
        if not quiz and "Q1:" in text:
            sections = text.split("Q")
            for i, section in enumerate(sections[1:], 1):
                try:
                    question_parts = section.split("\nCategory:", 1)
                    if len(question_parts) < 2:
                        question_parts = section.split("\nA)", 1)
                        if len(question_parts) < 2:
                            continue
                        question = question_parts[0].strip()
                        options_part = "A)" + question_parts[1]
                        category = "Not specified"
                    else:
                        question = question_parts[0].strip()
                        rest = question_parts[1]
                        category_parts = rest.split("\nA)", 1)
                        if len(category_parts) < 2:
                            continue
                        category = category_parts[0].strip()
                        options_part = "A)" + category_parts[1]

                    # Extract options
                    option_matches = re.findall(r"([A-D]\) )(.*?)(?=\n[A-D]\)|Answer:|$)", options_part, re.DOTALL)
                    options = {opt[0]: opt[1].strip() for opt in option_matches}

                    # Extract answer
                    answer_match = re.search(r"Answer: ([A-D])", options_part)
                    answer = answer_match.group(1) if answer_match else None

                    # Extract explanation
                    explanation_match = re.search(r"Answer: [A-D]\s*\((.*?)\)", options_part)
                    explanation = explanation_match.group(1).strip() if explanation_match else ""

                    if len(options) == 4 and question and answer:
                        quiz.append({
                            "id": i,
                            "question": question,
                            "category": category,
                            "options": options,
                            "correct_answer": answer,
                            "explanation": explanation
                        })
                except Exception as e:
                    print(f"Error parsing question {i}: {e}")

        print(f"Parsed {len(quiz)} questions")
        return quiz