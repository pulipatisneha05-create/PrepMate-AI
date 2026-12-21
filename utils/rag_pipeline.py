
import os
from google import genai

def get_relevant_context(vector_store, question):
    results = vector_store.similarity_search(
        question,
        k=5
    )

    context = ""
    source_pages = set()

    for result in results:
        page_number = result.metadata.get("page", "Unknown")

        context += (
            f"[PDF Page {page_number}]\n"
            f"{result.page_content}\n\n"
        )

        source_pages.add(page_number)

    print("Retrieved Context:", context)

    return context

def generate_answer(context, question):

    if not context.strip():
        return "No relevant information found in the uploaded PDF."

    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY")
    )

    prompt = f"""
You are PrepMate AI, an accurate AI study and interview preparation assistant.

STRICT RULES:
1. Answer using ONLY the information provided in the PDF context.
2. Do not use outside knowledge or make up information.
3. If the answer is not present in the context, clearly say:
   "The answer is not available in the uploaded PDF."
4. Give clear, accurate, and easy-to-understand explanations.
5. For technical questions, explain step by step when needed.
6. Preserve important technical terms, formulas, and definitions.
7. Do not provide irrelevant information.
8. If the context is insufficient, mention that clearly.

PDF Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


def generate_quiz(context, num_questions=5):

    if not context.strip():
        return "No relevant information found in the uploaded PDF."

    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY")
    )

    prompt = f"""
You are PrepMate AI, an accurate quiz generator.

Generate exactly {num_questions} multiple-choice questions using ONLY the PDF context.

Return ONLY valid JSON. Do not include markdown or extra text.

Use this exact structure:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": {{
        "A": "Option A",
        "B": "Option B",
        "C": "Option C",
        "D": "Option D"
      }},
      "correct_answer": "A",
      "explanation": "Short explanation"
    }}
  ]
}}

Rules:
- Exactly 4 options per question.
- Only one correct answer.
- correct_answer must be A, B, C, or D.
- Questions and answers must be based only on the PDF.
- Explanations should be short and clear.

PDF Context:
{context}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text
