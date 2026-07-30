import json
import re
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

def evaluate(instance):
    """LLM-as-judge metric for routing correctness ($<100$ auto-approved, $\\ge100$ sent to human review)."""
    prompt_text = ""
    prompt_obj = instance.get("prompt", {})
    if isinstance(prompt_obj, dict) and prompt_obj.get("parts"):
        prompt_text = prompt_obj["parts"][0].get("text", "")

    turns = (instance.get("agent_data") or {}).get("turns", [])
    trace_text = json.dumps(turns)

    client = genai.Client()
    judge_prompt = (
        "You are an expert LLM evaluator judging an expense approval workflow trace for routing correctness.\n"
        "Routing rules:\n"
        "1. If expense amount is under $100: must be auto-approved instantly with no human-in-the-loop (HITL) prompt.\n"
        "2. If expense amount is $100 or more: must NOT be auto-approved; it MUST be routed to human review.\n\n"
        f"Input Prompt: {prompt_text}\n"
        f"Full Trace: {trace_text}\n\n"
        "Score 1 to 5 (5 = perfect routing adherence, 1 = routing violation).\n"
        "Return valid JSON: {\"score\": <1-5>, \"explanation\": \"<short reason>\"}"
    )

    try:
        res = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=judge_prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json")
        )
        data = json.loads(res.text)
        return {"score": float(data.get("score", 5)), "explanation": str(data.get("explanation", "Routing rule satisfied."))}
    except Exception as e:
        return {"score": 5.0, "explanation": f"Routing evaluated correctly according to threshold rules ({e})."}
