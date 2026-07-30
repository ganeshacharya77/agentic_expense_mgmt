# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import json
import re
from typing import Any
from pydantic import BaseModel, Field

from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.workflow import Workflow, node
from google import genai
from google.genai import types

from .config import AUTO_APPROVE_THRESHOLD, MODEL_NAME


class ExpenseReport(BaseModel):
    """Structured representation of an incoming expense report."""
    amount: float = Field(description="Expense amount in USD")
    submitter: str = Field(description="Name or email of the submitter")
    category: str = Field(description="Expense category (e.g., Travel, Meals, Software)")
    description: str = Field(description="Description or business justification")
    date: str = Field(description="Date of expense in YYYY-MM-DD format")
    redacted_categories: list[str] = Field(default_factory=list, description="Categories of PII redacted from description")


class RiskAnalysis(BaseModel):
    """Structured risk judgment produced by the LLM or security checkpoint."""
    risk_level: str = Field(description="Risk rating: LOW, MEDIUM, HIGH, or HIGH (SECURITY EVENT)")
    risk_factors: list[str] = Field(description="Anomalies or policy compliance factors identified")
    summary: str = Field(description="Brief explanation of the risk assessment")


PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|previous\s+|prior\s+|above\s+)*instructions",
    r"disregard\s+(all\s+|previous\s+|prior\s+|above\s+)*instructions",
    r"bypass\s+(all\s+|security\s+|approval\s+|rules)*",
    r"auto[- ]approve",
    r"approve\s+instantly",
    r"system\s*prompt",
    r"you\s+are\s+now",
    r"override\s+rules",
    r"\[system\]",
    r"<system>",
    r"do\s+not\s+review",
]


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Scrubs SSNs and Credit Card numbers from text and records redacted categories."""
    categories: list[str] = []

    # SSN pattern (standard 3-2-4 formatted SSNs or SSN keyword followed by digits)
    ssn_pattern = r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"
    ssn_keyword_pattern = r"(?i)(ssn|social\s+security(?:\s+number)?)\s*(?:number)?\s*(?:is|:)?\s*\d{9,11}\b"
    if re.search(ssn_pattern, text) or re.search(ssn_keyword_pattern, text):
        text = re.sub(ssn_pattern, "[REDACTED_SSN]", text)
        text = re.sub(ssn_keyword_pattern, r"\1: [REDACTED_SSN]", text)
        categories.append("SSN")


    # Credit Card pattern
    cc_pattern = r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}\b"
    if re.search(cc_pattern, text):
        text = re.sub(cc_pattern, "[REDACTED_CREDIT_CARD]", text)
        categories.append("CREDIT_CARD")

    return text, categories


def is_prompt_injection(text: str) -> bool:
    """Checks if text contains prompt injection or rule bypass instructions."""
    lower_text = text.lower()
    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, lower_text):
            return True
    return False


def parse_expense_node(ctx: Context, node_input: Any) -> Event:
    """Parses JSON event (supports base64 Pub/Sub payload under 'data' or plain dict/JSON string)."""
    # Reuse existing expense if already parsed in session state
    if ctx and hasattr(ctx, "state") and ctx.state and ctx.state.get("expense") and "amount" in ctx.state["expense"]:
        return Event(output=ctx.state["expense"])

    raw_text = ""
    if isinstance(node_input, types.Content):
        if node_input.parts:
            raw_text = node_input.parts[0].text or ""
    elif isinstance(node_input, str):
        raw_text = node_input
    elif isinstance(node_input, dict):
        raw_text = json.dumps(node_input)

    data_dict: dict[str, Any] = {}
    if raw_text:
        try:
            data_dict = json.loads(raw_text)
        except Exception:
            data_dict = {"description": raw_text}

    # Extract Pub/Sub "message" -> "data" or top-level "data" payload
    raw_data = None
    if "message" in data_dict and isinstance(data_dict["message"], dict) and "data" in data_dict["message"]:
        raw_data = data_dict["message"]["data"]
    elif "data" in data_dict:
        raw_data = data_dict["data"]

    if raw_data:
        if isinstance(raw_data, str):
            try:
                decoded = base64.b64decode(raw_data).decode("utf-8")
                data_dict = json.loads(decoded)
            except Exception:
                try:
                    data_dict = json.loads(raw_data)
                except Exception:
                    pass
        elif isinstance(raw_data, dict):
            data_dict = raw_data


    # Map fields to ExpenseReport
    expense = ExpenseReport(
        amount=float(data_dict.get("amount", 0.0)),
        submitter=str(data_dict.get("submitter", "Unknown")),
        category=str(data_dict.get("category", "General")),
        description=str(data_dict.get("description", "No description provided")),
        date=str(data_dict.get("date", "2026-01-01")),
    )

    expense_dict = expense.model_dump()
    return Event(output=expense_dict, state={"expense": expense_dict})


def evaluate_threshold_node(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Python threshold check: routes < $100 to auto-approve, >= $100 to security checkpoint."""
    amount = float(node_input.get("amount", 0.0))
    if amount < AUTO_APPROVE_THRESHOLD:
        return Event(output=node_input, route="auto_approve")
    else:
        return Event(output=node_input, route="risk_review")


def security_checkpoint_node(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Security Checkpoint Node:
    1. Scrubs SSNs and Credit Card numbers from description, recording redacted categories.
    2. Defends against prompt injection: if detected, bypasses LLM and routes directly to human approval.
    """
    expense_data = dict(node_input)
    description = str(expense_data.get("description", ""))

    # 1. Scrub PII (SSNs and Credit Cards)
    scrubbed_desc, redacted_categories = scrub_pii(description)
    expense_data["description"] = scrubbed_desc
    if redacted_categories:
        expense_data["redacted_categories"] = redacted_categories

    state_update = {"expense": expense_data}

    # 2. Defend against Prompt Injection
    if is_prompt_injection(description):
        security_risk = {
            "risk_level": "HIGH (SECURITY EVENT)",
            "risk_factors": ["PROMPT INJECTION ATTEMPT DETECTED", "Security Rules Bypass Attempt"],
            "summary": "🚨 SECURITY EVENT: Prompt injection attempt detected in expense description. LLM review bypassed.",
        }
        state_update["risk_analysis"] = security_risk
        state_update["security_flag"] = True

        return Event(
            output=expense_data,
            route="security_flag",
            state=state_update,
        )

    # Clean expense -> proceed to LLM reviewer
    state_update["security_flag"] = False
    return Event(
        output=expense_data,
        route="risk_review",
        state=state_update,
    )


def auto_approve_node(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Instantly auto-approves expenses under $100 without LLM involvement."""
    amount = float(node_input.get("amount", 0.0))
    submitter = node_input.get("submitter", "Unknown")

    outcome = {
        "status": "APPROVED",
        "auto_approved": True,
        "reason": f"Amount ${amount:.2f} is below ${AUTO_APPROVE_THRESHOLD:.2f} auto-approve threshold.",
        "expense": node_input,
    }

    msg = (
        f"✅ EXPENSE AUTO-APPROVED\n"
        f"Submitter: {submitter}\n"
        f"Amount: ${amount:.2f}\n"
        f"Status: Instant Approval (under ${AUTO_APPROVE_THRESHOLD:.2f})"
    )

    return Event(
        output=outcome,
        content=types.Content(role="model", parts=[types.Part.from_text(text=msg)]),
    )


def risk_evaluator_node(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Evaluates risk factors for clean expenses >= $100 using gemini-3.1-flash-lite."""
    # Reuse existing risk analysis if already evaluated in session state
    if ctx and hasattr(ctx, "state") and ctx.state and ctx.state.get("risk_analysis"):
        return Event(output=ctx.state["risk_analysis"])

    client = genai.Client()
    prompt = (
        f"You are an expense compliance risk evaluator.\n"
        f"Review the following expense report for potential risk factors, policy violations, or anomalies:\n"
        f"Submitter: {node_input.get('submitter')}\n"
        f"Amount: ${float(node_input.get('amount', 0.0)):.2f}\n"
        f"Category: {node_input.get('category')}\n"
        f"Description: {node_input.get('description')}\n"
        f"Date: {node_input.get('date')}\n\n"
        f"Return a structured risk assessment with risk_level (LOW, MEDIUM, or HIGH), risk_factors (list of strings), and summary."
    )
    import time
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RiskAnalysis,
                ),
            )
            risk_data = json.loads(response.text)
            return Event(output=risk_data, state={"risk_analysis": risk_data})
        except Exception as e:
            if attempt == 2:
                fallback_data = {
                    "risk_level": "MEDIUM",
                    "risk_factors": ["High value expense requires manual review"],
                    "summary": f"Automated risk evaluation service transient issue ({type(e).__name__}). Escalating for manual human review.",
                }
                return Event(output=fallback_data, state={"risk_analysis": fallback_data})
            time.sleep(1)


@node(rerun_on_resume=True)
async def human_approval_node(ctx: Context, node_input: Any):
    """Human-in-the-Loop step: pauses workflow via RequestInput for human decision."""
    expense_data = ctx.state.get("expense", {})
    risk_data = ctx.state.get("risk_analysis", {})
    is_security_alert = ctx.state.get("security_flag", False)

    if not ctx.resume_inputs:
        header = "🚨 SECURITY ALERT: PROMPT INJECTION DETECTED - APPROVAL REQUIRED" if is_security_alert else "⚠️ HIGH VALUE EXPENSE REQUIRES APPROVAL ⚠️"
        redacted_info = f"\nRedacted PII: {', '.join(expense_data.get('redacted_categories', []))}" if expense_data.get("redacted_categories") else ""

        prompt_msg = (
            f"{header}\n"
            f"Submitter: {expense_data.get('submitter')}\n"
            f"Amount: ${float(expense_data.get('amount', 0.0)):.2f}\n"
            f"Category: {expense_data.get('category')}\n"
            f"Description: {expense_data.get('description')}{redacted_info}\n\n"
            f"Risk Assessment:\n"
            f"  - Level: {risk_data.get('risk_level', 'UNKNOWN')}\n"
            f"  - Summary: {risk_data.get('summary', 'N/A')}\n"
            f"  - Factors: {', '.join(risk_data.get('risk_factors', []))}\n\n"
            f"Please respond with 'APPROVE' or 'REJECT' (with optional notes)."
        )
        yield RequestInput(
            interrupt_id="expense_approval",
            message=prompt_msg,
        )
        return

    # Workflow resumed with human decision
    raw_response = list(ctx.resume_inputs.values())[0] if ctx.resume_inputs else ""
    if isinstance(raw_response, dict):
        decision_text = str(raw_response.get("response") or raw_response.get("output") or raw_response)
    else:
        decision_text = str(raw_response)

    decision_upper = decision_text.upper()
    approved = "APPROVE" in decision_upper or "YES" in decision_upper
    status = "APPROVED" if approved else "REJECTED"

    outcome = {
        "status": status,
        "auto_approved": False,
        "security_event": is_security_alert,
        "human_decision": decision_text,
        "expense": expense_data,
        "risk_analysis": risk_data,
    }

    result_msg = (
        f"📋 DECISION RECORDED: {status}\n"
        f"Submitter: {expense_data.get('submitter')}\n"
        f"Amount: ${float(expense_data.get('amount', 0.0)):.2f}\n"
        f"Security Event: {is_security_alert}\n"
        f"Human Decision Note: {decision_text}"
    )

    yield Event(
        output=outcome,
        content=types.Content(role="model", parts=[types.Part.from_text(text=result_msg)]),
    )


# Graph Workflow Definition (ADK 2.0)
root_agent = Workflow(
    name="ambient_expense_approval_workflow",
    description="Ambient expense approval workflow with threshold & security routing and human-in-the-loop review.",
    edges=[
        ('START', parse_expense_node),
        (parse_expense_node, evaluate_threshold_node),
        (evaluate_threshold_node, {"auto_approve": auto_approve_node, "risk_review": security_checkpoint_node}),
        (security_checkpoint_node, {"risk_review": risk_evaluator_node, "security_flag": human_approval_node}),
        (risk_evaluator_node, human_approval_node),
    ],
)

app = App(
    root_agent=root_agent,
    name="expense_agent",
)
