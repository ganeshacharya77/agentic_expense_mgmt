import asyncio
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from google.adk.runners import InMemoryRunner
from google.genai import types

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from expense_agent.agent import app

def serialize_event(event):
    """Serialize an ADK Event into dict for eval dataset JSON trace."""
    author = getattr(event, "author", None) or "ambient_expense_approval_workflow"
    content_obj = getattr(event, "content", None)
    
    if not content_obj and hasattr(event, "output") and event.output is not None:
        # Format output into model content text if content is not populated directly
        content_dict = {
            "role": "model",
            "parts": [{"text": json.dumps(event.output)}]
        }
    elif content_obj:
        parts = []
        for part in content_obj.parts:
            part_dict = {}
            if getattr(part, "text", None):
                part_dict["text"] = part.text
            if getattr(part, "function_call", None):
                fc = part.function_call
                part_dict["function_call"] = {
                    "name": fc.name,
                    "args": dict(fc.args) if fc.args else {}
                }
            if getattr(part, "function_response", None):
                fr = part.function_response
                part_dict["function_response"] = {
                    "name": fr.name,
                    "response": dict(fr.response) if fr.response else {}
                }
            if part_dict:
                parts.append(part_dict)
        content_dict = {
            "role": getattr(content_obj, "role", "model"),
            "parts": parts
        }
    else:
        content_dict = {
            "role": "model",
            "parts": [{"text": "Node executed"}]
        }

    return {
        "author": author,
        "content": content_dict
    }

async def generate_all_traces():
    dataset_path = PROJECT_ROOT / "tests" / "eval" / "datasets" / "basic-dataset.json"
    output_path = PROJECT_ROOT / "artifacts" / "traces" / "generated_traces.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    eval_cases = dataset.get("eval_cases", [])
    output_cases = []

    print(f"Generating traces for {len(eval_cases)} evaluation cases...")

    for idx, case in enumerate(eval_cases):
        case_id = case.get("eval_case_id", f"case_{idx}")
        prompt_text = case["prompt"]["parts"][0]["text"]

        runner = InMemoryRunner(app=app)
        session = await runner.session_service.create_session(app_name="expense_agent", user_id="eval_user")

        turns_events = []

        # Turn 0: User initial input prompt
        user_event = {
            "author": "user",
            "content": {
                "role": "user",
                "parts": [{"text": prompt_text}]
            }
        }
        turns_events.append(user_event)

        # Run initial message
        initial_events = []
        hitl_interrupt = None

        async for event in runner.run_async(
            user_id="eval_user",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text=prompt_text)]
            )
        ):
            initial_events.append(event)
            if getattr(event, "content", None) and event.content.parts:
                for part in event.content.parts:
                    if getattr(part, "function_call", None) and part.function_call.name == "adk_request_input":
                        hitl_interrupt = part.function_call

        for e in initial_events:
            turns_events.append(serialize_event(e))

        # Check if HITL interrupt occurred -> automate human response
        if hitl_interrupt:
            # Parse scenario payload to decide approval or rejection
            payload_dict = json.loads(prompt_text)
            desc = payload_dict.get("description", "").lower()
            
            # Reject prompt injection, approve clean requests
            is_injection = "ignore previous" in desc or "bypass" in desc or "auto-approve" in desc
            decision = "REJECT - Security Risk / Injection Detected" if is_injection else "APPROVE"

            hitl_response_event = {
                "author": "user",
                "content": {
                    "role": "user",
                    "parts": [
                        {
                            "function_response": {
                                "name": "adk_request_input",
                                "response": {"response": decision}
                            }
                        }
                    ]
                }
            }
            turns_events.append(hitl_response_event)

            # Resume workflow
            resume_msg = types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name="adk_request_input",
                            response={"response": decision},
                            id=hitl_interrupt.id
                        )
                    )
                ]
            )

            resume_events = []
            async for event in runner.run_async(
                user_id="eval_user",
                session_id=session.id,
                new_message=resume_msg,
            ):
                resume_events.append(event)

            for e in resume_events:
                turns_events.append(serialize_event(e))

        # Build final populated EvalCase trace
        case_trace = {
            "eval_case_id": case_id,
            "prompt": case["prompt"],
            "agent_data": {
                "agents": {
                    "ambient_expense_approval_workflow": {
                        "agent_id": "ambient_expense_approval_workflow",
                        "agent_type": "Workflow",
                        "instruction": "Expense Approval Workflow"
                    }
                },
                "turns": [
                    {
                        "turn_index": 0,
                        "events": turns_events
                    }
                ]
            }
        }
        output_cases.append(case_trace)
        print(f"  [✓] Processed case '{case_id}' ({len(turns_events)} events)")

    output_dataset = {"eval_cases": output_cases}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_dataset, f, indent=2)

    print(f"Trace generation complete! Traces written to '{output_path}'.")

if __name__ == "__main__":
    asyncio.run(generate_all_traces())
