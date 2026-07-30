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

import contextlib
import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from google.genai import types

from app.app_utils import services
from app.app_utils.a2a import attach_a2a_routes
from app.app_utils.reasoning_engine_adapter import (
    attach_reasoning_engine_routes,
)

load_dotenv()

# Checklist 1: Telemetry: Set otel_to_cloud=False
otel_to_cloud = False

# Checklist 2: Logging: Use standard Python logging for console logs
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("ambient-expense-agent")

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def normalize_subscription_name(subscription_path: str) -> str:
    """Normalizes fully-qualified GCP subscription path down to a short subscription name.

    Example:
        'projects/my-gcp-project/subscriptions/expense-approval-sub' -> 'expense-approval-sub'
    """
    if not subscription_path:
        return "pubsub-trigger"
    parts = subscription_path.strip().split("/")
    return parts[-1] if parts else "pubsub-trigger"


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.agent import app as adk_app
    from app.agent import root_agent

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    app.state.runner = runner
    app.state.agent_app_name = adk_app.name
    await attach_a2a_routes(
        app,
        agent=root_agent,
        runner=runner,
        task_store=services.get_task_store() if hasattr(services, "get_task_store") else None,
        rpc_path=f"/a2a/{adk_app.name}",
    )
    yield


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=services.ARTIFACT_SERVICE_URI,
    allow_origins=allow_origins,
    session_service_uri=services.SESSION_SERVICE_URI,
    otel_to_cloud=otel_to_cloud,
    lifespan=lifespan,
)
app.title = "ambient-expense-agent"
app.description = "Ambient Web Service for Expense Approval Agent triggered by Pub/Sub events"

attach_reasoning_engine_routes(app)


@app.post("/pubsub/trigger")
@app.post("/apps/{agent_name}/trigger/pubsub")
@app.post("/apps/{agent_name}/pubsub/trigger")
async def trigger_pubsub(request: Request, agent_name: str | None = None) -> dict[str, Any]:

    """Pub/Sub push subscription endpoint.

    Accepts Pub/Sub trigger messages, normalizes the subscription path down to a short name
    to keep session records readable, and feeds the event payload into the ADK 2.0 graph workflow.
    """
    try:
        body = await request.json()
    except Exception as e:
        logger.error(f"Failed to parse incoming JSON request: {e}")
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    # Extract & normalize subscription path
    raw_sub = body.get("subscription", "")
    short_sub_name = normalize_subscription_name(raw_sub)

    # Extract message ID if present
    message = body.get("message", body)
    message_id = ""
    if isinstance(message, dict):
        message_id = message.get("messageId") or message.get("message_id") or ""

    # Build readable session ID using normalized short subscription name
    session_id = f"{short_sub_name}-{message_id}" if message_id else f"{short_sub_name}"

    logger.info(f"Received Pub/Sub event for sub='{short_sub_name}' (raw='{raw_sub}'), session_id='{session_id}'")

    runner: Runner = app.state.runner
    user_id = "pubsub-trigger"

    # Ensure session exists
    session = await runner.session_service.get_session(
        app_name=app.state.agent_app_name, user_id=user_id, session_id=session_id
    )
    if not session:
        session = await runner.session_service.create_session(
            app_name=app.state.agent_app_name, user_id=user_id, session_id=session_id
        )

    # Convert payload into ADK Content
    new_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=json.dumps(body))]
    )

    events = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session.id,
        new_message=new_message,
    ):
        events.append(event)

    outputs = [e.output for e in events if e.output is not None]
    final_output = outputs[-1] if outputs else None

    logger.info(f"Processed Pub/Sub event for sub='{short_sub_name}'. Outcome: {final_output}")

    return {
        "status": "success",
        "subscription": short_sub_name,
        "session_id": session.id,
        "output": final_output,
    }


@app.get("/sessions/{session_id}")
@app.get("/apps/{agent_name}/sessions/{session_id}")
async def get_session_details(session_id: str, agent_name: str | None = None) -> dict[str, Any]:
    """Retrieve session state and details by session ID."""
    runner: Runner = app.state.runner
    user_id = "pubsub-trigger"
    session = await runner.session_service.get_session(
        app_name=app.state.agent_app_name, user_id=user_id, session_id=session_id
    )
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {
        "id": session.id,
        "app_name": session.app_name if hasattr(session, "app_name") else app.state.agent_app_name,
        "user_id": session.user_id if hasattr(session, "user_id") else user_id,
        "state": session.state if hasattr(session, "state") else {},
    }



if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
