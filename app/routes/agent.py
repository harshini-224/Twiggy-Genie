
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from app.database.connection import SessionLocal
from app.mcp_server import get_authenticated_user
from app.services.genie_agent import run_agent
from app.services.llm_client import (
    LLMConfigurationError,
    LLMRateLimitError,
    LLMRequestError,
    redact_secrets,
)

router = APIRouter(prefix="/api/agent", tags=["Genie Agent"])

security = HTTPBearer()


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    conversation_history: List[ChatMessage] = Field(default_factory=list)


class AgentChatResponse(BaseModel):
    response: str
    tool_events: list
    iterations: int
    usage: dict = Field(default_factory=dict)
    provider: Optional[str] = None
    model: Optional[str] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None


@router.post("/chat", response_model=AgentChatResponse)
def chat_with_genie(
    request: AgentChatRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    db = SessionLocal()

    try:
        access_token = credentials.credentials

        try:
            user = get_authenticated_user(db, access_token)
        except ValueError as exc:
            raise HTTPException(
                status_code=401,
                detail=str(exc),
            )

        if not user:
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired authentication token",
            )

        history = [
            message.model_dump()
            for message in request.conversation_history
        ]

        result = run_agent(
            user=user,
            access_token=access_token,
            conversation_history=history,
            user_message=request.message,
        )

        return AgentChatResponse(
            response=result.get("response", "I couldn't process your request."),
            tool_events=result.get("tool_events", []),
            iterations=result.get("iterations", 0),
            usage=result.get("usage", {}),
            provider=result.get("provider"),
            model=result.get("model"),
            fallback_used=bool(result.get("fallback_used", False)),
            fallback_reason=result.get("fallback_reason"),
        )

    except HTTPException:
        raise

    except LLMRateLimitError as exc:
        headers = {}
        if exc.retry_after_seconds is not None:
            headers["Retry-After"] = str(int(max(1, round(exc.retry_after_seconds))))
        raise HTTPException(
            status_code=429,
            detail=exc.to_dict(),
            headers=headers or None,
        )

    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error_type": "LLMConfigurationError",
                "message": redact_secrets(exc),
            },
        )

    except LLMRequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=exc.to_dict(),
        )

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=redact_secrets(e),
        )

    finally:
        db.close()
