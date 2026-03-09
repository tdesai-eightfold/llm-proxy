import json
from typing import List, Optional, Union

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from auth.errors import TokenExpiredError, TokenInvalidError, TokenLimitExceededError
from providers.oracle_oci import OracleOCIProvider

# Oracle OCI provider - JWT secret is auto-generated (32 chars) per instance
provider = OracleOCIProvider(
    config_profile="DEFAULT",
    config_file="~/.oci/config",
    compartment_id="ocid1.tenancy.oc1..example",
)

# FastAPI app
app = FastAPI(title="OCI Generative AI Proxy")

# Pydantic model for create-token request
class CreateTokenRequest(BaseModel):
    model: Union[str, List[str]]
    time_limit_seconds: int
    token_limit: int


# Pydantic model for OpenAI-style request
class OpenAIChatRequest(BaseModel):
    model: str
    messages: list
    temperature: float = 0.7
    max_tokens: int = 1024
    tools: Optional[list] = None
    tool_choice: Optional[Union[str, dict]] = None
    stream: Optional[bool] = False


def _format_tool_calls(tool_calls):
    """Convert litellm tool_calls to OpenAI response format."""
    if not tool_calls:
        return None
    return [
        {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        }
        for tc in tool_calls
    ]


def _chunk_to_sse(chunk) -> dict:
    """Convert litellm stream chunk to OpenAI SSE format."""
    try:
        choice = chunk.choices[0] if chunk.choices else None
        delta = {}
        if choice and hasattr(choice, "delta") and choice.delta:
            d = choice.delta
            if getattr(d, "content", None):
                delta["content"] = d.content
            if getattr(d, "tool_calls", None):
                delta["tool_calls"] = [
                    {
                        "index": getattr(tc, "index", i),
                        "id": getattr(tc, "id", ""),
                        "type": "function",
                        "function": {
                            "name": getattr(tc.function, "name", ""),
                            "arguments": getattr(tc.function, "arguments", "") or "",
                        },
                    }
                    for i, tc in enumerate(d.tool_calls)
                ]
        return {
            "id": getattr(chunk, "id", "oci-proxy-1"),
            "object": "chat.completion.chunk",
            "created": getattr(chunk, "created", 0),
            "model": getattr(chunk, "model", "oci"),
            "choices": [{"index": 0, "delta": delta, "finish_reason": getattr(choice, "finish_reason", None) if choice else None}],
        }
    except Exception:
        return {"id": "oci-proxy-1", "object": "chat.completion.chunk", "created": 0, "model": "oci", "choices": [{"index": 0, "delta": {}, "finish_reason": None}]}


def _stream_generator(
    completion_kwargs,
    request_token: Optional[str] = None,
):
    """Generate SSE chunks from provider stream."""
    try:
        for chunk in provider.complete_stream(
            completion_kwargs, request_token=request_token
        ):
            sse_chunk = _chunk_to_sse(chunk)
            yield f"data: {json.dumps(sse_chunk)}\n\n"
        yield "data: [DONE]\n\n"
    except TokenLimitExceededError as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    except (TokenExpiredError, TokenInvalidError) as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


def _get_request_token(http_request: Request) -> Optional[str]:
    """Extract Bearer token from Authorization header."""
    auth = http_request.headers.get("Authorization")
    return auth if auth else None


@app.post("/create-token")
async def create_token(request: CreateTokenRequest) -> dict:
    """Create a JWT token for the Oracle OCI provider."""
    token = provider.create_token(
        model=request.model,
        time_limit_seconds=request.time_limit_seconds,
        token_limit=request.token_limit,
    )
    return {"token": token}


# OpenAI-style completion endpoint
@app.post("/v1/chat/completions")
async def chat_completions(request: OpenAIChatRequest, http_request: Request):
    try:
        request_token = _get_request_token(http_request)

        model = request.model if request.model.startswith("oci/") else f"oci/{request.model}"
        completion_kwargs = {
            "model": model,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.tools is not None:
            completion_kwargs["tools"] = request.tools
        if request.tool_choice is not None:
            completion_kwargs["tool_choice"] = request.tool_choice

        if request.stream:
            return StreamingResponse(
                _stream_generator(
                    completion_kwargs,
                    request_token=request_token,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )

        # Non-streaming path
        resp = provider.complete(
            completion_kwargs,
            request_token=request_token,
        )

        choice = resp.choices[0]
        msg = choice.message
        finish_reason = choice.finish_reason or "stop"

        message = {"role": "assistant"}
        if msg.content is not None:
            message["content"] = msg.content
        tool_calls = _format_tool_calls(getattr(msg, "tool_calls", None))
        if tool_calls:
            message["tool_calls"] = tool_calls

        return {
            "id": getattr(resp, "id", "oci-proxy-1"),
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": getattr(resp, "usage", None),
        }
    except TokenLimitExceededError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except TokenExpiredError as e:
        raise HTTPException(status_code=401, detail=str(e))
    except TokenInvalidError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
