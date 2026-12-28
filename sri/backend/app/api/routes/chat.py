from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select

from app.api.schemas import ChatRequest
from app.models.app_tables import Conversation, Message
from app.models.database import session_scope
from app.services import chat_service

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("")
async def chat(req: ChatRequest) -> dict:
    """Run the research workflow and return a cited, validated answer."""
    return await run_in_threadpool(chat_service.ask, req.question, req.conversation_id)


@router.post("/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Server-sent events: 'stage' per workflow step, then 'final' with the full response."""
    return StreamingResponse(chat_service.ask_stream(req.question, req.conversation_id),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/history")
def history(conversation_id: str | None = None, page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100)) -> dict:
    with session_scope() as s:
        if conversation_id:
            conv = s.get(Conversation, conversation_id)
            if conv is None:
                raise HTTPException(404, "conversation not found")
            msgs = s.execute(select(Message).where(Message.conversation_id == conversation_id)
                             .order_by(Message.id)).scalars().all()
            return {"conversation_id": conv.conversation_id, "title": conv.title,
                    "messages": [{"id": m.id, "role": m.role, "content": m.content, "payload": m.payload,
                                  "created_at": m.created_at.isoformat()} for m in msgs]}
        total = s.scalar(select(func.count()).select_from(Conversation)) or 0
        rows = s.execute(select(Conversation).order_by(Conversation.updated_at.desc())
                         .offset((page - 1) * page_size).limit(page_size)).scalars().all()
        return {"total": total, "page": page, "page_size": page_size,
                "items": [{"conversation_id": c.conversation_id, "title": c.title,
                           "updated_at": c.updated_at.isoformat()} for c in rows]}


@router.delete("/history/{conversation_id}")
def delete_conversation(conversation_id: str) -> dict:
    with session_scope() as s:
        conv = s.get(Conversation, conversation_id)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        s.query(Message).filter(Message.conversation_id == conversation_id).delete()
        s.delete(conv)
    return {"deleted": conversation_id}
