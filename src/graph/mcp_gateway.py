"""FastMCP async client gateway routing every external tool call through FastMCP servers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastmcp import Client

from contracts.mcp_contracts import (
    AnswerTelegramCallbackRequest,
    BookOvenSlotRequest,
    DeductInventoryRequest,
    FinalizeTelegramCardRequest,
    GenerateInvoiceRequest,
    SendTelegramCardRequest,
    SendTelegramDocumentRequest,
    SendTelegramTextRequest,
    SendWhatsAppCardRequest,
    SendWhatsAppDocumentRequest,
    SendWhatsAppTextRequest,
    UpsertOrderRequest,
)
from contracts.schemas import IngredientRequirement
from src.config import Settings, set_active_settings
from src.mcp_servers.calendar_server import calendar_mcp
from src.mcp_servers.invoice_server import invoice_mcp
from src.mcp_servers.sheets_server import SheetsBackend, sheets_mcp
from src.mcp_servers.telegram_server import telegram_mcp
from src.mcp_servers.whatsapp_server import whatsapp_mcp


def _extract_result(res: Any) -> Any:
    """Extract deserialized Python payload from FastMCP CallToolResult."""
    if hasattr(res, "structured_content") and res.structured_content is not None:
        sc = res.structured_content
        if isinstance(sc, dict) and set(sc.keys()) == {"result"}:
            return sc["result"]
        return sc
    if hasattr(res, "content") and res.content:
        first = res.content[0]
        txt = getattr(first, "text", None)
        if txt:
            try:
                return json.loads(txt)
            except json.JSONDecodeError:
                return txt
    if hasattr(res, "data") and res.data is not None:
        data = res.data
        if hasattr(data, "model_dump"):
            return data.model_dump()
        if hasattr(data, "__dict__"):
            return vars(data)
        return data
    return res


class MCPToolGateway:
    """Unified async gateway invoking MicroCraft's 5 FastMCP servers via FastMCP Client."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        set_active_settings(settings)
        self._sheets_backend = SheetsBackend(settings)
        # Static authoritative catalogs: cache per gateway (one per engine/process) with
        # mtime+size invalidation so edits on disk still take effect.
        self._menu_catalog_cache: tuple[tuple[int, int], list[dict[str, Any]]] | None = None
        self._delivery_zones_cache: tuple[tuple[int, int], list[dict[str, Any]]] | None = None

    def invalidate_caches(self) -> None:
        """Drop in-process catalog, zone, and sheets JSON caches immediately."""
        self._menu_catalog_cache = None
        self._delivery_zones_cache = None
        if hasattr(self._sheets_backend, "_json_cache"):
            self._sheets_backend._json_cache.clear()

    @staticmethod
    def _file_version(path: Path) -> tuple[int, int]:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)

    async def read_menu_catalog(self) -> list[dict[str, Any]]:
        path = self.settings.resolve_path(self.settings.menu_catalog_path)
        version = self._file_version(path)
        if self._menu_catalog_cache and self._menu_catalog_cache[0] == version:
            return [dict(item) for item in self._menu_catalog_cache[1]]
        async with Client(sheets_mcp) as client:
            res = await client.call_tool("read_menu_catalog", {})
            data = list(_extract_result(res))
        self._menu_catalog_cache = (version, data)
        return [dict(item) for item in data]

    async def read_delivery_zones(self) -> list[dict[str, Any]]:
        path = self.settings.resolve_path(self.settings.delivery_zones_path)
        version = self._file_version(path)
        if self._delivery_zones_cache and self._delivery_zones_cache[0] == version:
            return [dict(zone) for zone in self._delivery_zones_cache[1]]
        async with Client(sheets_mcp) as client:
            res = await client.call_tool("read_delivery_zones", {})
            data = list(_extract_result(res))
        self._delivery_zones_cache = (version, data)
        return [dict(zone) for zone in data]

    async def read_inventory(self) -> dict[str, float]:
        async with Client(sheets_mcp) as client:
            res = await client.call_tool("read_inventory", {})
            raw = _extract_result(res)
            return {str(k): float(v) for k, v in dict(raw).items()}

    async def read_customer_last_order(self, customer_phone: str) -> dict[str, Any] | None:
        async with Client(sheets_mcp) as client:
            res = await client.call_tool(
                "read_customer_last_order", {"customer_phone": customer_phone}
            )
            data = _extract_result(res)
            return dict(data) if isinstance(data, dict) else None

    async def list_orders(self, status: str | None = None) -> list[dict[str, Any]]:
        async with Client(sheets_mcp) as client:
            res = await client.call_tool("list_orders", {"status": status})
            data = _extract_result(res)
            return list(data) if isinstance(data, list) else []

    def ensure_sheets_schema(self) -> None:
        """Ensure the tenant-scoped sheets mirror schema and default seed rows exist."""
        self._sheets_backend._init_schema()
        self._sheets_backend.seed_defaults_if_empty()

    def set_order_status(
        self, order_id: str, new_status: str, *, only_from: str | None = None
    ) -> dict[str, Any] | None:
        """Transition an order status in the sheets mirror without exposing private backend state."""
        return self._sheets_backend.set_order_status(
            order_id, new_status, only_from=only_from
        )

    async def upsert_order(self, req: UpsertOrderRequest) -> dict[str, Any]:
        async with Client(sheets_mcp) as client:
            res = await client.call_tool("upsert_order", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def deduct_inventory_bom(self, req: DeductInventoryRequest) -> dict[str, Any]:
        async with Client(sheets_mcp) as client:
            res = await client.call_tool("deduct_inventory_bom", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def record_procurement_list_async(
        self,
        procurement_id: str,
        target_date: str,
        items: list[IngredientRequirement],
        estimated_cost_jod: float,
    ) -> dict[str, Any]:
        async with Client(sheets_mcp) as client:
            res = await client.call_tool(
                "record_procurement_list",
                {
                    "procurement_id": procurement_id,
                    "target_date": target_date,
                    "items": [i.model_dump() for i in items],
                    "estimated_cost_jod": estimated_cost_jod,
                },
            )
            return dict(_extract_result(res))

    def record_procurement_list(
        self,
        procurement_id: str,
        target_date: str,
        items: list[IngredientRequirement],
        estimated_cost_jod: float,
    ) -> dict[str, Any]:
        return self._sheets_backend.record_procurement_list(
            procurement_id=procurement_id,
            target_date=target_date,
            items=items,
            estimated_cost_jod=estimated_cost_jod,
        )

    async def list_oven_bookings(self) -> list[dict[str, Any]]:
        async with Client(calendar_mcp) as client:
            res = await client.call_tool("list_oven_bookings", {})
            data = _extract_result(res)
            return list(data) if isinstance(data, list) else []

    async def book_oven_slot(self, req: BookOvenSlotRequest) -> dict[str, Any]:
        async with Client(calendar_mcp) as client:
            res = await client.call_tool("book_oven_slot", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def cancel_oven_slot(self, order_id: str) -> bool:
        async with Client(calendar_mcp) as client:
            res = await client.call_tool("cancel_oven_slot", {"order_id": order_id})
            return bool(_extract_result(res))

    async def generate_arabic_pdf_invoice(self, req: GenerateInvoiceRequest) -> dict[str, Any]:
        async with Client(invoice_mcp) as client:
            res = await client.call_tool(
                "generate_arabic_pdf_invoice", {"request": req.model_dump()}
            )
            return dict(_extract_result(res))

    async def send_text_message(self, req: SendWhatsAppTextRequest) -> dict[str, Any]:
        async with Client(whatsapp_mcp) as client:
            res = await client.call_tool("send_text_message", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def send_interactive_approval_card(
        self, req: SendWhatsAppCardRequest
    ) -> dict[str, Any]:
        async with Client(whatsapp_mcp) as client:
            res = await client.call_tool(
                "send_interactive_approval_card", {"request": req.model_dump()}
            )
            return dict(_extract_result(res))

    async def send_document_media(self, req: SendWhatsAppDocumentRequest) -> dict[str, Any]:
        async with Client(whatsapp_mcp) as client:
            res = await client.call_tool("send_document_media", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def send_telegram_text(self, req: SendTelegramTextRequest) -> dict[str, Any]:
        async with Client(telegram_mcp) as client:
            res = await client.call_tool("send_text_message", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def send_telegram_document(self, req: SendTelegramDocumentRequest) -> dict[str, Any]:
        async with Client(telegram_mcp) as client:
            res = await client.call_tool("send_document", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def send_telegram_approval_card(self, req: SendTelegramCardRequest) -> dict[str, Any]:
        async with Client(telegram_mcp) as client:
            res = await client.call_tool("send_approval_card", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def finalize_telegram_approval_card(
        self, req: FinalizeTelegramCardRequest
    ) -> dict[str, Any]:
        async with Client(telegram_mcp) as client:
            res = await client.call_tool("finalize_approval_card", {"request": req.model_dump()})
            return dict(_extract_result(res))

    async def answer_telegram_callback(
        self, req: AnswerTelegramCallbackRequest
    ) -> dict[str, Any]:
        async with Client(telegram_mcp) as client:
            res = await client.call_tool("answer_callback", {"request": req.model_dump()})
            return dict(_extract_result(res))
