// Typed client for the WASLA FastAPI server. All calls go through one place.

const TOKEN_KEY = 'microcraft.token';

export const tokenStore = {
  get(): string | null { try { return localStorage.getItem(TOKEN_KEY); } catch { return null; } },
  set(t: string) { try { localStorage.setItem(TOKEN_KEY, t); } catch { /* ignore */ } },
  clear() { try { localStorage.removeItem(TOKEN_KEY); } catch { /* ignore */ } },
};

export class ApiError extends Error {
  constructor(public status: number, public code: string) {
    super(code);
  }
}

async function request<T>(path: string, init: RequestInit = {}, auth = true): Promise<T> {
  const headers = new Headers(init.headers);
  if (!(init.body instanceof FormData) && init.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const token = tokenStore.get();
  if (auth && token) headers.set('Authorization', `Bearer ${token}`);
  let res: Response;
  try {
    res = await fetch(path, { cache: 'no-store', ...init, headers });
  } catch {
    throw new ApiError(0, 'network');
  }
  if (!res.ok) {
    let code = `http_${res.status}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === 'string') code = body.detail;
    } catch { /* non-JSON error body */ }
    throw new ApiError(res.status, code);
  }
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export interface User { user_id: string; email: string; owner_name: string; bakery_name: string; created_at: string }
export interface AuthResult { token: string; user: User }

export interface OrderLine {
  item_id: string; name_ar: string; name_en: string; quantity: number; unit: string;
  unit_price_jod: number; line_total_jod: number; inscription?: string | null;
}
export interface Pricing {
  subtotal_jod: number; delivery_fee_jod: number; total_jod: number;
  deposit_required_jod: number; deposit_reason: string; remaining_jod: number;
}
export interface IngredientNeed {
  ingredient_id: string; name_ar: string; name_en: string; unit: string;
  required_qty: number; available_qty: number; shortage_qty: number;
}
export interface ApprovalCard {
  approval_id: string; thread_id: string; channel: string; card_type: 'order' | 'escalation';
  status: 'pending' | 'approved' | 'rejected'; summary_ar: string; customer_name: string;
  delivery_mode: 'delivery' | 'pickup' | null; delivery_zone: string | null; delivery_address: string | null;
  lines: OrderLine[]; pricing: Pricing | null;
  inventory: { sufficient: boolean; shortages: IngredientNeed[]; procurement_cost_jod: number } | null;
  oven_slot: { slot_start: string; slot_end: string; available: boolean; conflict_reason: string | null } | null;
  slot_conflict?: boolean; slot_conflict_reason?: string | null;
  notes: string | null; created_at: string;
}
export interface Order {
  order_id: string; customer_name: string; status: string; delivery_mode: string;
  delivery_zone: string | null; slot_start: string | null; lines: OrderLine[]; pricing: Pricing;
  invoice_url: string | null; created_at: string;
}
export interface OvenBooking {
  event_id: string; order_id: string; customer_name: string; slot_start: string; slot_end: string;
  required_units: number; summary: string; status: string;
}
export interface InventoryRow {
  ingredient_id: string; name_ar: string; name_en: string; unit: string; available_qty: number;
  reorder_threshold: number; unit_cost_jod: number; status: 'ok' | 'low' | 'out';
}
export interface Summary {
  pending_approvals: number; orders_today: number; revenue_today_jod: number; revenue_7d_jod: number;
  orders_total: number; deposits_due_jod: number; low_stock_count: number; oven_bookings_today: number;
  series_7d: { date: string; revenue_jod: number; orders: number }[];
  top_items: { item_id: string; name_ar: string; qty: number; revenue: number }[];
}
export interface Health { status: string; llm_configured: boolean; llm_model: string; telegram_configured: boolean; pending_approvals: number }
export interface MenuItem { item_id: string; name_ar: string; name_en: string; category: string; unit: string; price_jod: number }
export interface TurnResult {
  thread_id: string; reply: string; transcript?: string | null; approval_card?: ApprovalCard | null;
  tool_calls: { name: string }[]; latency_ms: number;
}

export interface AssistantResult { reply: string; transcript?: string | null; latency_ms: number }
export type AssistantTurn = { role: 'user' | 'assistant'; text: string };

export const api = {
  signup: (body: { bakery_name: string; owner_name: string; email: string; password: string }) =>
    request<AuthResult>('/api/auth/signup', { method: 'POST', body: JSON.stringify(body) }, false),
  login: (body: { email: string; password: string }) =>
    request<AuthResult>('/api/auth/login', { method: 'POST', body: JSON.stringify(body) }, false),
  me: () => request<User>('/api/auth/me'),
  health: () => request<Health>('/health', {}, false),
  menu: () => request<MenuItem[]>('/api/dashboard/menu', {}, false),
  summary: () => request<Summary>('/api/dashboard/summary'),
  inventory: () => request<InventoryRow[]>('/api/dashboard/inventory'),
  approvals: () => request<ApprovalCard[]>('/api/dashboard/approvals'),
  decide: (id: string, action: 'approve' | 'reject', reason?: string, slot_start?: string, force_override?: boolean) =>
    request<Record<string, unknown>>(`/api/dashboard/approvals/${encodeURIComponent(id)}/decision`, {
      method: 'POST', body: JSON.stringify({ action, reason, slot_start, force_override }),
    }),
  orders: () => request<Order[]>('/api/dashboard/orders'),
  telegramLink: () => request<{ code: string; bot_username: string | null; url: string | null }>('/api/dashboard/telegram-link'),
  telegramOwnerLink: () =>
    request<{ code: string; deep_link_command: string; bot_username: string | null; url: string | null; expires_in_seconds: number }>(
      '/api/dashboard/telegram-owner-link',
      { method: 'POST' },
    ),
  completeOrder: (id: string) =>
    request<Order>(`/api/dashboard/orders/${encodeURIComponent(id)}/complete`, { method: 'POST' }),
  invoicePdf: async (id: string): Promise<Blob> => {
    const headers = new Headers();
    const token = tokenStore.get();
    if (token) headers.set('Authorization', `Bearer ${token}`);
    const res = await fetch(`/api/dashboard/orders/${encodeURIComponent(id)}/invoice`, {
      cache: 'no-store',
      headers,
    });
    if (!res.ok) throw new ApiError(res.status, `http_${res.status}`);
    return res.blob();
  },
  resendInvoice: (id: string) =>
    request<{ status: string }>(`/api/dashboard/orders/${encodeURIComponent(id)}/resend-invoice`, { method: 'POST' }),
  oven: () => request<OvenBooking[]>('/api/dashboard/oven'),
  chat: (text: string, threadId?: string) =>
    request<TurnResult>('/api/dashboard/chat', { method: 'POST', body: JSON.stringify({ text, thread_id: threadId }) }),
  voice: (blob: Blob, threadId?: string) => {
    const fd = new FormData();
    fd.append('audio_file', blob, 'voice.webm');
    if (threadId) fd.append('thread_id', threadId);
    return request<TurnResult>('/api/dashboard/voice', { method: 'POST', body: fd });
  },
  assistant: (text: string, history: AssistantTurn[]) =>
    request<AssistantResult>('/api/dashboard/assistant', { method: 'POST', body: JSON.stringify({ text, history }) }),
  assistantVoice: (blob: Blob, history: AssistantTurn[]) => {
    const fd = new FormData();
    fd.append('audio_file', blob, 'voice.webm');
    fd.append('history', JSON.stringify(history));
    return request<AssistantResult>('/api/dashboard/assistant/voice', { method: 'POST', body: fd });
  },
  resetThread: (id: string) => request<{ status: string }>(`/api/dashboard/threads/${encodeURIComponent(id)}/reset`, { method: 'POST' }),
};
