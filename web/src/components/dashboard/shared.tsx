import { Check, MapPin, Store, X } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api, ApiError, type ApprovalCard } from '../../lib/api';
import { dateTime, money, num } from '../../lib/format';
import { useLocale } from '../../lib/i18n';
import { Badge, Button } from '../ui/ui';

export function StatCard({ label, value, hint, tone = 'neutral', icon }: { label: string; value: string; hint?: string; tone?: 'neutral' | 'brand' | 'bad'; icon: React.ReactNode }) {
  const ring =
    tone === 'brand'
      ? 'bg-brand-50 text-brand-700 ring-1 ring-inset ring-brand-100'
      : tone === 'bad'
        ? 'bg-bad-bg text-bad'
        : 'bg-cream-2 text-body';
  return (
    <div className="rounded-[var(--radius-card)] border border-line bg-white p-5 shadow-card">
      <div className="flex items-center justify-between">
        <p className="text-sm font-medium text-muted">{label}</p>
        <span className={`grid size-9 place-items-center rounded-xl ${ring}`}>{icon}</span>
      </div>
      <p className="mt-3.5 text-[1.85rem] font-bold leading-none text-ink tabular">{value}</p>
      {hint && <p className="mt-2 text-xs text-muted">{hint}</p>}
    </div>
  );
}

export function ApprovalItem({ card, onDone, compact = false }: { card: ApprovalCard; onDone: () => void; compact?: boolean }) {
  const { t, locale } = useLocale();
  const [busy, setBusy] = useState<'approve' | 'reject' | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [ovenFull, setOvenFull] = useState<{ next: string | null } | null>(null);
  const [editedSlot, setEditedSlot] = useState<string>(
    card.oven_slot?.slot_start ? card.oven_slot.slot_start.slice(0, 16) : '',
  );
  const slotConflict = Boolean(card.slot_conflict || (card.oven_slot && !card.oven_slot.available));
  const conflictReason = card.slot_conflict_reason || card.oven_slot?.conflict_reason || null;

  async function decide(action: 'approve' | 'reject', slot?: string, forceOverride = false) {
    setBusy(action);
    setError(null);
    try {
      await api.decide(
        card.approval_id,
        action,
        action === 'reject' && ovenFull ? t('appr.ovenReason') : undefined,
        slot,
        forceOverride || undefined,
      );
      onDone();
    } catch (e) {
      if (e instanceof ApiError && e.code.startsWith('oven_full')) {
        const next = e.code.split(':').slice(1).join(':');
        setOvenFull({ next: next && next !== 'None' ? next : null });
        setError(t('appr.ovenFull'));
      } else {
        setError(e instanceof ApiError && e.status === 409 ? t('appr.already') : t('err.generic'));
        if (e instanceof ApiError && e.status === 409) onDone();
      }
    } finally {
      setBusy(null);
    }
  }

  function toOffsetIso(localVal: string): string | undefined {
    if (!localVal) return undefined;
    const base = card.oven_slot?.slot_start ?? '';
    const tzMatch = base.match(/([+-]\d{2}:\d{2}|Z)$/);
    const suffix = tzMatch ? tzMatch[1] : '+03:00';
    return localVal.length === 16 ? `${localVal}:00${suffix}` : localVal;
  }

  const name = (l: { name_ar: string; name_en: string }) => (locale === 'ar' ? l.name_ar : l.name_en);
  const short = card.inventory && card.inventory.shortages.length > 0;

  return (
    <article className="rounded-2xl border border-line bg-white p-5 shadow-card">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <span className="grid size-10 place-items-center rounded-full bg-brand-50 font-bold text-brand-700">{(card.customer_name || '?').trim().charAt(0)}</span>
          <div className="leading-tight">
            <p className="font-semibold text-ink">{card.customer_name || t('appr.customer')}</p>
            <p className="text-xs text-muted">{dateTime(card.created_at, locale)} · {card.channel}</p>
          </div>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {card.card_type === 'escalation' && <Badge tone="warn">{t('appr.escalation')}</Badge>}
          {slotConflict && <Badge tone="warn">{t('appr.slotConflictBanner')}</Badge>}
          {short ? <Badge tone="warn">{t('appr.shortage')}</Badge> : card.inventory && <Badge tone="ok">{t('appr.stockOk')}</Badge>}
        </div>
      </div>

      {card.lines.length > 0 && (
        <ul className="mt-4 divide-y divide-line rounded-xl border border-line">
          {card.lines.map((l, i) => (
            <li key={`${l.item_id}-${i}`} className="flex items-center justify-between gap-3 px-4 py-2.5 text-sm">
              <span className="text-ink">{name(l)} <span className="text-muted">× {num(l.quantity, locale, 2)}</span></span>
              <span className="whitespace-nowrap tabular">{money(l.line_total_jod, locale)}</span>
            </li>
          ))}
        </ul>
      )}

      {!compact && (
        <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2">
          <div className="flex items-start gap-2">
            {card.delivery_mode === 'pickup' ? <Store size={16} className="mt-0.5 text-muted" aria-hidden /> : <MapPin size={16} className="mt-0.5 text-muted" aria-hidden />}
            <div>
              <dt className="text-muted">{card.delivery_mode === 'pickup' ? t('appr.pickup') : t('appr.delivery')}</dt>
              <dd className="text-ink">{[card.delivery_zone, card.delivery_address].filter(Boolean).join(' - ') || '-'}</dd>
            </div>
          </div>
          {card.oven_slot && (
            <div>
              <dt className="text-muted">{t('appr.slot')}</dt>
              <dd className="text-ink">{dateTime(card.oven_slot.slot_start, locale)} {card.oven_slot.available ? '' : `(${t('appr.slotBusy')})`}</dd>
            </div>
          )}
        </dl>
      )}

      {short && !compact && (
        <p className="mt-3 rounded-xl bg-warn-bg px-3.5 py-2.5 text-sm text-warn">
          {t('appr.missing')}: {card.inventory!.shortages.map((s) => `${name(s)} (${num(s.shortage_qty, locale, 2)} ${s.unit})`).join('، ')}
        </p>
      )}

      {card.pricing && (
        <div className="mt-4 flex flex-wrap items-end justify-between gap-3 border-t border-line pt-4">
          <div className="text-sm text-muted">
            {card.pricing.deposit_required_jod > 0 && (
              <p>{t('appr.deposit')}: <span className="font-semibold text-ink tabular">{money(card.pricing.deposit_required_jod, locale)}</span></p>
            )}
            <p>{t('appr.delivery.fee')}: <span className="tabular">{money(card.pricing.delivery_fee_jod, locale)}</span></p>
          </div>
          <div className="text-end">
            <p className="text-xs text-muted">{t('appr.total')}</p>
            <p className="text-2xl font-bold text-ink tabular">{money(card.pricing.total_jod, locale)}</p>
          </div>
        </div>
      )}

      {slotConflict && (
        <div role="alert" className="mt-3 rounded-xl bg-warn-bg px-3.5 py-2.5 text-sm text-warn">
          <p className="font-semibold">{t('appr.slotConflictBanner')}</p>
          {conflictReason && <p className="mt-0.5 text-xs">{conflictReason}</p>}
        </div>
      )}

      {error && <p role="alert" className="mt-3 text-sm text-bad">{error}</p>}
      <div className="mt-4 flex flex-wrap gap-2.5">
        <Button
          className={slotConflict ? 'flex-1 bg-amber-600 hover:bg-amber-700 shadow-none' : 'flex-1 bg-ok hover:bg-[#23593e] shadow-none'}
          onClick={() => decide('approve', undefined, slotConflict)}
          disabled={busy !== null}
        >
          <Check size={17} aria-hidden />
          {busy === 'approve' ? '...' : slotConflict ? t('appr.forceOverride') : t('appr.approve')}
        </Button>
        <Button variant="danger" className="flex-1" onClick={() => decide('reject')} disabled={busy !== null}>
          <X size={18} aria-hidden />{busy === 'reject' ? '...' : t('appr.reject')}
        </Button>
      </div>
      {(slotConflict || ovenFull) && !compact && (
        <div className="mt-2.5 flex flex-wrap items-center gap-2 rounded-xl border border-line bg-cream-2/60 p-2.5">
          <label className="text-xs font-medium text-muted" htmlFor={`slot-${card.approval_id}`}>{t('appr.editSlot')}</label>
          <input
            id={`slot-${card.approval_id}`}
            type="datetime-local"
            value={editedSlot}
            onChange={(e) => setEditedSlot(e.target.value)}
            className="min-w-0 flex-1 rounded-lg border border-line bg-white px-2.5 py-1.5 text-sm text-ink"
          />
          <Button
            variant="secondary"
            onClick={() => decide('approve', toOffsetIso(editedSlot), false)}
            disabled={busy !== null || !editedSlot}
          >
            {t('appr.applyEditedSlot')}
          </Button>
        </div>
      )}
      {ovenFull && !slotConflict && (
        <Button
          variant="secondary"
          className="mt-2.5 w-full border-amber-300 text-amber-800 hover:bg-amber-50"
          onClick={() => decide('approve', undefined, true)}
          disabled={busy !== null}
        >
          {t('appr.forceOverride')}
        </Button>
      )}
      {ovenFull?.next && (
        <Button variant="secondary" className="mt-2.5 w-full" onClick={() => decide('approve', ovenFull.next!)} disabled={busy !== null}>
          {t('appr.useNextSlot')} {dateTime(ovenFull.next, locale)}
        </Button>
      )}
      {compact && <Link to="/dashboard/approvals" className="mt-3 block text-center text-sm font-medium text-brand-600 hover:underline">{t('appr.details')}</Link>}
    </article>
  );
}

export function BarChart({ data, locale, label }: { data: { key: string; label: string; value: number }[]; locale: 'ar' | 'en'; label: string }) {
  const max = Math.max(1, ...data.map((d) => d.value));
  const H = 150;
  return (
    <figure aria-label={label}>
      <div className="flex items-end gap-2.5 sm:gap-4" style={{ height: H + 28 }} dir="ltr">
        {data.map((d) => {
          const h = Math.max(d.value > 0 ? 6 : 2, Math.round((d.value / max) * H));
          return (
            <div key={d.key} className="group flex flex-1 flex-col items-center justify-end gap-1.5">
              <span className="text-[11px] font-semibold text-ink opacity-0 transition-opacity group-hover:opacity-100 tabular">{num(d.value, locale, 1)}</span>
              <div className={`w-full max-w-11 rounded-t-lg transition-all ${d.value > 0 ? 'bg-brand-500' : 'bg-line'}`} style={{ height: h }} title={`${d.label}: ${num(d.value, locale, 2)}`} />
              <span className="text-xs text-muted">{d.label}</span>
            </div>
          );
        })}
      </div>
    </figure>
  );
}
