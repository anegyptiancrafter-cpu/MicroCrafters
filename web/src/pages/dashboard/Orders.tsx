import { CheckCircle2, ChevronDown, Download, Receipt, Send } from 'lucide-react';
import { useState } from 'react';
import { Badge, Button, Card, EmptyState, Spinner } from '../../components/ui/ui';
import { api, type Order } from '../../lib/api';
import { dateTime, money, num } from '../../lib/format';
import { useLocale } from '../../lib/i18n';
import { usePoll } from '../../lib/usePoll';

function Row({ o, onChanged }: { o: Order; onChanged: () => void }) {
  const { t, locale } = useLocale();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(false);
  const [resend, setResend] = useState<'idle' | 'busy' | 'ok' | 'fail'>('idle');
  const [dlBusy, setDlBusy] = useState(false);
  const [dlErr, setDlErr] = useState(false);
  const tone = o.status === 'confirmed' ? 'ok' : o.status === 'rejected' ? 'bad' : 'neutral';
  const label = o.status === 'confirmed' ? t('orders.confirmed') : o.status === 'completed' ? t('orders.completed') : o.status;
  const complete = async (e: React.MouseEvent) => {
    e.stopPropagation();
    setBusy(true); setErr(false);
    try { await api.completeOrder(o.order_id); onChanged(); } catch { setErr(true); } finally { setBusy(false); }
  };
  const resendInvoice = async (e: React.MouseEvent) => {
    e.stopPropagation();
    setResend('busy');
    try { await api.resendInvoice(o.order_id); setResend('ok'); } catch { setResend('fail'); }
  };
  const openInvoice = async (e: React.MouseEvent) => {
    e.stopPropagation();
    setDlBusy(true); setDlErr(false);
    try {
      const blob = await api.invoicePdf(o.order_id);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${o.order_id}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch {
      setDlErr(true);
    } finally {
      setDlBusy(false);
    }
  };
  return (
    <>
      <tr className="cursor-pointer border-t border-line hover:bg-cream/60" onClick={() => setOpen((v) => !v)}>
        <td className="px-5 py-3.5 text-muted" dir="ltr">{o.order_id}</td>
        <td className="px-3 py-3.5 font-medium text-ink">{o.customer_name || '-'}</td>
        <td className="hidden px-3 py-3.5 text-body md:table-cell">{o.delivery_mode === 'pickup' ? t('appr.pickup') : o.delivery_zone || t('appr.delivery')}</td>
        <td className="hidden px-3 py-3.5 text-muted sm:table-cell">{dateTime(o.created_at, locale)}</td>
        <td className="px-3 py-3.5">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={tone}>{label}</Badge>
            {o.status === 'confirmed' && (
              <Button size="sm" variant="secondary" disabled={busy} onClick={complete}>
                <CheckCircle2 size={15} aria-hidden />{t('orders.complete')}
              </Button>
            )}
          </div>
          {err && <p role="alert" className="mt-1 text-xs text-bad">{t('orders.complete.fail')}</p>}
        </td>
        <td className="px-3 py-3.5 font-semibold text-ink tabular">{money(o.pricing.total_jod, locale)}</td>
        <td className="px-3 py-3.5">
          <button className="grid size-8 place-items-center rounded-lg text-muted hover:bg-cream-2" aria-expanded={open} aria-label={t('orders.details')}><ChevronDown size={18} className={`transition-transform ${open ? 'rotate-180' : ''}`} /></button>
        </td>
      </tr>
      {open && (
        <tr className="bg-cream/60">
          <td colSpan={7} className="px-5 py-4">
            <ul className="mb-3 space-y-1 text-sm">
              {o.lines.map((l, i) => (
                <li key={i} className="flex justify-between gap-3"><span>{locale === 'ar' ? l.name_ar : l.name_en} × {num(l.quantity, locale, 2)}</span><span className="tabular">{money(l.line_total_jod, locale)}</span></li>
              ))}
            </ul>
            <div className="flex flex-wrap items-center justify-between gap-3 text-sm">
              <span className="text-muted">{t('appr.deposit')}: <b className="text-ink tabular">{money(o.pricing.deposit_required_jod, locale)}</b></span>
              {(o.status === 'confirmed' || o.status === 'completed') && (
                <span className="inline-flex items-center gap-2">
                  <Button size="sm" variant="secondary" disabled={resend === 'busy'} onClick={resendInvoice}>
                    <Send size={15} aria-hidden />{t('orders.resend')}
                  </Button>
                  {resend === 'ok' && <span className="text-xs text-ok">{t('orders.resend.ok')}</span>}
                  {resend === 'fail' && <span role="alert" className="text-xs text-bad">{t('orders.resend.fail')}</span>}
                </span>
              )}
              {o.invoice_url && (
                <span className="inline-flex items-center gap-2">
                  <Button size="sm" variant="secondary" disabled={dlBusy} onClick={openInvoice}>
                    <Download size={15} aria-hidden />{t('orders.invoice')}
                  </Button>
                  {dlErr && <span role="alert" className="text-xs text-bad">{t('orders.complete.fail')}</span>}
                </span>
              )}
            </div>
          </td>
        </tr>
      )}
    </>
  );
}

export default function Orders() {
  const { t } = useLocale();
  const { data, loading, reload } = usePoll(api.orders, 15000);
  if (loading && !data) return <div className="grid place-items-center py-24"><Spinner className="size-8" /></div>;
  const rows = data ?? [];
  return (
    <Card>
      {rows.length === 0 ? (
        <EmptyState icon={<Receipt size={22} />} title={t('orders.empty')} hint={t('orders.empty.h')} />
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-start text-sm">
            <thead>
              <tr className="text-start text-xs font-semibold text-muted">
                <th className="px-5 py-3.5 text-start">{t('orders.id')}</th>
                <th className="px-3 py-3.5 text-start">{t('appr.customer')}</th>
                <th className="hidden px-3 py-3.5 text-start md:table-cell">{t('orders.where')}</th>
                <th className="hidden px-3 py-3.5 text-start sm:table-cell">{t('orders.when')}</th>
                <th className="px-3 py-3.5 text-start">{t('orders.status')}</th>
                <th className="px-3 py-3.5 text-start">{t('appr.total')}</th>
                <th className="w-12" />
              </tr>
            </thead>
            <tbody>{rows.map((o) => <Row key={o.order_id} o={o} onChanged={() => void reload()} />)}</tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
