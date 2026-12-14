import { Check, CheckCircle2, Mic, RotateCcw, X, XCircle } from 'lucide-react';
import { useState } from 'react';
import { useLocale } from '../../lib/i18n';
import { LogoMark } from '../ui/Logo';

const bars = [6, 13, 9, 19, 12, 23, 15, 10, 21, 13, 8, 17, 22, 12, 7, 15, 19, 9, 12, 6];

type Scenario = 'sweets' | 'cake';
type Decision = 'pending' | 'approved' | 'rejected';

/** Interactive preview of WASLA's Telegram voice-to-order and owner HITL approval flow. */
export function PhoneDemo() {
  const { t, locale } = useLocale();
  const [scenario, setScenario] = useState<Scenario>('sweets');
  const [decision, setDecision] = useState<Decision>('pending');
  const cur = locale === 'ar' ? 'د.أ' : 'JOD';

  const switchScenario = (next: Scenario) => {
    setScenario(next);
    setDecision('pending');
  };

  return (
    <div className="relative mx-auto w-full max-w-[368px]" aria-label={t('demo.aria')}>
      {/* Scenario switcher */}
      <div className="mb-3 flex justify-center">
        <div className="inline-flex rounded-xl border border-line bg-white p-1 shadow-xs" role="tablist">
          {([
            ['sweets', t('demo.tab1')],
            ['cake', t('demo.tab2')],
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={scenario === key}
              onClick={() => switchScenario(key)}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                scenario === key
                  ? 'bg-espresso text-cream shadow-xs'
                  : 'text-muted hover:text-ink'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Obsidian device frame */}
      <div className="overflow-hidden rounded-[2rem] border-[6px] border-espresso bg-[#f4f0e8] shadow-pop ring-1 ring-black/10">
        {/* Top bar */}
        <div className="flex items-center justify-between bg-espresso px-4 py-3 text-cream">
          <div className="flex items-center gap-2.5">
            <LogoMark size={32} className="ring-white/15" />
            <div className="leading-tight">
              <p className="text-[13px] font-semibold tracking-wide">{t('demo.bot')}</p>
              <p className="mt-0.5 text-[11px] text-brand-400/90">{t('demo.online')}</p>
            </div>
          </div>
          <span className="rounded-md border border-white/10 bg-white/5 px-2 py-0.5 text-[10px] font-medium tracking-wider text-cream/70" dir="ltr">
            HITL
          </span>
        </div>

        {/* Thread body */}
        <div className="flex flex-col gap-2.5 px-3.5 py-4 text-[12.5px] leading-6">
          {/* Customer voice bubble */}
          <div className="ms-auto flex max-w-[88%] items-center gap-2.5 rounded-2xl rounded-ee-sm bg-espresso px-3 py-2 text-cream shadow-xs">
            <span className="grid size-7 shrink-0 place-items-center rounded-full bg-brand-400/20 text-brand-400">
              <Mic size={14} aria-hidden />
            </span>
            <div className="flex h-6 items-center gap-[2px]" dir="ltr" aria-hidden>
              {bars.map((h, i) => (
                <span
                  key={i}
                  className="w-[2.5px] rounded-full bg-brand-400/85"
                  style={{
                    height: h,
                    animation: `wave 1.${(i % 5) + 3}s ease-in-out ${i * 0.06}s infinite`,
                    transformOrigin: 'center',
                  }}
                />
              ))}
            </div>
            <span className="text-[11px] text-cream/65 tabular" dir="ltr">
              {scenario === 'sweets' ? '0:08' : '0:11'}
            </span>
          </div>

          {/* Dialect transcript */}
          <p className="ms-auto max-w-[90%] rounded-xl border border-line bg-white/80 px-3 py-1.5 text-[11.5px] leading-5 text-body">
            {scenario === 'sweets' ? t('demo.transcript') : t('demo.cake.transcript')}
          </p>

          {/* Deterministic quote bubble */}
          <div className="max-w-[94%] rounded-2xl rounded-es-sm border border-line bg-white px-3.5 py-3 shadow-xs">
            <p className="font-medium text-ink">{t('demo.reply')}</p>
            {scenario === 'sweets' ? (
              <div className="mt-2 space-y-1.5 border-t border-line pt-2 text-[12px]">
                <div className="flex justify-between gap-2">
                  <span className="text-body">{t('demo.line1')}</span>
                  <span className="font-medium text-ink tabular">15.00 {cur}</span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-body">{t('demo.line2')}</span>
                  <span className="font-medium text-ink tabular">11.00 {cur}</span>
                </div>
                <div className="flex justify-between gap-2 text-muted">
                  <span>{t('demo.delivery')}</span>
                  <span className="tabular">3.50 {cur}</span>
                </div>
                <div className="flex justify-between gap-2 border-t border-line pt-1.5 font-semibold text-ink">
                  <span>{t('demo.total')}</span>
                  <span className="tabular">29.50 {cur}</span>
                </div>
              </div>
            ) : (
              <div className="mt-2 space-y-1.5 border-t border-line pt-2 text-[12px]">
                <div className="flex justify-between gap-2">
                  <span className="text-body">{t('demo.cake.line1')}</span>
                  <span className="font-medium text-ink tabular">32.00 {cur}</span>
                </div>
                <p className="rounded-lg bg-cream px-2.5 py-1 text-[11px] text-muted">
                  {t('demo.cake.note')}
                </p>
                <div className="flex justify-between gap-2 text-muted">
                  <span>{t('demo.cake.pickup')}</span>
                  <span className="tabular">0.00 {cur}</span>
                </div>
                <div className="flex justify-between gap-2 text-brand-700">
                  <span>{t('demo.deposit')}</span>
                  <span className="font-semibold tabular">9.50 {cur}</span>
                </div>
                <div className="flex justify-between gap-2 border-t border-line pt-1.5 font-semibold text-ink">
                  <span>{t('demo.total')}</span>
                  <span className="tabular">32.00 {cur}</span>
                </div>
              </div>
            )}
          </div>

          {/* Interactive Owner Approval Card */}
          <div className="mt-1 rounded-2xl border border-line-strong bg-white p-3 shadow-xs">
            {decision === 'pending' ? (
              <>
                <div className="flex items-center justify-between gap-2">
                  <p className="text-[12px] font-semibold text-ink">{t('demo.ownerCard')}</p>
                  <span className="size-2 rounded-full bg-brand-500" aria-hidden />
                </div>
                <p className="mt-0.5 text-[11.5px] text-muted">{t('demo.ownerLine')}</p>
                <div className="mt-2.5 flex gap-2">
                  <button
                    type="button"
                    onClick={() => setDecision('approved')}
                    className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-ok py-1.5 text-[12px] font-semibold text-white transition-colors hover:bg-[#24593e] cursor-pointer"
                  >
                    <Check size={13} aria-hidden />
                    {t('demo.approve')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setDecision('rejected')}
                    className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-bad/25 bg-white py-1.5 text-[12px] font-semibold text-bad transition-colors hover:bg-bad-bg cursor-pointer"
                  >
                    <X size={13} aria-hidden />
                    {t('demo.reject')}
                  </button>
                </div>
              </>
            ) : (
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-start gap-2">
                  {decision === 'approved' ? (
                    <CheckCircle2 size={17} className="mt-0.5 shrink-0 text-ok" aria-hidden />
                  ) : (
                    <XCircle size={17} className="mt-0.5 shrink-0 text-bad" aria-hidden />
                  )}
                  <div>
                    <p className={`text-[12px] font-semibold ${decision === 'approved' ? 'text-ok' : 'text-bad'}`}>
                      {decision === 'approved' ? t('demo.approved.title') : t('demo.rejected.title')}
                    </p>
                    <p className="mt-0.5 text-[11px] leading-5 text-muted">
                      {decision === 'approved' ? t('demo.approved.sub') : t('demo.rejected.sub')}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setDecision('pending')}
                  className="grid size-7 shrink-0 place-items-center rounded-lg border border-line text-muted transition-colors hover:bg-cream hover:text-ink cursor-pointer"
                  title={t('demo.replay')}
                  aria-label={t('demo.replay')}
                >
                  <RotateCcw size={13} aria-hidden />
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
