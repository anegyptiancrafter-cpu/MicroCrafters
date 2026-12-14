import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { LocaleSwitch } from '../components/ui/LocaleSwitch';
import { Logo, LogoMark } from '../components/ui/Logo';
import { useLocale } from '../lib/i18n';

export function AuthLayout({
  title,
  sub,
  children,
  footer,
}: {
  title: string;
  sub: string;
  children: ReactNode;
  footer: ReactNode;
}) {
  const { t } = useLocale();
  return (
    <div className="grid min-h-screen bg-cream lg:grid-cols-[1.05fr_0.95fr]">
      <main className="flex flex-col px-5 py-6 sm:px-10">
        <div className="flex items-center justify-between">
          <Link to="/" aria-label="WASLA">
            <Logo />
          </Link>
          <LocaleSwitch />
        </div>
        <div className="mx-auto flex w-full max-w-md flex-1 flex-col justify-center py-10">
          <h1 className="text-3xl font-bold text-ink">{title}</h1>
          <p className="mt-2 leading-7 text-body">{sub}</p>
          <div className="mt-8 rounded-2xl border border-line bg-white p-6 shadow-card sm:p-7">
            {children}
          </div>
          <p className="mt-6 text-center text-sm text-body">{footer}</p>
        </div>
      </main>

      <aside
        className="obsidian-grid relative hidden overflow-hidden border-s border-white/10 bg-espresso p-12 text-cream lg:flex lg:flex-col lg:justify-center"
        aria-hidden
      >
        <div className="relative mx-auto max-w-md">
          <LogoMark size={56} className="ring-white/15 shadow-lg" />
          <p className="mt-6 text-xs font-semibold tracking-[0.12em] text-brand-400 uppercase">
            {t('auth.side.eyebrow')}
          </p>
          <h2 className="mt-3 text-3xl font-bold leading-snug text-cream">
            {t('auth.side.title')}
          </h2>
          <ol className="mt-9 divide-y divide-white/10 border-y border-white/10">
            {(['auth.side.1', 'auth.side.2', 'auth.side.3'] as const).map((k, idx) => (
              <li key={k} className="flex items-start gap-4 py-4 text-cream/85">
                <span className="mt-0.5 font-mono text-xs font-semibold text-brand-400 tabular">
                  0{idx + 1}
                </span>
                <span className="text-[0.95rem] leading-7">{t(k)}</span>
              </li>
            ))}
          </ol>
        </div>
      </aside>
    </div>
  );
}
