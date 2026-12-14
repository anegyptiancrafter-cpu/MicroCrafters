import {
  ArrowLeft,
  ArrowRight,
  CalendarClock,
  FileText,
  Menu as MenuIcon,
  PackageCheck,
  ShieldCheck,
  X,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { PhoneDemo } from '../components/landing/PhoneDemo';
import { LocaleSwitch } from '../components/ui/LocaleSwitch';
import { Logo, LogoMark } from '../components/ui/Logo';
import { ButtonLink } from '../components/ui/ui';
import { useAuth } from '../lib/auth';
import type { Dict } from '../lib/dictionary';
import { useLocale } from '../lib/i18n';

function SectionHeader({
  eyebrow,
  title,
  sub,
  align = 'start',
}: {
  eyebrow: string;
  title: string;
  sub?: string;
  align?: 'start' | 'center';
}) {
  return (
    <div className={align === 'center' ? 'mx-auto max-w-2xl text-center' : 'max-w-2xl'}>
      <p className="inline-flex items-center gap-2.5 text-xs font-semibold tracking-[0.08em] text-brand-600 uppercase">
        <span className="h-px w-6 bg-brand-500" aria-hidden />
        {eyebrow}
      </p>
      <h2 className="mt-3 text-3xl font-bold leading-[1.2] text-ink md:text-[2.35rem]">{title}</h2>
      {sub && <p className="mt-3.5 text-base leading-8 text-body md:text-[1.06rem]">{sub}</p>}
    </div>
  );
}

export default function Landing() {
  const { t, dir, locale } = useLocale();
  const { user } = useAuth();
  const [open, setOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const Arrow = dir === 'rtl' ? ArrowLeft : ArrowRight;
  const cur = locale === 'ar' ? 'د.أ' : 'JOD';

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 10);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const links: { href: string; label: keyof Dict }[] = [
    { href: '#how', label: 'nav.how' },
    { href: '#features', label: 'nav.features' },
    { href: '#trust', label: 'nav.trust' },
  ];

  const problems: { num: string; title: keyof Dict; body: keyof Dict }[] = [
    { num: '01', title: 'problem.1.t', body: 'problem.1' },
    { num: '02', title: 'problem.2.t', body: 'problem.2' },
    { num: '03', title: 'problem.3.t', body: 'problem.3' },
  ];

  const steps: { num: string; title: keyof Dict; body: keyof Dict }[] = [
    { num: '01', title: 'how.s1.t', body: 'how.s1.b' },
    { num: '02', title: 'how.s2.t', body: 'how.s2.b' },
    { num: '03', title: 'how.s3.t', body: 'how.s3.b' },
    { num: '04', title: 'how.s4.t', body: 'how.s4.b' },
  ];

  const trust: (keyof Dict)[] = ['trust.1', 'trust.2', 'trust.3', 'trust.4'];

  return (
    <div className="min-h-screen bg-cream text-body">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:m-3 focus:rounded-lg focus:bg-white focus:p-3"
      >
        {t('skip')}
      </a>

      {/* Navigation */}
      <header
        className={`sticky top-0 z-40 transition-all duration-200 ${
          scrolled
            ? 'border-b border-line bg-cream/95 shadow-[0_1px_12px_-6px_rgb(17_16_14/0.12)] backdrop-blur-md'
            : 'border-b border-transparent bg-cream/80 backdrop-blur-sm'
        }`}
      >
        <div className="mx-auto flex h-[74px] max-w-6xl items-center justify-between px-5 sm:px-6">
          <Link to="/" aria-label="WASLA">
            <Logo />
          </Link>

          <nav className="hidden items-center gap-1 md:flex" aria-label="main">
            {links.map((l) => (
              <a
                key={l.href}
                href={l.href}
                className="rounded-lg px-3.5 py-2 text-[0.92rem] font-medium text-body transition-colors hover:bg-cream-2 hover:text-ink"
              >
                {t(l.label)}
              </a>
            ))}
          </nav>

          <div className="hidden items-center gap-2 md:flex">
            <LocaleSwitch />
            {user ? (
              <ButtonLink to="/dashboard" size="sm">
                {t('nav.dashboard')}
              </ButtonLink>
            ) : (
              <>
                <ButtonLink to="/login" variant="ghost" size="sm">
                  {t('nav.login')}
                </ButtonLink>
                <ButtonLink to="/signup" size="sm">
                  {t('nav.signup')}
                </ButtonLink>
              </>
            )}
          </div>

          <button
            className="grid size-10 place-items-center rounded-lg text-ink hover:bg-cream-2 md:hidden"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            aria-label={t('nav.menu')}
          >
            {open ? <X size={21} /> : <MenuIcon size={21} />}
          </button>
        </div>

        {open && (
          <div className="border-t border-line bg-cream px-5 pb-5 md:hidden">
            <nav className="flex flex-col py-2" aria-label="mobile">
              {links.map((l) => (
                <a
                  key={l.href}
                  href={l.href}
                  onClick={() => setOpen(false)}
                  className="rounded-lg px-2 py-3 font-medium text-ink"
                >
                  {t(l.label)}
                </a>
              ))}
            </nav>
            <div className="flex items-center gap-2">
              <LocaleSwitch />
              <ButtonLink
                to={user ? '/dashboard' : '/login'}
                variant="secondary"
                size="sm"
                className="flex-1"
              >
                {user ? t('nav.dashboard') : t('nav.login')}
              </ButtonLink>
              {!user && (
                <ButtonLink to="/signup" size="sm" className="flex-1">
                  {t('nav.signup')}
                </ButtonLink>
              )}
            </div>
          </div>
        )}
      </header>

      <main id="main">
        {/* Hero */}
        <section className="relative overflow-hidden">
          <div
            className="pointer-events-none absolute inset-x-0 top-0 -z-10 h-[560px] bg-[radial-gradient(52%_58%_at_18%_0%,rgb(246_226_190/0.45),transparent_72%)]"
            aria-hidden
          />
          <div className="mx-auto grid max-w-6xl items-center gap-14 px-5 pb-20 pt-10 sm:px-6 md:grid-cols-[1.12fr_0.88fr] md:pb-24 md:pt-14">
            <div className="reveal">
              <p className="inline-flex items-center gap-2.5 text-xs font-semibold tracking-[0.06em] text-brand-700">
                <span className="h-[2px] w-7 bg-brand-500" aria-hidden />
                {t('hero.badge')}
              </p>

              <h1 className="mt-5 text-[2.55rem] font-bold leading-[1.18] text-ink md:text-[3.6rem]">
                {t('hero.title.a')}
                <span className="mt-1 block text-brand-600">{t('hero.title.b')}</span>
              </h1>

              <p className="mt-6 max-w-xl text-[1.06rem] leading-8 text-body md:text-[1.12rem] md:leading-9">
                {t('hero.sub')}
              </p>

              <div className="mt-9 flex flex-wrap items-center gap-3">
                <ButtonLink to={user ? '/dashboard' : '/signup'} size="lg">
                  {user ? t('nav.dashboard') : t('hero.cta')}
                  <Arrow size={17} aria-hidden />
                </ButtonLink>
                <a
                  href="#how"
                  className="inline-flex h-12 items-center rounded-xl border border-line-strong bg-white px-5 text-[0.95rem] font-medium text-ink transition-colors hover:bg-cream-2"
                >
                  {t('hero.secondary')}
                </a>
              </div>

              <div className="mt-10 flex flex-wrap items-center gap-x-6 gap-y-2 border-t border-line pt-6 text-sm text-muted">
                {(['hero.p1', 'hero.p2', 'hero.p3'] as const).map((k, idx) => (
                  <span key={k} className="inline-flex items-center gap-2.5">
                    {idx > 0 && <span className="hidden h-3.5 w-px bg-line-strong sm:inline-block" aria-hidden />}
                    <span className="size-1.5 rounded-full bg-brand-500" aria-hidden />
                    <span className="text-body">{t(k)}</span>
                  </span>
                ))}
              </div>
            </div>

            <div className="reveal" style={{ animationDelay: '0.12s' }}>
              <PhoneDemo />
            </div>
          </div>
        </section>

        {/* Editorial Problem Contrast Strip */}
        <section className="border-y border-line bg-white">
          <div className="mx-auto max-w-6xl px-5 py-16 sm:px-6">
            <p className="text-xs font-semibold tracking-[0.08em] text-muted uppercase">
              {t('problem.eyebrow')}
            </p>
            <div className="mt-8 grid gap-10 md:grid-cols-3 md:gap-8">
              {problems.map((p) => (
                <div key={p.num} className="border-t border-line-strong pt-5">
                  <span className="text-xs font-semibold tracking-widest text-brand-600 tabular">
                    {p.num}
                  </span>
                  <h3 className="mt-2.5 text-lg font-semibold text-ink">{t(p.title)}</h3>
                  <p className="mt-2 text-[0.95rem] leading-7 text-body">{t(p.body)}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Workflow Process Rail */}
        <section id="how" className="mx-auto max-w-6xl scroll-mt-20 px-5 py-20 sm:px-6 md:py-24">
          <SectionHeader eyebrow={t('how.eyebrow')} title={t('how.title')} sub={t('how.sub')} />

          <ol className="mt-14 grid gap-6 md:grid-cols-4">
            {steps.map((s, idx) => (
              <li
                key={s.num}
                className="relative flex flex-col justify-between rounded-2xl border border-line bg-white p-6 shadow-card"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="inline-flex h-8 min-w-8 items-center justify-center rounded-lg bg-espresso px-2 text-xs font-semibold text-brand-400 tabular">
                      {s.num}
                    </span>
                    {idx < steps.length - 1 && (
                      <span className="hidden h-px flex-1 bg-line ms-3 md:block" aria-hidden />
                    )}
                  </div>
                  <h3 className="mt-5 text-[1.06rem] font-semibold text-ink">{t(s.title)}</h3>
                  <p className="mt-2.5 text-sm leading-7 text-body">{t(s.body)}</p>
                </div>
              </li>
            ))}
          </ol>
        </section>

        {/* Platform Capabilities — Editorial Bento Grid */}
        <section id="features" className="scroll-mt-20 border-y border-line bg-white py-20 md:py-24">
          <div className="mx-auto max-w-6xl px-5 sm:px-6">
            <SectionHeader
              eyebrow={t('feat.eyebrow')}
              title={t('feat.title')}
              sub={t('feat.sub')}
            />

            <div className="mt-12 grid gap-5 lg:grid-cols-12">
              {/* Large deterministic pricing card */}
              <article className="flex flex-col justify-between rounded-2xl border border-line bg-cream p-7 lg:col-span-7">
                <div>
                  <span className="text-xs font-semibold tracking-wider text-brand-700">
                    {t('bento.engine')}
                  </span>
                  <h3 className="mt-2 text-xl font-bold text-ink">{t('feat.math.t')}</h3>
                  <p className="mt-2 max-w-lg text-[0.95rem] leading-7 text-body">{t('feat.math.b')}</p>
                </div>

                <div className="mt-7 rounded-xl border border-line bg-white p-4 text-sm shadow-xs">
                  <div className="grid gap-2.5 sm:grid-cols-2">
                    <div className="flex items-center justify-between border-b border-line pb-2 sm:border-b-0 sm:border-e sm:pb-0 sm:pe-4">
                      <span className="text-muted">{t('bento.sub')}</span>
                      <span className="font-semibold text-ink tabular">30.00 {cur}</span>
                    </div>
                    <div className="flex items-center justify-between sm:ps-2">
                      <span className="text-muted">{t('bento.deliv')}</span>
                      <span className="font-semibold text-ink tabular">3.50 {cur}</span>
                    </div>
                  </div>
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3">
                    <span className="rounded-md bg-brand-50 px-2.5 py-1 text-xs font-semibold text-brand-700 tabular">
                      {t('bento.dep')}: 10.00 {cur}
                    </span>
                    <div className="flex items-baseline gap-2">
                      <span className="text-xs text-muted">{t('bento.tot')}</span>
                      <span className="text-lg font-bold text-ink tabular">33.50 {cur}</span>
                    </div>
                  </div>
                </div>
              </article>

              {/* Dark obsidian dialect card */}
              <article className="obsidian-grid flex flex-col justify-between rounded-2xl border border-espresso bg-espresso p-7 text-cream lg:col-span-5">
                <div>
                  <span className="text-xs font-semibold tracking-wider text-brand-400">
                    AR / EN · STT
                  </span>
                  <h3 className="mt-2 text-xl font-bold text-cream">{t('feat.dialect.t')}</h3>
                  <p className="mt-2 text-[0.95rem] leading-7 text-cream/75">{t('feat.dialect.b')}</p>
                </div>

                <div className="mt-7 space-y-3">
                  <p className="rounded-xl border border-white/10 bg-white/5 px-4 py-3 text-sm leading-6 text-cream/90">
                    {t('bento.quote')}
                  </p>
                  <div className="flex flex-wrap gap-2 text-xs">
                    {(['bento.tag1', 'bento.tag2', 'bento.tag3'] as const).map((k) => (
                      <span
                        key={k}
                        className="rounded-lg border border-brand-400/25 bg-brand-400/10 px-2.5 py-1 font-medium text-brand-400"
                      >
                        {t(k)}
                      </span>
                    ))}
                  </div>
                </div>
              </article>

              {/* Three crisp operational cards */}
              <article className="flex flex-col justify-between rounded-2xl border border-line bg-white p-6 lg:col-span-4">
                <div>
                  <CalendarClock size={20} className="text-brand-600" aria-hidden />
                  <h3 className="mt-4 text-lg font-semibold text-ink">{t('feat.oven.t')}</h3>
                  <p className="mt-2 text-sm leading-7 text-body">{t('feat.oven.b')}</p>
                </div>
                <div className="mt-6 border-t border-line pt-4">
                  <div className="flex gap-1.5" aria-hidden>
                    {[0, 1, 2, 3, 4, 5].map((u) => (
                      <span
                        key={u}
                        className={`h-2 flex-1 rounded-full ${u < 4 ? 'bg-brand-500' : 'bg-cream-2'}`}
                      />
                    ))}
                  </div>
                  <p className="mt-2 text-xs font-medium text-muted tabular">{t('bento.oven.cap')}</p>
                </div>
              </article>

              <article className="flex flex-col justify-between rounded-2xl border border-line bg-white p-6 lg:col-span-4">
                <div>
                  <PackageCheck size={20} className="text-brand-600" aria-hidden />
                  <h3 className="mt-4 text-lg font-semibold text-ink">{t('feat.stock.t')}</h3>
                  <p className="mt-2 text-sm leading-7 text-body">{t('feat.stock.b')}</p>
                </div>
                <div className="mt-6 space-y-2 border-t border-line pt-4 text-xs">
                  {[
                    [t('bento.stock.1'), '82%', 'bg-ok'],
                    [t('bento.stock.2'), '68%', 'bg-ok'],
                    [t('bento.stock.3'), '34%', 'bg-brand-500'],
                  ].map(([label, pct, tone]) => (
                    <div key={label} className="flex items-center gap-3">
                      <span className="w-28 truncate text-body">{label}</span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-cream-2">
                        <div className={`h-full rounded-full ${tone}`} style={{ width: pct }} />
                      </div>
                    </div>
                  ))}
                </div>
              </article>

              <article className="flex flex-col justify-between rounded-2xl border border-line bg-white p-6 lg:col-span-4">
                <div>
                  <FileText size={20} className="text-brand-600" aria-hidden />
                  <h3 className="mt-4 text-lg font-semibold text-ink">{t('feat.invoice.t')}</h3>
                  <p className="mt-2 text-sm leading-7 text-body">{t('feat.invoice.b')}</p>
                </div>
                <div className="mt-6 flex items-center justify-between border-t border-line pt-4 text-xs">
                  <span className="inline-flex items-center gap-1.5 font-medium text-ink">
                    <ShieldCheck size={15} className="text-ok" aria-hidden />
                    {t('feat.telegram.t')}
                  </span>
                  <span className="font-mono text-[11px] text-muted" dir="ltr">
                    SHA-256
                  </span>
                </div>
              </article>
            </div>
          </div>
        </section>

        {/* Governance & Sovereign Owner Control */}
        <section id="trust" className="obsidian-grid scroll-mt-20 bg-espresso py-20 text-cream md:py-24">
          <div className="mx-auto grid max-w-6xl items-start gap-12 px-5 sm:px-6 md:grid-cols-[0.9fr_1.1fr]">
            <div>
              <LogoMark size={52} className="ring-white/15 shadow-lg" />
              <p className="mt-6 inline-flex items-center gap-2.5 text-xs font-semibold tracking-[0.08em] text-brand-400 uppercase">
                <span className="h-px w-6 bg-brand-400" aria-hidden />
                {t('trust.eyebrow')}
              </p>
              <h2 className="mt-3 text-3xl font-bold leading-[1.2] text-cream md:text-[2.35rem]">
                {t('trust.title')}
              </h2>
              <p className="mt-4 text-base leading-8 text-cream/72">{t('trust.sub')}</p>
            </div>

            <ol className="divide-y divide-white/10 border-y border-white/10">
              {trust.map((k, idx) => (
                <li key={k} className="flex items-start gap-5 py-5">
                  <span className="mt-0.5 font-mono text-xs font-semibold text-brand-400 tabular">
                    0{idx + 1}
                  </span>
                  <span className="text-[0.98rem] leading-7 text-cream/88">{t(k)}</span>
                </li>
              ))}
            </ol>
          </div>
        </section>

        {/* Closing CTA */}
        <section className="mx-auto max-w-6xl px-5 py-20 sm:px-6 md:py-24">
          <div className="rounded-3xl border border-line bg-white px-6 py-14 text-center shadow-card sm:px-12">
            <p className="text-xs font-semibold tracking-[0.08em] text-brand-600 uppercase">
              {t('cta.eyebrow')}
            </p>
            <h2 className="mx-auto mt-3 max-w-2xl text-3xl font-bold leading-tight text-ink md:text-4xl">
              {t('cta.title')}
            </h2>
            <p className="mx-auto mt-4 max-w-xl text-base leading-8 text-body">{t('cta.sub')}</p>
            <div className="mt-8 flex justify-center">
              <ButtonLink to={user ? '/dashboard' : '/signup'} size="lg">
                {user ? t('nav.dashboard') : t('hero.cta')}
                <Arrow size={17} aria-hidden />
              </ButtonLink>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-line bg-white">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-5 py-8 text-sm text-muted sm:flex-row sm:px-6">
          <Logo showSub={false} />
          <p>{t('footer.note')}</p>
        </div>
      </footer>
    </div>
  );
}
