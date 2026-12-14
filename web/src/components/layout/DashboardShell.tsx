import {
  CalendarClock,
  ClipboardCheck,
  FlaskConical,
  LayoutDashboard,
  LogOut,
  Menu,
  Package,
  ReceiptText,
  X,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { NavLink, Navigate, Outlet, useLocation } from 'react-router-dom';
import { api } from '../../lib/api';
import { useAuth } from '../../lib/auth';
import type { Dict } from '../../lib/dictionary';
import { useLocale } from '../../lib/i18n';
import { usePoll } from '../../lib/usePoll';
import { LocaleSwitch } from '../ui/LocaleSwitch';
import { Logo } from '../ui/Logo';
import { Spinner } from '../ui/ui';

const nav: {
  to: string;
  end?: boolean;
  icon: typeof LayoutDashboard;
  label: keyof Dict;
  badge?: boolean;
}[] = [
  { to: '/dashboard', end: true, icon: LayoutDashboard, label: 'dash.nav.overview' },
  { to: '/dashboard/approvals', icon: ClipboardCheck, label: 'dash.nav.approvals', badge: true },
  { to: '/dashboard/orders', icon: ReceiptText, label: 'dash.nav.orders' },
  { to: '/dashboard/oven', icon: CalendarClock, label: 'dash.nav.oven' },
  { to: '/dashboard/inventory', icon: Package, label: 'dash.nav.inventory' },
  { to: '/dashboard/try', icon: FlaskConical, label: 'dash.nav.try' },
];

export default function DashboardShell() {
  const { t } = useLocale();
  const { user, loading, logout } = useAuth();
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  const pending = usePoll(api.approvals, 8000);

  useEffect(() => setOpen(false), [loc.pathname]);

  if (loading) {
    return (
      <div className="grid min-h-screen place-items-center bg-cream">
        <Spinner className="size-8" />
      </div>
    );
  }
  if (!user) return <Navigate to="/login" replace state={{ from: loc.pathname }} />;

  const count = pending.data?.length ?? 0;
  const current = nav.find((n) => (n.end ? loc.pathname === n.to : loc.pathname.startsWith(n.to)));

  const sidebar = (
    <div className="flex h-full flex-col border-e border-white/10 bg-espresso text-cream">
      <div className="flex h-[74px] items-center justify-between border-b border-white/8 px-5">
        <Logo light />
        <button
          className="grid size-9 place-items-center rounded-lg text-cream/70 hover:bg-white/10 lg:hidden"
          onClick={() => setOpen(false)}
          aria-label={t('nav.close')}
        >
          <X size={20} />
        </button>
      </div>

      <nav className="flex-1 space-y-1 px-3 py-4" aria-label="dashboard">
        {nav.map((n) => (
          <NavLink
            key={n.to}
            to={n.to}
            end={n.end}
            className={({ isActive }) =>
              `relative flex h-11 items-center gap-3 rounded-xl px-3.5 text-[0.93rem] font-medium transition-colors ${
                isActive
                  ? 'bg-white/10 text-cream ring-1 ring-inset ring-white/12'
                  : 'text-cream/68 hover:bg-white/6 hover:text-cream'
              }`
            }
          >
            {({ isActive }) => (
              <>
                {isActive && (
                  <span
                    className="absolute inset-y-2.5 start-0 w-[3px] rounded-full bg-brand-400"
                    aria-hidden
                  />
                )}
                <n.icon
                  size={18}
                  className={isActive ? 'text-brand-400' : 'text-cream/60'}
                  aria-hidden
                />
                <span className="flex-1">{t(n.label)}</span>
                {n.badge && count > 0 && (
                  <span className="grid min-w-6 place-items-center rounded-full bg-brand-400 px-1.5 py-0.5 text-[11px] font-bold text-espresso tabular">
                    {count}
                  </span>
                )}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      <div className="border-t border-white/8 p-4">
        <div className="flex items-center gap-3 rounded-xl border border-white/8 bg-white/4 p-3">
          <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-brand-400/18 text-sm font-bold text-brand-400 ring-1 ring-brand-400/25">
            {user.bakery_name.trim().charAt(0)}
          </span>
          <div className="min-w-0 flex-1 leading-tight">
            <p className="truncate text-sm font-semibold text-cream">{user.bakery_name}</p>
            <p className="mt-0.5 truncate text-xs text-cream/55">{user.owner_name}</p>
          </div>
          <button
            onClick={logout}
            className="grid size-8 place-items-center rounded-lg text-cream/60 transition-colors hover:bg-white/10 hover:text-cream cursor-pointer"
            aria-label={t('nav.logout')}
            title={t('nav.logout')}
          >
            <LogOut size={17} />
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-cream lg:grid lg:grid-cols-[264px_1fr]">
      <aside className="sticky top-0 hidden h-screen lg:block">{sidebar}</aside>
      {open && (
        <div className="fixed inset-0 z-50 lg:hidden" role="dialog" aria-modal="true">
          <div className="absolute inset-0 bg-black/55 backdrop-blur-[2px]" onClick={() => setOpen(false)} />
          <div className="absolute inset-y-0 start-0 w-[280px] shadow-pop">{sidebar}</div>
        </div>
      )}
      <div className="min-w-0">
        <header className="sticky top-0 z-30 flex h-[74px] items-center gap-3 border-b border-line bg-cream/95 px-4 backdrop-blur-md sm:px-8">
          <button
            className="grid size-10 place-items-center rounded-lg text-ink hover:bg-cream-2 lg:hidden"
            onClick={() => setOpen(true)}
            aria-label={t('nav.menu')}
          >
            <Menu size={21} />
          </button>
          <h1 className="flex-1 truncate text-xl font-bold text-ink">
            {current ? t(current.label) : ''}
          </h1>
          <LocaleSwitch />
        </header>
        <main className="mx-auto max-w-[1280px] px-4 py-6 sm:px-8 sm:py-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
