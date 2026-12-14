import waslaIcon from '../../assets/wasla-icon.png';
import { useLocale } from '../../lib/i18n';

export function LogoMark({ size = 36, className = '' }: { size?: number; className?: string }) {
  return (
    <img
      src={waslaIcon}
      alt="WASLA"
      width={size}
      height={size}
      className={`shrink-0 rounded-[22%] object-cover ring-1 ring-black/10 ${className}`}
      style={{ width: size, height: size }}
    />
  );
}

export function Logo({ light = false, showSub = true }: { light?: boolean; showSub?: boolean }) {
  const { locale } = useLocale();
  return (
    <span className="inline-flex items-center gap-3 select-none">
      <LogoMark
        size={38}
        className={light ? 'ring-white/15 shadow-sm' : 'ring-black/10 shadow-[0_4px_12px_-4px_rgb(17_16_14/0.35)]'}
      />
      <span className="flex flex-col leading-none">
        <span
          className={`text-[1.08rem] font-bold tracking-[0.14em] ${light ? 'text-cream' : 'text-ink'}`}
          dir="ltr"
        >
          WASLA
        </span>
        {showSub && (
          <span className={`mt-1 text-[11px] font-medium ${light ? 'text-brand-400/90' : 'text-muted'}`}>
            {locale === 'ar' ? 'وصلة للحلويات' : 'Sweet Shop Ops'}
          </span>
        )}
      </span>
    </span>
  );
}
