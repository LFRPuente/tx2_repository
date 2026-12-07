import { SITE } from '@/lib/config'

export function Header({ dateLabel, live }: { dateLabel: string; live: boolean }) {
  return (
    <header className="bg-navy text-navy-foreground">
      <div className="grid grid-cols-[1fr_auto] items-center gap-4 px-5 py-3 md:grid-cols-[1fr_auto_1fr]">
        <div className="flex items-center gap-3">
          <div className="flex size-10 shrink-0 items-center justify-center rounded-md bg-navy-foreground/10 font-sans text-sm font-bold tracking-wide">
            {SITE.logoText}
          </div>
          <div className="leading-tight">
            <p className="text-[11px] font-medium uppercase tracking-widest text-navy-muted">{SITE.company}</p>
            <p className="text-sm text-navy-foreground/90">{SITE.systemName}</p>
          </div>
        </div>

        <h1 className="order-last col-span-2 text-center text-xl font-semibold tracking-tight md:order-none md:col-span-1 md:text-2xl">
          {SITE.title}
        </h1>

        <div className="flex items-center justify-end gap-3">
          <span className="flex items-center gap-1.5 font-mono text-xs font-bold tracking-widest">
            <span
              className={live ? 'size-2 animate-pulse rounded-full bg-live' : 'size-2 rounded-full bg-navy-muted'}
              aria-hidden="true"
            />
            <span className={live ? 'text-live' : 'text-navy-muted'}>{live ? 'LIVE' : 'OFFLINE'}</span>
          </span>
          <span className="hidden rounded-full bg-navy-foreground/10 px-3 py-1 font-mono text-xs text-navy-foreground/80 sm:inline">
            {SITE.version} · {dateLabel}
          </span>
        </div>
      </div>
    </header>
  )
}
