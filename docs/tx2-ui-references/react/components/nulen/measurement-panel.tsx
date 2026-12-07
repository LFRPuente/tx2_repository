import { STATUS_RULES } from '@/lib/config'
import { formatCutNumber, formatFt, formatLongDate, formatTime, summarizeCut } from '@/lib/measurement'
import type { Cut } from '@/lib/types'
import { cn } from '@/lib/utils'
import { PiecesTable } from './pieces-table'

function CountPill({ children, className }: { children: React.ReactNode; className?: string }) {
  return <span className={cn('rounded-full px-2.5 py-1 text-xs font-medium', className)}>{children}</span>
}

function Stat({ label, value, unit }: { label: string; value: string; unit?: string }) {
  return (
    <div className="flex flex-col gap-0.5">
      <dt className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">{label}</dt>
      <dd className="font-mono text-xl font-bold">
        {value}
        {unit && <span className="ml-1.5 text-xs font-normal text-muted-foreground">{unit}</span>}
      </dd>
    </div>
  )
}

export function MeasurementPanel({ cut }: { cut: Cut }) {
  const summary = summarizeCut(cut)
  const time = formatTime(cut.measuredAt)

  return (
    <section className="flex flex-col gap-4 rounded-2xl border border-border bg-card p-5" aria-labelledby="measurement-title" aria-live="polite">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-widest text-muted-foreground">Current measurement</p>
          <h2 id="measurement-title" className="text-xl font-semibold tracking-tight">
            Cut {formatCutNumber(cut.number)}{' '}
            <span className="font-mono text-sm font-normal text-muted-foreground">({time})</span>
          </h2>
          <p className="text-sm text-muted-foreground">
            Measured {formatLongDate(cut.measuredAt)} · Shift {cut.shift}
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <CountPill className="bg-muted text-foreground">{summary.pieceCount} pieces</CountPill>
          <CountPill className="bg-ok-soft text-ok">{summary.ok} OK</CountPill>
          <CountPill className="bg-review-soft text-review">{summary.review} Review</CountPill>
          <CountPill className="bg-rejected-soft text-rejected">{summary.rejected} Rejected</CountPill>
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-4 rounded-xl border border-border bg-muted px-4 py-3 sm:grid-cols-4">
        <Stat label="Target" value={formatFt(cut.targetFt)} unit="ft" />
        <Stat label="Tolerance" value={`± ${formatFt(cut.toleranceFt)}`} unit="ft" />
        <Stat label="Order" value={cut.order} />
        <Stat label="Heat" value={cut.heat} />
      </dl>

      <div className="overflow-x-auto">
        <PiecesTable cut={cut} variant="live" />
      </div>

      <div className="mt-auto flex flex-col gap-2 pt-2 text-xs text-muted-foreground">
        <ul className="flex flex-wrap gap-x-4 gap-y-1">
          <li className="flex items-center gap-1.5">
            <span className="size-2 rounded-sm bg-ok" aria-hidden="true" />
            OK · gap under {formatFt(STATUS_RULES.okMaxGapFt)} ft
          </li>
          <li className="flex items-center gap-1.5">
            <span className="size-2 rounded-sm bg-review" aria-hidden="true" />
            Review · {formatFt(STATUS_RULES.okMaxGapFt)}–{formatFt(STATUS_RULES.reviewMaxGapFt)} ft
          </li>
          <li className="flex items-center gap-1.5">
            <span className="size-2 rounded-sm bg-rejected" aria-hidden="true" />
            Rejected · over {formatFt(STATUS_RULES.reviewMaxGapFt)} ft
          </li>
        </ul>
        <p className="font-mono">updates every cut · last event {time}</p>
      </div>
    </section>
  )
}
