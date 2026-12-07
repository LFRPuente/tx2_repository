'use client'

import { Fragment } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'
import { formatCutNumber, formatFt, formatGap, formatShortDate, formatTime, getStatusForGap, summarizeCut } from '@/lib/measurement'
import type { Cut } from '@/lib/types'
import { cn } from '@/lib/utils'
import { PiecesTable } from './pieces-table'
import { STATUS_TEXT, StatusBadge } from './status-badge'

interface HistoryTableProps {
  cuts: Cut[]
  expandedIds: Set<string>
  onToggle: (id: string) => void
}

const COLUMNS = ['Cut #', 'Date · Time', 'Shift', 'Order', 'Heat', 'Product', 'Pcs', 'Target', 'Min', 'Max', 'Worst gap', 'Result']

export function HistoryTable({ cuts, expandedIds, onToggle }: HistoryTableProps) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[60rem] border-collapse text-sm">
        <caption className="sr-only">Measurement history. Expand a cut to see its pieces.</caption>
        <thead>
          <tr className="border-b border-border">
            <th scope="col" className="w-12 px-2 py-2.5">
              <span className="sr-only">Expand</span>
            </th>
            {COLUMNS.map((c) => (
              <th key={c} scope="col" className="px-2 py-2.5 text-left text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cuts.length === 0 && (
            <tr>
              <td colSpan={COLUMNS.length + 1} className="px-2 py-12 text-center text-muted-foreground">
                No cuts match these filters.
              </td>
            </tr>
          )}
          {cuts.map((cut) => {
            const s = summarizeCut(cut)
            const expanded = expandedIds.has(cut.id)
            const worstStatus = getStatusForGap(s.worstGapFt)
            const panelId = `pieces-${cut.id}`
            return (
              <Fragment key={cut.id}>
                <tr
                  className={cn(
                    'cursor-pointer border-b border-border transition-colors hover:bg-muted/60',
                    expanded && 'border-b-0 bg-muted',
                  )}
                  onClick={() => onToggle(cut.id)}
                >
                  <td className="px-2 py-2.5">
                    <button
                      type="button"
                      aria-expanded={expanded}
                      aria-controls={panelId}
                      aria-label={`${expanded ? 'Hide' : 'Show'} pieces of cut ${formatCutNumber(cut.number)}`}
                      onClick={(e) => {
                        e.stopPropagation()
                        onToggle(cut.id)
                      }}
                      className="flex size-8 items-center justify-center rounded-md border border-border bg-card text-foreground hover:bg-accent focus-visible:outline-2"
                    >
                      {expanded ? <ChevronDown className="size-3.5" aria-hidden="true" /> : <ChevronRight className="size-3.5" aria-hidden="true" />}
                    </button>
                  </td>
                  <td className="px-2 font-mono font-bold">{formatCutNumber(cut.number)}</td>
                  <td className="px-2 font-mono whitespace-nowrap text-muted-foreground">
                    {formatShortDate(cut.measuredAt)} · {formatTime(cut.measuredAt)}
                  </td>
                  <td className="px-2">{cut.shift}</td>
                  <td className="px-2 font-mono">{cut.order}</td>
                  <td className="px-2 font-mono">{cut.heat}</td>
                  <td className="px-2 font-mono whitespace-nowrap text-muted-foreground">{cut.product}</td>
                  <td className="px-2 font-mono">{s.pieceCount}</td>
                  <td className="px-2 font-mono">{formatFt(cut.targetFt)}</td>
                  <td className="px-2 font-mono">{formatFt(s.minFt)}</td>
                  <td className="px-2 font-mono">{formatFt(s.maxFt)}</td>
                  <td className={cn('px-2 font-mono font-bold', STATUS_TEXT[worstStatus])}>{formatGap(s.worstGapFt)}</td>
                  <td className="px-2">
                    <span className="flex items-center gap-2 whitespace-nowrap">
                      <StatusBadge status={s.result} />
                      <span className="font-mono text-xs text-muted-foreground">
                        {s.ok} ok · {s.review} rev · {s.rejected} rej
                      </span>
                    </span>
                  </td>
                </tr>
                {expanded && (
                  <tr id={panelId} className="border-b border-border bg-muted">
                    <td />
                    <td colSpan={COLUMNS.length} className="pt-0 pr-2 pb-3">
                      <div className="overflow-hidden rounded-lg border border-border bg-card">
                        <PiecesTable cut={cut} variant="compact" />
                      </div>
                    </td>
                  </tr>
                )}
              </Fragment>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
