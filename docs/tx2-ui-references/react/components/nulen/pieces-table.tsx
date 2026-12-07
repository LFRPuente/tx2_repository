import { formatFt, formatGap, getGapFt, getStatusForGap } from '@/lib/measurement'
import type { Cut, PieceStatus } from '@/lib/types'
import { cn } from '@/lib/utils'
import { STATUS_TEXT, StatusBadge } from './status-badge'
import { ToleranceBar } from './tolerance-bar'

const ROW_BG: Record<PieceStatus, string> = {
  ok: '',
  review: 'bg-review-row',
  rejected: 'bg-rejected-row',
}

interface PiecesTableProps {
  cut: Cut
  /** Live view: shows the tolerance bar column and highlights out-of-spec rows. */
  variant?: 'live' | 'compact'
}

export function PiecesTable({ cut, variant = 'live' }: PiecesTableProps) {
  const live = variant === 'live'
  const th = 'px-3 py-2.5 text-left align-bottom text-[11px] font-medium uppercase tracking-wider text-muted-foreground'

  return (
    <table className="w-full border-collapse text-sm">
      <caption className="sr-only">Pieces of cut {cut.number}</caption>
      <thead className={cn(!live && 'bg-muted')}>
        <tr className="border-b border-border">
          <th scope="col" className={th}>Piece</th>
          <th scope="col" className={th}>Measured (ft)</th>
          <th scope="col" className={th}>Gap vs target (ft)</th>
          {live && <th scope="col" className={th}>Within tolerance</th>}
          <th scope="col" className={th}>Status</th>
        </tr>
      </thead>
      <tbody>
        {cut.pieces.map((piece) => {
          const gap = getGapFt(piece, cut.targetFt)
          const status = getStatusForGap(gap)
          return (
            <tr key={piece.index} className={cn('border-b border-border last:border-b-0', live && ROW_BG[status])}>
              <td className={cn('px-3 font-mono text-muted-foreground', live ? 'py-2.5' : 'py-2')}>{piece.index}</td>
              <td className="px-3 font-mono font-bold">{formatFt(piece.measuredFt)}</td>
              <td className={cn('px-3 font-mono', STATUS_TEXT[status], status === 'ok' && 'text-foreground/80')}>
                {formatGap(gap)}
              </td>
              {live && (
                <td className="px-3">
                  <ToleranceBar gapFt={gap} />
                </td>
              )}
              <td className="px-3">
                <StatusBadge status={status} />
              </td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
