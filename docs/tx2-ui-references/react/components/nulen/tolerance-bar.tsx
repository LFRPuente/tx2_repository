import { STATUS_RULES, TOLERANCE_BAR } from '@/lib/config'
import { formatGap, getStatusForGap } from '@/lib/measurement'
import type { PieceStatus } from '@/lib/types'
import { cn } from '@/lib/utils'

const DOT: Record<PieceStatus, string> = {
  ok: 'bg-ok',
  review: 'bg-review',
  rejected: 'bg-rejected',
}

export function ToleranceBar({ gapFt }: { gapFt: number }) {
  const range = TOLERANCE_BAR.rangeFt
  const status = getStatusForGap(gapFt)
  const clamped = Math.max(-range, Math.min(range, gapFt))
  const position = 50 + (clamped / range) * 50

  const okHalf = (STATUS_RULES.okMaxGapFt / range) * 50
  const reviewHalf = (STATUS_RULES.reviewMaxGapFt / range) * 50
  const track = `linear-gradient(to right,
    var(--rejected-soft) 0%, var(--rejected-soft) ${50 - reviewHalf}%,
    var(--review-soft) ${50 - reviewHalf}%, var(--review-soft) ${50 - okHalf}%,
    var(--ok-soft) ${50 - okHalf}%, var(--ok-soft) ${50 + okHalf}%,
    var(--review-soft) ${50 + okHalf}%, var(--review-soft) ${50 + reviewHalf}%,
    var(--rejected-soft) ${50 + reviewHalf}%, var(--rejected-soft) 100%)`

  return (
    <div
      className="relative h-3 w-full max-w-28"
      role="img"
      aria-label={`Gap ${formatGap(gapFt)} ft, ${status}`}
    >
      <div className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-full" style={{ background: track }} />
      <div className="absolute top-0 left-1/2 h-3 w-px -translate-x-1/2 bg-muted-foreground/60" />
      <div
        className={cn('absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card', DOT[status])}
        style={{ left: `${position}%` }}
      />
    </div>
  )
}
