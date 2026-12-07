import { STATUS_LABELS } from '@/lib/config'
import type { PieceStatus } from '@/lib/types'
import { cn } from '@/lib/utils'

const STYLES: Record<PieceStatus, string> = {
  ok: 'bg-ok-soft text-ok',
  review: 'bg-review-soft text-review',
  rejected: 'bg-rejected-soft text-rejected',
}

export function StatusBadge({ status, className }: { status: PieceStatus; className?: string }) {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium leading-5',
        STYLES[status],
        className,
      )}
    >
      {STATUS_LABELS[status]}
    </span>
  )
}

export const STATUS_TEXT: Record<PieceStatus, string> = {
  ok: 'text-foreground',
  review: 'text-review',
  rejected: 'text-rejected',
}
