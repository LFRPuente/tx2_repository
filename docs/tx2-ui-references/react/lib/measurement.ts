import { SITE, STATUS_RULES } from './config'
import type { Cut, CutSummary, Piece, PieceStatus } from './types'

const STATUS_RANK: Record<PieceStatus, number> = { ok: 0, review: 1, rejected: 2 }

const round2 = (n: number) => Math.round(n * 100) / 100

export function getGapFt(piece: Piece, targetFt: number): number {
  return round2(piece.measuredFt - targetFt)
}

export function getStatusForGap(gapFt: number): PieceStatus {
  const abs = Math.abs(round2(gapFt))
  if (abs < STATUS_RULES.okMaxGapFt) return 'ok'
  if (abs <= STATUS_RULES.reviewMaxGapFt) return 'review'
  return 'rejected'
}

export function getPieceStatus(piece: Piece, targetFt: number): PieceStatus {
  return getStatusForGap(getGapFt(piece, targetFt))
}

export function summarizeCut(cut: Cut): CutSummary {
  const summary: CutSummary = {
    pieceCount: cut.pieces.length,
    ok: 0,
    review: 0,
    rejected: 0,
    minFt: Number.POSITIVE_INFINITY,
    maxFt: Number.NEGATIVE_INFINITY,
    worstGapFt: 0,
    result: 'ok',
  }
  for (const piece of cut.pieces) {
    const gap = getGapFt(piece, cut.targetFt)
    const status = getStatusForGap(gap)
    summary[status] += 1
    summary.minFt = Math.min(summary.minFt, piece.measuredFt)
    summary.maxFt = Math.max(summary.maxFt, piece.measuredFt)
    if (Math.abs(gap) > Math.abs(summary.worstGapFt)) summary.worstGapFt = gap
    if (STATUS_RANK[status] > STATUS_RANK[summary.result]) summary.result = status
  }
  if (cut.pieces.length === 0) {
    summary.minFt = 0
    summary.maxFt = 0
  }
  return summary
}

export const formatFt = (n: number) => n.toFixed(2)

export const formatGap = (n: number) => {
  const fixed = Math.abs(n).toFixed(2)
  if (n > 0) return `+${fixed}`
  if (n < 0) return `\u2212${fixed}`
  return fixed
}

export const formatCutNumber = (n: number) => `#${String(n).padStart(4, '0')}`

const timeFormatter = new Intl.DateTimeFormat('en-US', {
  timeZone: SITE.timeZone,
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

const shortDateFormatter = new Intl.DateTimeFormat('en-US', {
  timeZone: SITE.timeZone,
  month: 'short',
  day: 'numeric',
})

const longDateFormatter = new Intl.DateTimeFormat('en-US', {
  timeZone: SITE.timeZone,
  month: 'short',
  day: 'numeric',
  year: 'numeric',
})

const dayKeyFormatter = new Intl.DateTimeFormat('en-CA', {
  timeZone: SITE.timeZone,
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
})

export const formatTime = (iso: string | Date) => timeFormatter.format(new Date(iso))
export const formatShortDate = (iso: string | Date) => shortDateFormatter.format(new Date(iso))
export const formatLongDate = (iso: string | Date) => longDateFormatter.format(new Date(iso))
/** YYYY-MM-DD in plant time. */
export const toDayKey = (iso: string | Date) => dayKeyFormatter.format(new Date(iso))
