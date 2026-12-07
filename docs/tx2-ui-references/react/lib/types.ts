/**
 * Domain types shared by the UI and the data service.
 * The backend API is expected to return data in these shapes.
 */

export type PieceStatus = 'ok' | 'review' | 'rejected'

export type Shift = 'A' | 'B' | 'C'

export interface Piece {
  /** 1-based position of the piece inside the cut. */
  index: number
  /** Measured length in feet. */
  measuredFt: number
}

export interface Cut {
  /** Stable unique id (e.g. database primary key). */
  id: string
  /** Sequential cut number shown to operators, e.g. 148 -> "#0148". */
  number: number
  /** ISO 8601 timestamp with offset, e.g. "2026-11-27T10:46:08-06:00". */
  measuredAt: string
  shift: Shift
  order: string
  heat: string
  product: string
  targetFt: number
  toleranceFt: number
  pieces: Piece[]
}

export interface CutSummary {
  pieceCount: number
  ok: number
  review: number
  rejected: number
  minFt: number
  maxFt: number
  /** Signed gap (measured - target) with the largest absolute value. */
  worstGapFt: number
  /** Worst status of any piece in the cut. */
  result: PieceStatus
}

export type DateFilter = 'today' | 'yesterday' | 'all'

export type HistorySort = 'number-desc' | 'number-asc' | 'worst-gap-desc' | 'pieces-desc'

export interface HistoryQuery {
  search: string
  date: DateFilter
  shift: Shift | 'all'
  order: string | 'all'
  heat: string | 'all'
  product: string | 'all'
  status: PieceStatus | 'all'
  sort: HistorySort
  page: number
  pageSize: number
}

export interface HistoryPage {
  items: Cut[]
  total: number
  page: number
  pageSize: number
  totalPages: number
}

export interface HistoryFilterOptions {
  shifts: Shift[]
  orders: string[]
  heats: string[]
  products: string[]
}

export interface CameraInfo {
  id: string
  fps: number
  connected: boolean
  /** Optional stream URL. When missing, the UI draws the current cut instead. */
  streamUrl?: string
  streamType?: 'mjpeg' | 'video'
}
