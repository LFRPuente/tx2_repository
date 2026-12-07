/**
 * The ONLY place the UI gets data from.
 *
 * Every function is async and returns the shapes in lib/types.ts, so it can be
 * replaced with real HTTP calls (e.g. `fetch('/api/cuts/current')`) without
 * touching any component. The mock implementation below reads lib/mock-data.ts.
 */
import { LIVE } from './config'
import { summarizeCut, toDayKey, formatCutNumber, formatTime, formatShortDate, formatGap, formatFt, getGapFt, getPieceStatus } from './measurement'
import { MOCK_CAMERA, MOCK_CUTS, MOCK_TODAY } from './mock-data'
import type { CameraInfo, Cut, HistoryFilterOptions, HistoryPage, HistoryQuery } from './types'

// TODO(backend): GET /api/cuts/current
export async function getCurrentCut(): Promise<Cut> {
  return MOCK_CUTS[0]
}

// TODO(backend): GET /api/camera
export async function getCameraInfo(): Promise<CameraInfo> {
  return MOCK_CAMERA
}

// TODO(backend): GET /api/cuts/filters
export async function getHistoryFilterOptions(): Promise<HistoryFilterOptions> {
  const unique = (values: string[]) => [...new Set(values)].sort()
  return {
    shifts: ['A', 'B', 'C'],
    orders: unique(MOCK_CUTS.map((c) => c.order)).reverse(),
    heats: unique(MOCK_CUTS.map((c) => c.heat)).reverse(),
    products: unique(MOCK_CUTS.map((c) => c.product)),
  }
}

function shiftDay(dayKey: string, days: number) {
  const d = new Date(`${dayKey}T12:00:00Z`)
  d.setUTCDate(d.getUTCDate() + days)
  return d.toISOString().slice(0, 10)
}

function filterAndSort(query: Omit<HistoryQuery, 'page' | 'pageSize'>): Cut[] {
  const search = query.search.trim().toLowerCase().replace(/^#/, '')
  const today = MOCK_TODAY
  const yesterday = shiftDay(today, -1)

  const rows = MOCK_CUTS.filter((cut) => {
    const day = toDayKey(cut.measuredAt)
    if (query.date === 'today' && day !== today) return false
    if (query.date === 'yesterday' && day !== yesterday) return false
    if (query.shift !== 'all' && cut.shift !== query.shift) return false
    if (query.order !== 'all' && cut.order !== query.order) return false
    if (query.heat !== 'all' && cut.heat !== query.heat) return false
    if (query.product !== 'all' && cut.product !== query.product) return false
    if (query.status !== 'all' && summarizeCut(cut).result !== query.status) return false
    if (search) {
      const haystack = [String(cut.number).padStart(4, '0'), String(cut.number), cut.order, cut.heat, cut.product]
        .join(' ')
        .toLowerCase()
      if (!haystack.includes(search)) return false
    }
    return true
  })

  const sorted = [...rows]
  switch (query.sort) {
    case 'number-asc':
      sorted.sort((a, b) => a.number - b.number)
      break
    case 'worst-gap-desc':
      sorted.sort((a, b) => Math.abs(summarizeCut(b).worstGapFt) - Math.abs(summarizeCut(a).worstGapFt))
      break
    case 'pieces-desc':
      sorted.sort((a, b) => b.pieces.length - a.pieces.length)
      break
    default:
      sorted.sort((a, b) => b.number - a.number)
  }
  return sorted
}

// TODO(backend): GET /api/cuts?search=&date=&shift=&order=&heat=&product=&status=&sort=&page=&pageSize=
export async function getCutHistory(query: HistoryQuery): Promise<HistoryPage> {
  const all = filterAndSort(query)
  const totalPages = Math.max(1, Math.ceil(all.length / query.pageSize))
  const page = Math.min(Math.max(1, query.page), totalPages)
  const start = (page - 1) * query.pageSize
  return {
    items: all.slice(start, start + query.pageSize),
    total: all.length,
    page,
    pageSize: query.pageSize,
    totalPages,
  }
}

// TODO(backend): GET /api/cuts/export.csv with the same query params
export async function exportCutHistoryCsv(query: Omit<HistoryQuery, 'page' | 'pageSize'>): Promise<string> {
  const header = ['cut', 'measured_at', 'shift', 'order', 'heat', 'product', 'piece', 'measured_ft', 'target_ft', 'gap_ft', 'status']
  const lines = [header.join(',')]
  for (const cut of filterAndSort(query)) {
    for (const piece of cut.pieces) {
      lines.push(
        [
          formatCutNumber(cut.number),
          `${formatShortDate(cut.measuredAt)} ${formatTime(cut.measuredAt)}`,
          cut.shift,
          cut.order,
          cut.heat,
          cut.product,
          piece.index,
          formatFt(piece.measuredFt),
          formatFt(cut.targetFt),
          formatGap(getGapFt(piece, cut.targetFt)).replace('\u2212', '-'),
          getPieceStatus(piece, cut.targetFt),
        ]
          .map((v) => `"${String(v).replace(/"/g, '""')}"`)
          .join(','),
      )
    }
  }
  return lines.join('\n')
}

/**
 * Live updates for the Online screen.
 * Calls `onCut` whenever a new cut is measured and returns an unsubscribe function.
 *
 * PLACEHOLDER: pick the transport in LIVE.mode (lib/config.ts).
 *  - 'websocket': expects each message to be a Cut serialized as JSON.
 *  - 'polling'  : re-reads getCurrentCut() on an interval.
 *  - 'mock'     : does nothing (sample data stays static).
 */
export function subscribeToCuts(onCut: (cut: Cut) => void): () => void {
  if (LIVE.mode === 'websocket' && LIVE.websocketUrl) {
    const socket = new WebSocket(LIVE.websocketUrl)
    socket.addEventListener('message', (event) => {
      try {
        onCut(JSON.parse(event.data) as Cut)
      } catch {
        // Ignore malformed messages; the backend contract is a Cut JSON object.
      }
    })
    return () => socket.close()
  }

  if (LIVE.mode === 'polling') {
    const timer = setInterval(async () => {
      onCut(await getCurrentCut())
    }, LIVE.pollIntervalMs)
    return () => clearInterval(timer)
  }

  return () => {}
}
