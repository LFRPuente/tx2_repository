/**
 * Single source of truth for plant settings and status rules.
 * Change values here; components read them, nothing is hardcoded in the UI.
 */

export const SITE = {
  company: 'Nucor Steel Texas',
  systemName: 'Length Measurement System',
  title: 'NuLen - Texas 2',
  logoText: 'IES',
  version: 'v1.0',
  /** Plant time zone used to format every timestamp. */
  timeZone: 'America/Chicago',
} as const

export const STATUS_RULES = {
  /** |gap| strictly below this value is OK. */
  okMaxGapFt: 1.8,
  /** |gap| from okMaxGapFt up to and including this value is Review. Above it is Rejected. */
  reviewMaxGapFt: 2.0,
} as const

export const TOLERANCE_BAR = {
  /** Half-width of the bar in feet. Gaps beyond it are pinned to the bar edge. */
  rangeFt: 2.5,
} as const

export const LIVE = {
  /**
   * How the Online screen receives new cuts:
   *  - 'mock'      : no updates (sample data only)
   *  - 'polling'   : calls getCurrentCut() every pollIntervalMs
   *  - 'websocket' : opens websocketUrl and expects Cut JSON messages
   */
  mode: 'mock' as 'mock' | 'polling' | 'websocket',
  pollIntervalMs: 5000,
  websocketUrl: process.env.NEXT_PUBLIC_NULEN_WS_URL ?? '',
}

export const HISTORY = {
  pageSize: 8,
} as const

export const STATUS_LABELS = {
  ok: 'OK',
  review: 'Review',
  rejected: 'Rejected',
} as const
