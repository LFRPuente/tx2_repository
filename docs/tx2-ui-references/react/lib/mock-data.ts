/**
 * Sample data only. Read it exclusively through lib/data-service.ts.
 * Delete this file once the real API is wired up.
 */
import type { CameraInfo, Cut, Shift } from './types'

export const MOCK_TODAY = '2026-11-27'

const TARGET_FT = 40
const TOLERANCE_FT = 2
const OFFSET = '-06:00'

function cut(
  number: number,
  time: string,
  heat: string,
  lengths: number[],
  extra: Partial<Pick<Cut, 'order' | 'product' | 'shift'>> = {},
): Cut {
  return {
    id: `cut-${MOCK_TODAY}-${number}`,
    number,
    measuredAt: `${MOCK_TODAY}T${time}${OFFSET}`,
    shift: extra.shift ?? 'A',
    order: extra.order ?? '48217',
    heat,
    product: extra.product ?? '[PRODUCT A]',
    targetFt: TARGET_FT,
    toleranceFt: TOLERANCE_FT,
    pieces: lengths.map((measuredFt, i) => ({ index: i + 1, measuredFt })),
  }
}

const RECENT_CUTS: Cut[] = [
  cut(148, '10:46:08', 'H-9241', [40.12, 39.87, 40.31, 41.92, 40.05, 39.94, 43.08]),
  cut(147, '10:44:51', 'H-9241', [40.05, 39.88, 40.21, 40.1, 39.95, 40.02]),
  cut(146, '10:43:37', 'H-9241', [40.17, 38.12, 39.96, 40.08, 39.91]),
  cut(145, '10:42:10', 'H-9241', [40.03, 39.92, 40.15, 40.07, 39.98, 40.11, 39.95, 40.04]),
  cut(144, '10:40:55', 'H-9240', [40.22, 39.84, 40.06]),
  cut(143, '10:39:29', 'H-9240', [40.12, 39.93, 37.64, 40.05, 39.88, 40.01]),
  cut(142, '10:38:02', 'H-9240', [40.13, 39.9, 40.02, 39.97, 40.08]),
  cut(141, '10:36:44', 'H-9240', [40.18, 39.93, 40.05, 40.11, 39.97, 40.02, 40.09]),
]

/** Small deterministic PRNG so server and client render the same data. */
function createRandom(seed: number) {
  let s = seed
  return () => {
    s = (s * 1664525 + 1013904223) % 4294967296
    return s / 4294967296
  }
}

function generateOlderCuts(): Cut[] {
  const rand = createRandom(4821)
  const cuts: Cut[] = []
  let timestamp = new Date(`${MOCK_TODAY}T10:36:44${OFFSET}`).getTime()
  let heatNumber = 9240
  let cutsInHeat = 4

  for (let number = 140; number >= 1; number--) {
    timestamp -= (75 + Math.floor(rand() * 90)) * 1000
    cutsInHeat += 1
    if (cutsInHeat >= 6 + Math.floor(rand() * 3)) {
      heatNumber -= 1
      cutsInHeat = 0
    }
    const pieceCount = 3 + Math.floor(rand() * 6)
    const lengths = Array.from({ length: pieceCount }, () => {
      const roll = rand()
      let gap: number
      if (roll < 0.03) gap = (2.05 + rand() * 1.4) * (rand() < 0.5 ? -1 : 1)
      else if (roll < 0.06) gap = (1.8 + rand() * 0.2) * (rand() < 0.5 ? -1 : 1)
      else gap = (rand() - 0.5) * 0.5
      return Math.round((TARGET_FT + gap) * 100) / 100
    })

    const date = new Date(timestamp)
    const hours = Number(
      new Intl.DateTimeFormat('en-US', {
        timeZone: 'America/Chicago',
        hour: '2-digit',
        hourCycle: 'h23',
      }).format(date),
    )
    const shift: Shift = hours >= 6 && hours < 18 ? 'A' : 'B'
    const order = number > 96 ? '48217' : number > 44 ? '48216' : '48215'
    const product = order === '48216' ? '[PRODUCT B]' : '[PRODUCT A]'

    cuts.push({
      id: `cut-${MOCK_TODAY}-${number}`,
      number,
      measuredAt: date.toISOString(),
      shift,
      order,
      heat: `H-${heatNumber}`,
      product,
      targetFt: TARGET_FT,
      toleranceFt: TOLERANCE_FT,
      pieces: lengths.map((measuredFt, i) => ({ index: i + 1, measuredFt })),
    })
  }
  return cuts
}

/** All cuts, newest first. */
export const MOCK_CUTS: Cut[] = [...RECENT_CUTS, ...generateOlderCuts()]

export const MOCK_CAMERA: CameraInfo = {
  id: 'CAM-01',
  fps: 30,
  connected: true,
  streamUrl: undefined,
  streamType: 'mjpeg',
}
