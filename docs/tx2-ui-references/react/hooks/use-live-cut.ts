'use client'

import { useEffect, useState } from 'react'
import { useSWRConfig } from 'swr'
import { subscribeToCuts } from '@/lib/data-service'
import type { Cut } from '@/lib/types'

/**
 * Holds the latest cut for the Online screen and keeps it fresh.
 * Transport (WebSocket / polling / mock) is chosen in lib/config.ts -> LIVE.mode
 * and implemented in lib/data-service.ts -> subscribeToCuts().
 */
export function useLiveCut(initialCut: Cut) {
  const [cut, setCut] = useState(initialCut)
  const { mutate } = useSWRConfig()

  useEffect(() => {
    return subscribeToCuts((next) => {
      setCut((prev) => (prev.id === next.id && prev.pieces.length === next.pieces.length ? prev : next))
      mutate((key) => Array.isArray(key) && key[0] === 'history')
    })
  }, [mutate])

  return cut
}
