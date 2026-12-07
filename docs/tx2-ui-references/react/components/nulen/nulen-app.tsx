'use client'

import { useState } from 'react'
import { useLiveCut } from '@/hooks/use-live-cut'
import { formatLongDate } from '@/lib/measurement'
import type { CameraInfo, Cut, HistoryFilterOptions, HistoryPage } from '@/lib/types'
import { CameraView } from './camera-view'
import { Header } from './header'
import { HistoryView } from './history-view'
import { MeasurementPanel } from './measurement-panel'
import { type TabId, Tabs } from './tabs'

interface NulenAppProps {
  initialCut: Cut
  camera: CameraInfo
  initialHistory: HistoryPage
  filterOptions: HistoryFilterOptions
}

export function NulenApp({ initialCut, camera, initialHistory, filterOptions }: NulenAppProps) {
  const [tab, setTab] = useState<TabId>('online')
  const cut = useLiveCut(initialCut)

  return (
    <div className="flex min-h-dvh flex-col">
      <Header dateLabel={formatLongDate(cut.measuredAt)} live={camera.connected} />
      <Tabs active={tab} onChange={setTab} />

      <main className="flex-1 p-4 md:p-5">
        <div id="panel-online" role="tabpanel" aria-labelledby="tab-online" hidden={tab !== 'online'}>
          <div className="grid gap-5 lg:grid-cols-2">
            <CameraView camera={camera} cut={cut} />
            <MeasurementPanel cut={cut} />
          </div>
        </div>
        <div id="panel-history" role="tabpanel" aria-labelledby="tab-history" hidden={tab !== 'history'}>
          <HistoryView initialPage={initialHistory} filterOptions={filterOptions} currentCut={cut} />
        </div>
      </main>
    </div>
  )
}
