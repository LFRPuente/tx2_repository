import { NulenApp } from '@/components/nulen/nulen-app'
import { getCameraInfo, getCurrentCut, getCutHistory, getHistoryFilterOptions } from '@/lib/data-service'
import { DEFAULT_HISTORY_QUERY } from '@/lib/history-query'

export default async function Page() {
  const [currentCut, camera, history, filterOptions] = await Promise.all([
    getCurrentCut(),
    getCameraInfo(),
    getCutHistory(DEFAULT_HISTORY_QUERY),
    getHistoryFilterOptions(),
  ])

  return <NulenApp initialCut={currentCut} camera={camera} initialHistory={history} filterOptions={filterOptions} />
}
