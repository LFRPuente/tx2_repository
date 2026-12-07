import { HISTORY } from './config'
import type { HistoryQuery } from './types'

export const DEFAULT_HISTORY_QUERY: HistoryQuery = {
  search: '',
  date: 'today',
  shift: 'all',
  order: 'all',
  heat: 'all',
  product: 'all',
  status: 'all',
  sort: 'number-desc',
  page: 1,
  pageSize: HISTORY.pageSize,
}

export const historyKey = (query: HistoryQuery) => ['history', query] as const
