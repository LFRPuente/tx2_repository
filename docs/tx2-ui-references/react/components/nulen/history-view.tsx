'use client'

import { useDeferredValue, useState } from 'react'
import useSWR from 'swr'
import { exportCutHistoryCsv, getCutHistory } from '@/lib/data-service'
import { DEFAULT_HISTORY_QUERY, historyKey } from '@/lib/history-query'
import { formatFt, getPieceStatus } from '@/lib/measurement'
import type { Cut, HistoryFilterOptions, HistoryPage, HistoryQuery } from '@/lib/types'
import { cn } from '@/lib/utils'
import { HistoryFilters } from './history-filters'
import { HistoryTable } from './history-table'
import { Pagination } from './pagination'

interface HistoryViewProps {
  initialPage: HistoryPage
  filterOptions: HistoryFilterOptions
  currentCut: Cut
}

const DATE_LABEL: Record<HistoryQuery['date'], string> = {
  today: 'Today',
  yesterday: 'Yesterday',
  all: 'All dates',
}

function StatCard({ label, value, tone }: { label: string; value: number; tone?: 'review' | 'rejected' }) {
  return (
    <div className="flex flex-col gap-0.5 rounded-xl border border-border bg-card px-4 py-3">
      <span
        className={cn(
          'text-[11px] font-medium uppercase tracking-wider',
          tone === 'review' ? 'text-review' : tone === 'rejected' ? 'text-rejected' : 'text-muted-foreground',
        )}
      >
        {label}
      </span>
      <span
        className={cn(
          'font-mono text-2xl font-bold',
          tone === 'review' && 'text-review',
          tone === 'rejected' && 'text-rejected',
        )}
      >
        {value}
      </span>
    </div>
  )
}

export function HistoryView({ initialPage, filterOptions, currentCut }: HistoryViewProps) {
  const [query, setQuery] = useState<HistoryQuery>(DEFAULT_HISTORY_QUERY)
  const deferredQuery = useDeferredValue(query)
  const [expandedIds, setExpandedIds] = useState<Set<string>>(() => new Set(initialPage.items[0] ? [initialPage.items[0].id] : []))
  const [exporting, setExporting] = useState(false)

  const isDefault = JSON.stringify(deferredQuery) === JSON.stringify(DEFAULT_HISTORY_QUERY)
  const { data = initialPage, isValidating } = useSWR(historyKey(deferredQuery), ([, q]) => getCutHistory(q), {
    fallbackData: isDefault ? initialPage : undefined,
    keepPreviousData: true,
  })

  const updateFilter = <K extends keyof HistoryQuery>(key: K, value: HistoryQuery[K]) =>
    setQuery((q) => ({ ...q, [key]: value, page: 1 }))

  const toggle = (id: string) =>
    setExpandedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })

  const handleExport = async () => {
    setExporting(true)
    try {
      const { page: _page, pageSize: _size, ...filters } = query
      const csv = await exportCutHistoryCsv(filters)
      const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
      const a = document.createElement('a')
      a.href = url
      a.download = `nulen-texas2-cuts-${query.date}.csv`
      a.click()
      URL.revokeObjectURL(url)
    } finally {
      setExporting(false)
    }
  }

  let pieces = 0
  let review = 0
  let rejected = 0
  for (const cut of data.items) {
    for (const piece of cut.pieces) {
      pieces += 1
      const status = getPieceStatus(piece, cut.targetFt)
      if (status === 'review') review += 1
      if (status === 'rejected') rejected += 1
    }
  }

  const from = data.total === 0 ? 0 : (data.page - 1) * data.pageSize + 1
  const to = Math.min(data.total, data.page * data.pageSize)

  return (
    <section className="flex flex-col gap-4 rounded-2xl border border-border bg-card p-5" aria-labelledby="history-title">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-widest text-muted-foreground">Measurement history</p>
          <h2 id="history-title" className="text-2xl font-semibold tracking-tight">All cuts</h2>
          <p className="text-sm text-muted-foreground">
            {DATE_LABEL[query.date]} · Order {currentCut.order} in progress · click a cut to see its pieces
          </p>
        </div>
        <button
          type="button"
          onClick={handleExport}
          disabled={exporting}
          className="h-10 rounded-md bg-primary px-4 text-sm font-semibold text-primary-foreground transition-opacity hover:opacity-90 disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2"
        >
          {exporting ? 'Exporting...' : 'Export CSV'}
        </button>
      </div>

      <HistoryFilters query={query} options={filterOptions} onChange={updateFilter} />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Cuts shown" value={data.items.length} />
        <StatCard label="Pieces" value={pieces} />
        <StatCard label="Review" value={review} tone="review" />
        <StatCard label="Rejected" value={rejected} tone="rejected" />
      </div>

      <div className={cn('transition-opacity', isValidating && 'opacity-70')} aria-busy={isValidating}>
        <HistoryTable cuts={data.items} expandedIds={expandedIds} onToggle={toggle} />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground">
          Showing {from}–{to} of {data.total} cuts · target {formatFt(currentCut.targetFt)} ft · tolerance ±{' '}
          {formatFt(currentCut.toleranceFt)} ft
        </p>
        <Pagination
          page={data.page}
          totalPages={data.totalPages}
          onPageChange={(page) => setQuery((q) => ({ ...q, page }))}
        />
      </div>
    </section>
  )
}
