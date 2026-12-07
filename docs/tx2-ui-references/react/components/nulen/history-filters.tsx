'use client'

import { ChevronDown } from 'lucide-react'
import { STATUS_LABELS } from '@/lib/config'
import type { HistoryFilterOptions, HistoryQuery } from '@/lib/types'

type FilterKey = Exclude<keyof HistoryQuery, 'page' | 'pageSize'>

interface HistoryFiltersProps {
  query: HistoryQuery
  options: HistoryFilterOptions
  onChange: <K extends FilterKey>(key: K, value: HistoryQuery[K]) => void
}

const label = 'text-[11px] font-medium uppercase tracking-wider text-muted-foreground'
const control =
  'h-10 w-full rounded-md border border-input bg-card px-3 text-sm text-foreground outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/20'

function Select({
  id,
  title,
  value,
  onChange,
  options,
}: {
  id: string
  title: string
  value: string
  onChange: (value: string) => void
  options: { value: string; label: string }[]
}) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <label htmlFor={id} className={label}>
        {title}
      </label>
      <div className="relative">
        <select id={id} value={value} onChange={(e) => onChange(e.target.value)} className={`${control} appearance-none pr-8`}>
          {options.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
        <ChevronDown className="pointer-events-none absolute top-1/2 right-2.5 size-4 -translate-y-1/2 text-foreground" aria-hidden="true" />
      </div>
    </div>
  )
}

export function HistoryFilters({ query, options, onChange }: HistoryFiltersProps) {
  const withAll = (all: string, values: string[], fmt: (v: string) => string = (v) => v) => [
    { value: 'all', label: all },
    ...values.map((v) => ({ value: v, label: fmt(v) })),
  ]

  return (
    <div className="grid grid-cols-2 gap-3 rounded-xl border border-border bg-muted p-3 sm:grid-cols-4 lg:grid-cols-[minmax(10rem,1fr)_repeat(7,auto)]">
      <div className="col-span-2 flex flex-col gap-1.5 sm:col-span-4 lg:col-span-1">
        <label htmlFor="history-search" className={label}>
          Search
        </label>
        <input
          id="history-search"
          type="search"
          value={query.search}
          onChange={(e) => onChange('search', e.target.value)}
          placeholder="Cut #, order, heat..."
          className={control}
        />
      </div>
      <Select
        id="filter-date"
        title="Date"
        value={query.date}
        onChange={(v) => onChange('date', v as HistoryQuery['date'])}
        options={[
          { value: 'today', label: 'Today' },
          { value: 'yesterday', label: 'Yesterday' },
          { value: 'all', label: 'All dates' },
        ]}
      />
      <Select
        id="filter-shift"
        title="Shift"
        value={query.shift}
        onChange={(v) => onChange('shift', v as HistoryQuery['shift'])}
        options={withAll('All shifts', options.shifts, (s) => `Shift ${s}`)}
      />
      <Select
        id="filter-order"
        title="Order"
        value={query.order}
        onChange={(v) => onChange('order', v)}
        options={withAll('All orders', options.orders)}
      />
      <Select
        id="filter-heat"
        title="Heat"
        value={query.heat}
        onChange={(v) => onChange('heat', v)}
        options={withAll('All heats', options.heats)}
      />
      <Select
        id="filter-product"
        title="Product"
        value={query.product}
        onChange={(v) => onChange('product', v)}
        options={withAll('All products', options.products)}
      />
      <Select
        id="filter-status"
        title="Status"
        value={query.status}
        onChange={(v) => onChange('status', v as HistoryQuery['status'])}
        options={withAll('All statuses', ['ok', 'review', 'rejected'], (s) => STATUS_LABELS[s as keyof typeof STATUS_LABELS])}
      />
      <Select
        id="filter-sort"
        title="Sort by"
        value={query.sort}
        onChange={(v) => onChange('sort', v as HistoryQuery['sort'])}
        options={[
          { value: 'number-desc', label: 'Cut # (newest)' },
          { value: 'number-asc', label: 'Cut # (oldest)' },
          { value: 'worst-gap-desc', label: 'Worst gap' },
          { value: 'pieces-desc', label: 'Most pieces' },
        ]}
      />
    </div>
  )
}
