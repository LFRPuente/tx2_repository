'use client'

import { cn } from '@/lib/utils'

export type TabId = 'online' | 'history'

const TABS: { id: TabId; label: string }[] = [
  { id: 'online', label: 'Online' },
  { id: 'history', label: 'History' },
]

export function Tabs({ active, onChange }: { active: TabId; onChange: (tab: TabId) => void }) {
  return (
    <nav className="border-b border-border bg-card px-5" aria-label="Sections">
      <div role="tablist" className="flex gap-1">
        {TABS.map((tab) => {
          const selected = tab.id === active
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              id={`tab-${tab.id}`}
              aria-selected={selected}
              aria-controls={`panel-${tab.id}`}
              onClick={() => onChange(tab.id)}
              className={cn(
                'flex items-center gap-2 border-b-2 px-4 py-3 text-sm transition-colors focus-visible:outline-2',
                selected
                  ? 'border-foreground font-semibold text-foreground'
                  : 'border-transparent text-muted-foreground hover:text-foreground',
              )}
            >
              {tab.id === 'online' && <span className="size-1.5 rounded-full bg-ok" aria-hidden="true" />}
              {tab.label}
            </button>
          )
        })}
      </div>
    </nav>
  )
}
