'use client'

import { useState } from 'react'
import { ArrowDown } from 'lucide-react'
import { useNow } from '@/hooks/use-now'
import { formatTime, getGapFt } from '@/lib/measurement'
import type { CameraInfo, Cut } from '@/lib/types'

interface CameraViewProps {
  camera: CameraInfo
  /** Cut currently in front of the camera; used for the fallback drawing. */
  cut: Cut
  /** Overrides camera.streamUrl. MJPEG renders as <img>, others as <video>. */
  streamUrl?: string
  streamType?: CameraInfo['streamType']
}

const SAW_Y = 69
const TOP_Y = 21

export function CameraView({ camera, cut, streamUrl, streamType }: CameraViewProps) {
  const now = useNow()
  const url = streamUrl ?? camera.streamUrl
  const type = streamType ?? camera.streamType ?? 'mjpeg'
  const [streamFailed, setStreamFailed] = useState(false)
  const showStream = Boolean(url) && !streamFailed

  return (
    <section className="flex flex-col gap-4 rounded-2xl border border-border bg-card p-5" aria-labelledby="camera-title">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-widest text-muted-foreground">Live camera</p>
          <h2 id="camera-title" className="text-xl font-semibold tracking-tight">Cutting station</h2>
        </div>
        <p className="font-mono text-xs text-muted-foreground">
          {camera.id} · {camera.fps} fps ·{' '}
          <span className={camera.connected ? 'text-ok' : 'text-rejected'}>
            {camera.connected ? 'connected' : 'disconnected'}
          </span>
        </p>
      </div>

      <div className="relative aspect-[4/4] min-h-80 overflow-hidden rounded-xl bg-camera font-mono text-xs text-navy-foreground/80 sm:aspect-[5/4.4]">
        {showStream ? (
          type === 'mjpeg' ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={url}
              alt={`Live feed from ${camera.id}`}
              className="absolute inset-0 size-full object-cover"
              onError={() => setStreamFailed(true)}
            />
          ) : (
            <video
              src={url}
              autoPlay
              muted
              playsInline
              className="absolute inset-0 size-full object-cover"
              onError={() => setStreamFailed(true)}
              aria-label={`Live feed from ${camera.id}`}
            />
          )
        ) : (
          <CutDrawing cut={cut} />
        )}

        <span className="absolute top-4 left-4 flex items-center gap-2 rounded-md bg-navy-foreground/5 px-2.5 py-1 tracking-wide">
          <span className="size-1.5 rounded-full bg-live" aria-hidden="true" />
          LIVE · {now ? formatTime(new Date(now)) : formatTime(cut.measuredAt)}
        </span>

        <span className="absolute top-10 right-5 flex flex-col items-center gap-1 text-[10px] tracking-widest text-navy-muted">
          FLOW
          <ArrowDown className="size-6" strokeWidth={1.25} aria-hidden="true" />
        </span>

        <span className="absolute bottom-4 left-4 rounded-md bg-navy-foreground/5 px-2.5 py-1">
          {cut.pieces.length} pieces in view
        </span>
        <span className="absolute right-4 bottom-4 text-navy-muted">View only · no controls</span>
      </div>
    </section>
  )
}

function CutDrawing({ cut }: { cut: Cut }) {
  const count = cut.pieces.length
  return (
    <div className="absolute inset-0" role="img" aria-label={`Drawing of ${count} pieces at the saw`}>
      <div className="absolute inset-x-0 border-t border-dashed border-navy-foreground/50" style={{ top: `${SAW_Y}%` }} />
      <span
        className="absolute left-3 -translate-y-1/2 rounded bg-navy-foreground/10 px-1.5 py-0.5 text-[10px] tracking-widest text-navy-muted"
        style={{ top: `${SAW_Y}%` }}
      >
        SAW
      </span>

      <div key={cut.id} className="animate-camera-flow absolute inset-0 flex justify-center gap-3">
        {cut.pieces.map((piece, i) => {
          const gap = getGapFt(piece, cut.targetFt)
          const top = TOP_Y + ((i * 37) % 5) * 0.25
          const bottom = SAW_Y + Math.max(-1.5, Math.min(2.5, gap * 1.1))
          return (
            <div key={piece.index} className="relative w-4">
              <div
                className="absolute inset-x-0 rounded-sm bg-camera-piece"
                style={{ top: `${top}%`, height: `${bottom - top}%` }}
              />
            </div>
          )
        })}
      </div>
    </div>
  )
}
