import { useEffect, useMemo, useRef, useState } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { fmtValue } from './format'
import { clippedRange, smooth } from './metrics'
import { css, themedAxis, useTheme } from './theme'

export interface Marker {
  step: number
  label: string
  /** An experiment branched off here; the run rewound to this step afterwards, so it's a point, not a span. */
  probe?: boolean
}

/**
 * Draws a dashed signal line + label at each change, and a signal flag on the baseline where an experiment branched off.
 * Reads markers through a ref so updates only need a redraw.
 */
function markersPlugin(markers: { current: Marker[] }, labels: boolean): uPlot.Plugin {
  return {
    hooks: {
      draw: (u) => {
        const { ctx, bbox } = u
        const px = uPlot.pxRatio
        ctx.save()
        ctx.strokeStyle = ctx.fillStyle = css('--signal')
        ctx.lineWidth = px
        ctx.setLineDash([3 * px, 3 * px])
        ctx.font = `500 ${11 * px}px 'Hanken Grotesk', system-ui, sans-serif`
        const changes = markers.current.filter((m) => !m.probe)
        for (const m of markers.current.filter((m) => m.probe)) {
          const x = Math.round(u.valToPos(m.step, 'x', true))
          if (x < bbox.left || x > bbox.left + bbox.width) continue
          const base = bbox.top + bbox.height
          ctx.setLineDash([])
          ctx.beginPath()
          ctx.moveTo(x, base)
          ctx.lineTo(x, base - 16 * px)
          ctx.stroke()
          ctx.beginPath()
          ctx.moveTo(x, base - 16 * px)
          ctx.lineTo(x + 8 * px, base - 12.5 * px)
          ctx.lineTo(x, base - 9 * px)
          ctx.fill()
          if (labels) {
            ctx.textAlign = 'left'
            ctx.fillText(m.label, x + 11 * px, base - 8 * px)
          }
        }
        ctx.setLineDash([3 * px, 3 * px])
        changes.forEach((m, i) => {
          const x = Math.round(u.valToPos(m.step, 'x', true))
          if (x < bbox.left || x > bbox.left + bbox.width) return
          ctx.beginPath()
          ctx.moveTo(x, bbox.top)
          ctx.lineTo(x, bbox.top + bbox.height)
          ctx.stroke()
          if (!labels) return
          const rightHalf = x > bbox.left + bbox.width / 2
          ctx.textAlign = rightHalf ? 'right' : 'left'
          // Stagger rows so labels of nearby changes don't overlap.
          ctx.fillText(m.label, x + (rightHalf ? -5 : 5) * px, bbox.top + (12 + (i % 3) * 14) * px)
        })
        ctx.restore()
      },
    },
  }
}

/** One metric's chart with its name and the hovered (or latest) value above it. */
export function Chart({
  title,
  data,
  markers,
  height = 200,
  labels = true,
  clip = false,
}: {
  title: string
  data: [number[], number[]]
  markers: Marker[]
  height?: number
  /** Marker labels; off for small charts where they'd cover the line. */
  labels?: boolean
  /** Cut off an early spike so the rest of the curve is readable (see clippedRange). */
  clip?: boolean
}) {
  const el = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const marks = useRef(markers)
  const range = useRef<[number, number]>(undefined)
  const { theme } = useTheme()
  const [hover, setHover] = useState<{ step: number; value: number }>()

  useEffect(() => {
    const node = el.current!
    const axis = themedAxis()
    const u = new uPlot(
      {
        width: node.clientWidth,
        height,
        legend: { show: false },
        cursor: { y: false, points: { size: 6 } },
        scales: { x: { time: false }, y: { range: (_u, min, max) => range.current ?? uPlot.rangeNum(min, max, 0.1, true) } },
        // Horizontal gridlines only: values are read across, steps from the markers and the hover readout.
        axes: [
          { ...axis, grid: { show: false } },
          { ...axis, size: 52 },
        ],
        series: [{}, { stroke: css('--faint'), width: 1, alpha: 0.4 }, { stroke: css('--ink'), width: 2 }],
        plugins: [markersPlugin(marks, labels)],
        hooks: {
          setCursor: [
            (u) => {
              const i = u.cursor.idx
              const v = i == null ? undefined : (u.data[1][i] as number | null)
              setHover(i == null || v == null ? undefined : { step: u.data[0][i], value: v })
            },
          ],
        },
      },
      [[], []],
      node,
    )
    plot.current = u
    const ro = new ResizeObserver(() => u.setSize({ width: node.clientWidth, height }))
    ro.observe(node)
    return () => {
      ro.disconnect()
      u.destroy()
      plot.current = null
    }
  }, [height, theme, labels])

  const plotted = useMemo<uPlot.AlignedData>(() => [data[0], data[1], smooth(data[1])], [data])
  // theme/height/labels are deps so data is re-applied after the plot is recreated.
  useEffect(() => {
    range.current = clip ? clippedRange(data[1]) : undefined
    plot.current?.setData(plotted)
  }, [plotted, data, clip, height, theme, labels])

  useEffect(() => {
    marks.current = markers
    plot.current?.redraw(false)
  }, [markers])

  const [xs, ys] = data
  const shown = hover ?? (xs.length ? { step: xs[xs.length - 1], value: ys[ys.length - 1] } : undefined)

  return (
    <figure>
      <figcaption className="flex flex-wrap items-baseline justify-between gap-x-3 px-1">
        <span className="font-mono text-sm">{title}</span>
        {shown && (
          <span className="text-sm text-muted">
            {hover ? 'at step' : 'latest, step'} {shown.step.toLocaleString()}
            <span className={`ml-2 font-display font-semibold text-ink tabular-nums ${labels ? 'text-xl' : 'text-lg'}`}>
              {fmtValue(shown.value)}
            </span>
          </span>
        )}
      </figcaption>
      <div ref={el} className="mt-2 w-full" />
    </figure>
  )
}
