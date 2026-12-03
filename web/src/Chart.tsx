import { useEffect, useMemo, useRef, useState } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { attemptAt, type Attempt } from './attempts'
import { fmtValue } from './format'
import { align, clippedRange, smooth, type Curve } from './metrics'
import { css, seriesColor, themedAxis, useTheme } from './theme'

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
        // Per label row, the spans already taken; a label that fits in none of the 3 rows is dropped (its line and the
        // hover readout remain), so nearby changes never print over each other.
        const taken: [number, number][][] = [[], [], []]
        for (const m of changes.toSorted((a, b) => a.step - b.step)) {
          const x = Math.round(u.valToPos(m.step, 'x', true))
          if (x < bbox.left || x > bbox.left + bbox.width) continue
          ctx.beginPath()
          ctx.moveTo(x, bbox.top)
          ctx.lineTo(x, bbox.top + bbox.height)
          ctx.stroke()
          if (!labels) continue
          const rightHalf = x > bbox.left + bbox.width / 2
          const w = ctx.measureText(m.label).width
          const from = rightHalf ? x - 5 * px - w : x + 5 * px
          const span: [number, number] = [from - 4 * px, from + w + 4 * px]
          const row = taken.findIndex((spans) => spans.every(([a, b]) => span[1] <= a || span[0] >= b))
          if (row < 0) continue
          taken[row].push(span)
          ctx.textAlign = 'left'
          ctx.fillText(m.label, from, bbox.top + (12 + row * 14) * px)
        }
        ctx.restore()
      },
    },
  }
}

/**
 * Per attempt, its points re-based so the attempt starts at step 0, smoothed like Compare draws runs. Earlier attempts
 * are cut at the latest attempt's last step, so the x axis (and the y range fitted to what's drawn) is the current
 * attempt's; until it has two points, the earlier attempts show in full.
 */
function splitAttempts([xs, ys]: [number[], number[]], attempts: Attempt[]): Curve[] {
  const curves: Curve[] = [[], ...attempts.map(() => [])]
  xs.forEach((x, i) => {
    const k = attempts.findLastIndex((a) => a.start_step <= x) + 1
    curves[k].push([x - (k ? attempts[k - 1].start_step : 0), ys[i]])
  })
  const latest = curves.at(-1)!
  const end = latest.length > 1 ? latest.at(-1)![0] : Infinity
  return curves.map((c) => smooth(c.map((p) => p[1])).flatMap((y, i): Curve => (c[i][0] <= end ? [[c[i][0], y]] : [])))
}

/**
 * One metric's chart with its name and the hovered (or latest) value above it. After a restart (`attempts`), each
 * attempt is its own line re-based to step 0, as Compare overlays runs; the latest attempt is drawn strongest.
 */
export function Chart({
  title,
  data,
  markers,
  attempts = [],
  height = 200,
  labels = true,
  clip = false,
}: {
  title: string
  data: [number[], number[]]
  markers: Marker[]
  /** Restarts of this run, oldest first; empty draws the single line as before. */
  attempts?: Attempt[]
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
  // Series count: one per attempt, or 0 for the plain raw + smoothed pair.
  const n = attempts.length ? attempts.length + 1 : 0
  const last = attempts.at(-1)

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
        series: n
          ? [
              {},
              ...Array.from({ length: n }, (_, i) => ({
                stroke: css(seriesColor(i)),
                width: i === n - 1 ? 2.5 : 1.5,
                // Earlier attempts recede, but less on dark paper where a faded line all but disappears.
                alpha: i === n - 1 ? 1 : theme === 'dark' ? 0.85 : 0.55,
                spanGaps: true,
                points: { show: false },
              })),
            ]
          : [{}, { stroke: css('--faint'), width: 1, alpha: 0.4 }, { stroke: css('--ink'), width: 2 }],
        plugins: [markersPlugin(marks, labels)],
        hooks: {
          setCursor: [
            (u) => {
              const i = u.cursor.idx
              // The readout follows the raw line, or the latest attempt's.
              const v = i == null ? undefined : (u.data[n || 1][i] as number | null)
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
  }, [height, theme, labels, n])

  const curves = useMemo(() => (attempts.length ? splitAttempts(data, attempts) : undefined), [data, attempts])
  const plotted = useMemo<uPlot.AlignedData>(() => (curves ? align(curves) : [data[0], data[1], smooth(data[1])]), [data, curves])
  // theme/height/labels/n are deps so data is re-applied after the plot is recreated.
  useEffect(() => {
    // After a restart, fit to the attempts' drawn (cut) points rather than every point the run ever logged.
    range.current = clip ? clippedRange(curves ? curves.flatMap((c) => c.map((p) => p[1])) : data[1]) : undefined
    plot.current?.setData(plotted)
  }, [plotted, data, curves, clip, height, theme, labels, n])

  useEffect(() => {
    // After a restart the x axis is the latest attempt's steps, so only its markers are placed on it.
    marks.current = last ? markers.filter((m) => m.step >= last.start_step).map((m) => ({ ...m, step: m.step - last.start_step })) : markers
    plot.current?.redraw(false)
  }, [markers, last, n])

  const [xs, ys] = data
  const latest = xs.length ? { step: last ? attemptAt(xs[xs.length - 1], attempts).step : xs[xs.length - 1], value: ys[ys.length - 1] } : undefined
  const shown = hover ?? latest
  // Hover x is already re-based; the latest point's is re-based above.
  const stepText = (s: number) => (last ? `attempt ${last.number} · step ${s.toLocaleString()}` : `step ${s.toLocaleString()}`)

  return (
    <figure>
      <figcaption className="flex flex-wrap items-baseline justify-between gap-x-3 px-1">
        <span className="font-mono text-sm">{title}</span>
        {shown && (
          <span className="text-sm text-muted">
            {hover ? 'at' : 'latest,'} {stepText(shown.step)}
            <span className={`ml-2 font-display font-semibold text-ink tabular-nums ${labels ? 'text-xl' : 'text-lg'}`}>
              {fmtValue(shown.value)}
            </span>
          </span>
        )}
      </figcaption>
      {n > 0 && labels && (
        <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 px-1 text-sm" aria-label="Attempts">
          {Array.from({ length: n }, (_, i) => (
            <li key={i} className={`flex items-center gap-2 ${i === n - 1 ? 'font-medium' : 'text-muted'}`}>
              <span className="h-[3px] w-5 rounded-full" style={{ background: `var(${seriesColor(i)})` }} aria-hidden />
              Attempt {i ? attempts[i - 1].number : 1}
            </li>
          ))}
        </ul>
      )}
      <div ref={el} className="mt-2 w-full" />
    </figure>
  )
}
