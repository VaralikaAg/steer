import { useEffect, useRef, useState } from 'react'
import uPlot from 'uplot'

export type ThemeChoice = 'system' | 'light' | 'dark'
export type Theme = 'light' | 'dark'

const KEY = 'steer-theme'
const media = matchMedia('(prefers-color-scheme: dark)')

function readChoice(): ThemeChoice {
  try {
    const v = localStorage.getItem(KEY)
    return v === 'light' || v === 'dark' ? v : 'system'
  } catch {
    return 'system' // storage blocked (private mode, sandboxed iframe)
  }
}

const resolve = (c: ThemeChoice): Theme => (c === 'system' ? (media.matches ? 'dark' : 'light') : c)

// One shared store so every useTheme() caller (toggle, charts) sees the same theme.
let choice = readChoice()
const listeners = new Set<() => void>()
function apply() {
  document.documentElement.dataset.theme = resolve(choice)
  listeners.forEach((l) => l())
}
media.addEventListener('change', () => choice === 'system' && apply())

export function setThemeChoice(next: ThemeChoice) {
  choice = next
  try {
    if (next === 'system') localStorage.removeItem(KEY)
    else localStorage.setItem(KEY, next)
  } catch {
    /* the choice still applies for this page view */
  }
  apply()
}

export function useTheme() {
  const [, rerender] = useState(0)
  useEffect(() => {
    const l = () => rerender((n) => n + 1)
    listeners.add(l)
    return () => void listeners.delete(l)
  }, [])
  return { choice, theme: resolve(choice) }
}

/** A CSS custom property's value for the current theme (canvas charts can't use var()). */
export const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()

/** Recessive axis styling read from the current theme; call it when (re)creating a plot. */
export const themedAxis = (): uPlot.Axis => ({
  stroke: css('--muted'),
  grid: { stroke: css('--rule'), width: 1 },
  ticks: { show: false },
  font: `12px 'Hanken Grotesk', system-ui, sans-serif`,
})

/**
 * A uPlot in the returned `el`, built from `options()` when `deps` or the theme change and kept at the container's width.
 * `data` and the y `range` (undefined fits the data) are re-applied after each rebuild; memoize both so hover re-renders don't reset them.
 */
export function useUplot(
  options: () => Pick<uPlot.Options, 'height' | 'series' | 'hooks' | 'plugins'>,
  data: uPlot.AlignedData,
  range: [number, number] | undefined,
  deps: unknown[],
) {
  const el = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const yRange = useRef(range)
  const { theme } = useTheme()
  useEffect(() => {
    const node = el.current!
    const axis = themedAxis()
    const { height, ...rest } = options()
    const u = new uPlot(
      {
        width: node.clientWidth,
        height,
        legend: { show: false },
        cursor: { y: false, points: { size: 6 } },
        scales: { x: { time: false }, y: { range: (_u, min, max) => yRange.current ?? uPlot.rangeNum(min, max, 0.1, true) } },
        // Horizontal gridlines only: values are read across, steps from the markers and the hover readout.
        axes: [
          { ...axis, grid: { show: false } },
          // As many decimals as the tick spacing needs: uPlot's default stops at 3, so a loss settling at 1.0001 read "1, 1, 1".
          {
            ...axis,
            values: (_u, splits, _i, _space, incr) => splits.map((v) => v.toFixed(Math.min(9, Math.max(0, -Math.floor(Math.log10(incr) + 1e-9))))),
            // Wide enough for the longest label (e.g. 1.0000072 when a loss barely moves), so none is cut off at the edge.
            size: (_u, values) => Math.max(52, ...(values ?? []).map((v) => v.length * 7.5 + 14)),
          },
        ],
        ...rest,
      },
      [[]],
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
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the options are rebuilt only when `deps` say so
  }, [theme, ...deps])
  // theme/deps are deps so data is re-applied after the plot is recreated.
  useEffect(() => {
    yRange.current = range
    plot.current?.setData(data)
    // oxlint-disable-next-line react-hooks/exhaustive-deps
  }, [data, range, theme, ...deps])
  return { el, plot }
}

// Signal orange (series-2) is reserved for interventions, so compared runs and attempts skip it.
export const seriesColor = (i: number) => `--series-${[1, 3, 7][i % 3]}`
