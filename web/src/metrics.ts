import type uPlot from 'uplot'
import type { MetricsResponse } from './types'

/** Per metric: [steps, values], sorted by step — the shape uPlot draws. */
export type Metrics = Record<string, [number[], number[]]>

/** Merge new points into the series. Reconnect refills can overlap live points, so dedupe by step. */
export function mergeMetrics(prev: Metrics, incoming: MetricsResponse): Metrics {
  const next = { ...prev }
  for (const [name, points] of Object.entries(incoming)) {
    const [xs, ys] = prev[name] ?? [[], []]
    const last = xs.at(-1) ?? -Infinity
    if (points.every(([s], i) => s > (i ? points[i - 1][0] : last))) {
      next[name] = [xs.concat(points.map((p) => p[0])), ys.concat(points.map((p) => p[1]))]
    } else {
      const byStep = new Map(xs.map((x, i) => [x, ys[i]]))
      for (const [s, v] of points) byStep.set(s, v)
      const sorted = [...byStep].sort((a, b) => a[0] - b[0])
      next[name] = [sorted.map((p) => p[0]), sorted.map((p) => p[1])]
    }
  }
  return next
}

/** Loss first, then alphabetical. */
export function orderMetricNames(names: string[]): string[] {
  return [...names].sort((a, b) => Number(b === 'loss') - Number(a === 'loss') || a.localeCompare(b))
}

const SMOOTHING = 0.9

/** Debiased exponential moving average, the same smoothing TensorBoard applies to noisy per-step metrics. */
export function smooth(ys: number[], weight = SMOOTHING): number[] {
  let last = 0
  return ys.map((y, i) => {
    last = last * weight + (1 - weight) * y
    return last / (1 - weight ** (i + 1))
  })
}

/**
 * A y range that ignores the first-steps spike: the top stops at 1.2x the 98th percentile, so a loss of 10 at
 * step 5 runs off the chart instead of flattening the next thousand steps. Undefined when nothing needs cutting.
 */
export function clippedRange(ys: number[]): [number, number] | undefined {
  const sorted = ys.filter(Number.isFinite).sort((a, b) => a - b)
  if (sorted.length < 50) return undefined
  const lo = sorted[0]
  const hi = Math.min(sorted.at(-1)!, sorted[Math.floor(sorted.length * 0.98)] * 1.2)
  if (hi >= sorted.at(-1)!) return undefined
  const pad = (hi - lo || 1) * 0.05
  return [lo - pad, hi + pad]
}

/** [min, max] of the finite values; a loop because Math.min(...ys) overflows the stack past ~150k points. */
export function extent(ys: number[]): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const y of ys) {
    if (y < lo) lo = y
    if (y > hi) hi = y
  }
  return [lo, hi]
}

/** Every k-th point plus the last, at most ~`max` points: a chart can't draw more than its pixels, so this keeps live redraws cheap. */
export function sample([xs, ys]: [number[], number[]], max = 4000): [number[], number[]] {
  const k = Math.ceil(xs.length / max)
  if (k <= 1) return [xs, ys]
  const keep = (_: number, i: number) => i % k === 0 || i === xs.length - 1
  return [xs.filter(keep), ys.filter(keep)]
}

/** [[step within the branch, loss], ...] */
export type Curve = [number, number][]
/** Loss points streamed while a probe runs, by probe id then branch index. */
export type LiveCurves = Record<number, Curve[]>

/** The loss in a batch of probe metrics: "loss", else the first metric whose name ends in "loss". */
export function lossPoints(points: { step: number; name: string; value: number }[]): Curve {
  const name = points.some((p) => p.name === 'loss') ? 'loss' : points.find((p) => p.name.endsWith('loss'))?.name
  return points.filter((p) => p.name === name).map((p) => [p.step, p.value])
}

/** One shared x (union of steps) with a null wherever a branch has no point, the shape uPlot draws. */
export function align(curves: Curve[]): uPlot.AlignedData {
  const xs = [...new Set(curves.flatMap((c) => c.map((p) => p[0])))].sort((a, b) => a - b)
  return [
    xs,
    ...curves.map((c) => {
      const byStep = new Map(c)
      return xs.map((x) => {
        const v = byStep.get(x)
        return v !== undefined && Number.isFinite(v) ? v : null
      })
    }),
  ]
}
