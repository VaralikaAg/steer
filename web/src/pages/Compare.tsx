import { useEffect, useMemo, useRef, useState } from 'react'
import uPlot from 'uplot'
import { api, useApi } from '../api'
import { fmtMinutes, fmtValue } from '../format'
import { align, clippedRange, orderMetricNames, smooth, type Curve } from '../metrics'
import { css, themedAxis, useTheme } from '../theme'
import type { MetricsResponse, ProjectInfo, Run } from '../types'
import { ErrorText, input, ledger, PageHeader, sectionTitle, Status, td, th } from '../ui'

// Signal orange (series-2) is reserved for interventions, so runs skip it.
const seriesColor = (i: number) => `--series-${[1, 3, 7][i % 3]}`
// Loss-like metrics improve downwards; everything else (acc, f1…) upwards.
const lowerIsBetter = (metric: string) => /loss|err|perplexity/i.test(metric)

function OverlayChart({ curves }: { curves: Curve[] }) {
  const el = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const range = useRef<[number, number]>(undefined)
  const { theme } = useTheme()
  const n = curves.length
  const data = useMemo(() => align(curves), [curves])

  useEffect(() => {
    const node = el.current!
    const axis = themedAxis()
    const u = new uPlot(
      {
        width: node.clientWidth,
        height: 320,
        legend: { show: false },
        cursor: { y: false, points: { size: 6 } },
        scales: { x: { time: false }, y: { range: (_u, min, max) => range.current ?? uPlot.rangeNum(min, max, 0.1, true) } },
        axes: [
          { ...axis, grid: { show: false } },
          { ...axis, size: 52 },
        ],
        series: [
          {},
          ...Array.from({ length: n }, (_, i) => ({ stroke: css(seriesColor(i)), width: 2, spanGaps: true, points: { show: false } })),
        ],
      },
      [[]],
      node,
    )
    plot.current = u
    const ro = new ResizeObserver(() => u.setSize({ width: node.clientWidth, height: 320 }))
    ro.observe(node)
    return () => {
      ro.disconnect()
      u.destroy()
      plot.current = null
    }
  }, [n, theme])

  // n/theme are deps so data is re-applied after the plot is recreated.
  useEffect(() => {
    range.current = clippedRange(curves.flatMap((c) => c.map((p) => p[1])))
    plot.current?.setData(data)
  }, [data, curves, n, theme])

  return <div ref={el} className="mt-4 w-full" />
}

/** 2–3 runs of one project, one metric overlaid on a shared step axis. Route: #/compare/:projectId/:runId,runId */
export function ComparePage({ projectId, runIds }: { projectId: string; runIds: number[] }) {
  const project = useApi<ProjectInfo>(`/api/projects/${projectId}`)
  const allRuns = useApi<Run[]>(`/api/projects/${projectId}/runs`)
  const [metrics, setMetrics] = useState<MetricsResponse[]>()
  const [error, setError] = useState<string>()
  const [picked, setPicked] = useState<string>()
  const key = runIds.join(',')

  useEffect(() => {
    Promise.all(key.split(',').map((id) => api<MetricsResponse>(`/api/runs/${id}/metrics`))).then(setMetrics, (e: Error) =>
      setError(e.message),
    )
  }, [key])

  const runs = runIds.map((id) => allRuns.data?.find((r) => r.id === id))
  const names = useMemo(() => orderMetricNames([...new Set((metrics ?? []).flatMap(Object.keys))]), [metrics])
  const metric = picked && names.includes(picked) ? picked : names[0]
  const raw = useMemo(() => (metrics ?? []).map((m) => (metric && m[metric]) || []), [metrics, metric])
  // Per-step values are mostly batch noise, so the curves are drawn smoothed; the table reads the raw values.
  const curves = useMemo<Curve[]>(() => raw.map((c) => smooth(c.map((p) => p[1])).map((y, i) => [c[i][0], y])), [raw])
  const name = project.data?.name

  return (
    <div>
      <PageHeader
        seed={`compare-${key}`}
        crumbs={[
          { label: 'Projects', href: '#/projects' },
          { label: name ?? 'Project', href: `#/projects/${projectId}` },
          { label: 'Compare' },
        ]}
        title="Compare runs"
      >
        <p className="mt-3 max-w-xl text-muted">
          {runIds.length} runs on one step axis, for seeing what the agents' fixes did against a run they didn't touch.
        </p>
      </PageHeader>
      <ErrorText>{error ?? project.error ?? allRuns.error}</ErrorText>

      <section>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className={sectionTitle}>
            <span className="font-mono">{metric ?? 'No metrics yet'}</span>
            {metric && <span className="ml-2 text-sm font-normal text-muted">smoothed</span>}
          </h2>
          {names.length > 1 && (
            <select className={`${input} pr-8 sm:max-w-56`} value={metric} onChange={(e) => setPicked(e.target.value)} aria-label="Metric">
              {names.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          )}
        </div>
        <ul className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-sm" aria-label="Legend">
          {runIds.map((id, i) => (
            <li key={id} className="flex items-center gap-2">
              <span className="h-[3px] w-5 rounded-full" style={{ background: `var(${seriesColor(i)})` }} aria-hidden />
              {runs[i]?.name ?? 'Run'} <span className="text-muted">#{id}</span>
            </li>
          ))}
        </ul>
        <OverlayChart curves={curves} />
      </section>

      <div className={`${ledger} mt-10`}>
        <table className="w-full">
          <thead>
            <tr>
              <th className={th}>Run</th>
              <th className={`${th} hidden sm:table-cell`}>Status</th>
              <th className={`${th} hidden text-right sm:table-cell`}>Steps</th>
              <th className={`${th} text-right`}>Best</th>
              <th className={`${th} text-right`}>Final</th>
              <th className={`${th} text-right`}>Fixes</th>
            </tr>
          </thead>
          <tbody>
            {runIds.map((id, i) => {
              const r = runs[i]
              const ys = raw[i]?.map((p) => p[1]) ?? []
              const best = ys.length ? (metric && lowerIsBetter(metric) ? Math.min(...ys) : Math.max(...ys)) : undefined
              return (
                <tr key={id}>
                  <td className={td}>
                    <span className="flex items-center gap-2.5">
                      <span className="h-[3px] w-5 shrink-0 rounded-full" style={{ background: `var(${seriesColor(i)})` }} aria-hidden />
                      <a href={`#/runs/${id}`} className="font-medium whitespace-nowrap underline decoration-faint underline-offset-4 hover:decoration-ink">
                        {r?.name ?? 'Run'}
                      </a>
                      <span className="text-muted">#{id}</span>
                    </span>
                  </td>
                  <td className={`${td} hidden sm:table-cell`}>{r && <Status status={r.status} live={r.live} />}</td>
                  <td className={`${td} hidden text-right tabular-nums sm:table-cell`}>{r?.current_step.toLocaleString()}</td>
                  <td className={`${td} text-right font-mono`}>{best === undefined ? '—' : fmtValue(best)}</td>
                  <td className={`${td} text-right font-mono`}>{ys.length ? fmtValue(ys[ys.length - 1]) : '—'}</td>
                  <td className={`${td} text-right tabular-nums`}>
                    {r?.agent_fixes ? (
                      <span title={`Saved ${fmtMinutes(r.gpu_minutes_saved)} of GPU time`} className="font-medium text-signal">
                        {r.agent_fixes}
                      </span>
                    ) : (
                      <span className="text-faint">—</span>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
