import { useMemo, useState } from 'react'
import uPlot from 'uplot'
import { fmtStep, useAttempts } from './attempts'
import { branchLabel, fmtMetric } from './format'
import { align, extent, smooth, type Curve, type LiveCurves } from './metrics'
import { css, useUplot } from './theme'
import type { Probe, ProbeBranch } from './types'
import { input, panel, sectionTitle } from './ui'

// shortcut: more than 8 branches would reuse colors; probes test a handful of settings, so cap the variants server-side if that changes.
const seriesColor = (i: number) => `--series-${(i % 8) + 1}`

/** How much lower the winner's final loss is than the current settings', as a whole percent (the figure the agents quote).
 * None when the current settings diverged: against a blown-up loss every winner reads as "100% lower". */
function margin(branches: ProbeBranch[] | undefined, winner: number): number | undefined {
  if (branches?.[0]?.diverged) return undefined
  const control = branches?.[0]?.final_loss
  const best = branches?.[winner]?.final_loss
  return control && best != null && control > 0 && best < control ? Math.round((1 - best / control) * 100) : undefined
}

/** Per-step probe loss is mostly batch noise, so each branch is drawn and read as its moving average. */
const smoothCurve = (c: Curve): Curve => {
  const ys = smooth(c.map((p) => p[1]))
  return c.map(([k], i) => [k, ys[i]])
}

/** Every branch starts from the same loss, so cap the top at 1.5x that: a branch blowing up runs off the chart instead of flattening the rest. */
function yRange(curves: Curve[]): [number, number] | undefined {
  const ys = curves.flatMap((c) => c.map((p) => p[1])).filter(Number.isFinite)
  if (!ys.length) return undefined
  const first = Math.max(...curves.map((c) => c[0]?.[1] ?? -Infinity))
  const [lo, max] = extent(ys)
  const hi = first > 0 ? Math.min(max, first * 1.5) : max
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.08
  return [lo - pad, hi + pad]
}

/** Labels each diverged line "diverged" where it leaves the top of the chart, so it doesn't just vanish off the edge. */
function divergedPlugin(diverged: boolean[]): uPlot.Plugin {
  return {
    hooks: {
      draw: (u) => {
        const { ctx, bbox } = u
        const px = uPlot.pxRatio
        const top = u.scales.y.max ?? Infinity
        ctx.save()
        ctx.font = `500 ${11 * px}px 'Hanken Grotesk', system-ui, sans-serif`
        ctx.textBaseline = 'top'
        diverged.forEach((d, i) => {
          if (!d) return
          const ys = u.data[i + 1]
          const j = ys.findIndex((y) => y != null && y > top)
          if (j < 0) return
          // Left of where the line leaves (it climbs to the right), unless that would run past the y axis.
          const label = 'diverged ↑'
          const exit = u.valToPos(u.data[0][j], 'x', true)
          const w = ctx.measureText(label).width
          const x = exit - w - 6 * px >= bbox.left ? exit - w - 6 * px : exit + 6 * px
          ctx.fillStyle = css(seriesColor(i))
          ctx.fillText(label, x, bbox.top + 2 * px)
        })
        ctx.restore()
      },
    },
  }
}

function RaceChart({
  curves,
  winner,
  diverged,
  onHover,
}: {
  curves: Curve[]
  winner: number | null
  diverged: boolean[]
  onHover: (step?: number) => void
}) {
  const n = curves.length
  const data = useMemo(() => align(curves), [curves])
  const range = useMemo(() => yRange(curves), [curves])
  const { el } = useUplot(
    () => ({
      height: 220,
      series: [
        {},
        // The winner carries the chart; once there is one, the others step back.
        ...Array.from({ length: n }, (_, i) => ({
          stroke: css(seriesColor(i)),
          width: winner == null ? 1.75 : i === winner ? 3 : 1.5,
          alpha: winner == null || i === winner ? 1 : 0.45,
          spanGaps: true,
          points: { show: false },
        })),
      ],
      hooks: { setCursor: [(u) => onHover(u.cursor.idx == null ? undefined : u.data[0][u.cursor.idx])] },
      plugins: [divergedPlugin(diverged)],
    }),
    data,
    range,
    [n, winner, onHover, diverged.join()],
  )
  return <div ref={el} className="mt-4 w-full" />
}

/**
 * The latest probe (or the `picked` one, an id from the URL) as a race: one loss line per setting, with a legend that is
 * also the result table.
 */
export function ProbeRace({ probes, live, picked, onPick }: { probes: Probe[]; live: LiveCurves; picked?: string; onPick: (id: number) => void }) {
  const [hover, setHover] = useState<number>()
  const attempts = useAttempts()
  const probe = probes.find((p) => String(p.id) === picked) ?? probes[0]
  const branches = probe?.results && 'branches' in probe.results ? probe.results.branches : undefined
  const error = probe?.results && 'error' in probe.results ? probe.results.error : undefined
  const liveCurves = probe && live[probe.id]
  const curves = useMemo<Curve[]>(() => {
    const count = Math.max(probe?.variants.length ?? 0, branches?.length ?? 0)
    return Array.from({ length: count }, (_, i) => smoothCurve(branches?.[i]?.curve.length ? branches[i].curve : (liveCurves?.[i] ?? [])))
  }, [probe, branches, liveCurves])

  if (!probe) return null

  const what = `${curves.length} settings for ${probe.steps.toLocaleString()} steps each from ${fmtStep(probe.step, attempts)}`
  const status = {
    pending: `Getting ready to test ${what}.`,
    running: `Testing ${what}…`,
    done: `Tested ${what}.`,
    failed: `Failed: ${error ?? 'the test stopped before it finished.'}`,
  }[probe.status]
  const won = probe.winner
  const controlDiverged = !!branches?.[0]?.diverged
  const pct = won != null ? margin(branches, won) : undefined
  const hasScores = branches?.some((b) => b.score != null)
  const lossHeader =
    hover !== undefined ? `Step ${hover.toLocaleString()}` : probe.status === 'done' ? 'Final' : 'Latest'
  const lossOf = (i: number) => (hover !== undefined ? new Map(curves[i]).get(hover) : (branches?.[i]?.final_loss ?? curves[i].at(-1)?.[1]))

  return (
    <section aria-label="Experiments" className={`${panel} p-4 sm:p-6`}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className={sectionTitle}>Experiments</h2>
        {probes.length > 1 && (
          <select
            className={`${input} pr-8 sm:max-w-64`}
            value={probe.id}
            onChange={(e) => onPick(Number(e.target.value))}
            aria-label="Choose an experiment"
          >
            {probes.map((p, i) => (
              <option key={p.id} value={p.id}>
                From {fmtStep(p.step, attempts)}
                {i === 0 ? ' (latest)' : ''}
              </option>
            ))}
          </select>
        )}
      </div>
      <p className={`mt-1 text-sm ${probe.status === 'failed' ? 'text-bad' : 'text-muted'}`} aria-live="polite">
        {status} Each setting trains from the same point, then the run rewinds and keeps the best one.
      </p>

      {won != null && (
        <p className="mt-5 flex flex-wrap items-baseline gap-x-4 gap-y-1">
          {won === 0 ? (
            <span className="font-display text-[28px] leading-tight font-semibold">The current settings held up</span>
          ) : controlDiverged ? (
            <>
              <span className="font-display text-[28px] leading-tight font-semibold">The current settings diverged</span>
              <span className="text-base">
                <span className="font-mono font-medium">{branchLabel(probe.variants, won)}</span> recovered
                {branches?.[won]?.final_loss != null && <>, final loss <span className="font-mono">{fmtMetric(branches[won].final_loss!)}</span></>}
              </span>
            </>
          ) : (
            <>
              {pct !== undefined && <span className="font-display text-[44px] leading-none font-semibold tabular-nums">{pct}%</span>}
              <span className="text-base">
                {pct !== undefined ? 'lower loss with ' : 'Kept '}
                <span className="font-mono font-medium">{branchLabel(probe.variants, won)}</span>
                {pct !== undefined ? ' than the current settings' : ', the best of the settings tested'}
              </span>
            </>
          )}
        </p>
      )}

      <RaceChart curves={curves} winner={won} diverged={curves.map((_, i) => !!branches?.[i]?.diverged)} onHover={setHover} />

      <table className="mt-4 w-full text-sm">
        <thead className="border-b border-rule">
          <tr>
            <th className="py-2 pr-4 text-left font-medium text-muted">Setting</th>
            {hasScores && (
              <th
                className="py-2 pr-4 text-right font-medium whitespace-nowrap text-muted"
                title="Average loss over the second half; the winner is the setting with the lowest"
              >
                Avg, 2nd half
              </th>
            )}
            <th className="py-2 text-right font-medium whitespace-nowrap text-muted" title="Smoothed loss">
              {lossHeader}
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-rule">
          {curves.map((_, i) => {
            const b = branches?.[i]
            const loss = lossOf(i)
            const isWinner = won === i
            const recessive = won != null && !isWinner
            const tone = isWinner ? 'font-semibold' : recessive ? 'text-muted' : ''
            return (
              <tr key={i} className="align-top">
                <td className="py-2.5 pr-4">
                  <span className="flex items-center gap-2.5">
                    <span
                      className={`w-5 shrink-0 rounded-full ${isWinner ? 'h-[3px]' : 'h-0.5'} ${recessive ? 'opacity-60' : ''}`}
                      style={{ background: `var(${seriesColor(i)})` }}
                      aria-hidden
                    />
                    <span className={`font-mono ${tone}`}>{branchLabel(probe.variants, i)}</span>
                    {isWinner && <span className="text-xs font-medium">Kept</span>}
                  </span>
                  {b?.diverged && <span className="mt-0.5 block pl-[30px] text-xs text-bad">Diverged</span>}
                </td>
                {hasScores && <td className={`py-2.5 pr-4 text-right font-mono ${tone}`}>{b?.score == null ? '—' : fmtMetric(b.score)}</td>}
                <td className={`py-2.5 text-right font-mono ${tone}`}>
                  {/* A diverged branch's last loss (e.g. 18,290) is noise; the row already says Diverged. */}
                  {loss == null || (b?.diverged && hover === undefined) ? '—' : fmtMetric(loss)}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}
