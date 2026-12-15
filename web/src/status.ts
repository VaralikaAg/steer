import { fmtStep, type Attempt } from './attempts'
import { cap } from './format'
import type { JournalEntry, Probe, RunDetail, Suggestion } from './types'

export const ended = (run: RunDetail) => run.status === 'finished' || run.status === 'crashed'

/** Suggestions waiting on a person, oldest first: an agent posts its alternatives best first. Nothing can be applied to an ended run. */
export const pendingOf = (run: RunDetail, suggestions: Suggestion[]) =>
  ended(run) ? [] : suggestions.filter((s) => s.status === 'pending').toSorted((a, b) => a.id - b.id)

/** "falling" / "rising" / "holding steady": the mean of the last 20 points against the 20 before. Undefined below 40 points. */
export function trend(values: number[] | undefined): string | undefined {
  if (!values || values.length < 40) return undefined
  const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length
  const now = mean(values.slice(-20))
  const before = mean(values.slice(-40, -20))
  if (!(before > 0) || !Number.isFinite(now)) return undefined // the ratio means nothing for zero or negative losses
  return now < before * 0.97 ? 'falling' : now > before * 1.03 ? 'rising' : 'holding steady'
}

/** One plain line on what the run is doing now, for the top of the run page. */
export function runSentence({
  run,
  journal,
  pending,
  probe,
  metric,
  values,
  canAct,
  attempts,
}: {
  run: RunDetail
  journal: JournalEntry[]
  pending: Suggestion[]
  probe?: Probe
  metric?: string
  values?: number[]
  canAct: boolean
  attempts: Attempt[]
}): string {
  // The status badge beside this already says Finished / Crashed, so don't repeat it.
  if (run.status === 'finished') return ''
  if (run.status === 'crashed') return 'The script stopped with an error.'
  if (!run.live) return 'Disconnected: the script stopped reporting.'
  const probing = probe?.status === 'running' || probe?.status === 'pending'
  let head: string
  if (run.status === 'paused') {
    const cause = journal.findLast((j) => j.agent === 'sdk' && ['paused', 'guardrail', 'resumed'].includes(j.kind))
    head =
      cause?.kind === 'guardrail'
        ? `Paused by the guardrail at ${fmtStep(cause.step, attempts)}.`
        : cause?.kind === 'paused'
          ? `${cause.message} at ${fmtStep(cause.step, attempts)}.`
          : 'Paused.'
  } else {
    const t = probing ? undefined : trend(values) // probe branches rewind the curve, so no trend while testing
    head = t ? `Training. ${cap(metric ?? 'loss')} is ${t}.` : 'Training.'
  }
  const tail =
    journal.findLast((j) => j.agent === 'doctor')?.kind === 'thought'
      ? 'The Doctor is looking at the run…'
      : probing
        ? 'Testing fixes side by side…'
        : pending.length
          ? canAct
            ? 'Waiting for your decision.'
            : 'Waiting for a decision.'
          : ''
  return tail ? `${head} ${tail}` : head
}
