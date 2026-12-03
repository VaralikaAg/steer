import { createContext, useContext } from 'react'
import type { JournalEntry } from './types'

/** A restart of a live run (F6): attempt `number` begins at stored step `start_step`, shown as its step 0. */
export interface Attempt {
  number: number
  start_step: number
}

/** Attempts 2+ from the run's `attempt` journal entries, oldest first. Live and refetched copies of one entry collapse by number. */
export function attemptsOf(journal: JournalEntry[]): Attempt[] {
  const byNumber = new Map<number, Attempt>()
  for (const j of journal) {
    const d = j.data as Partial<Attempt> | null
    if (j.kind === 'attempt' && typeof d?.number === 'number' && d.number > 1 && typeof d.start_step === 'number')
      byNumber.set(d.number, { number: d.number, start_step: d.start_step })
  }
  return [...byNumber.values()].sort((a, b) => a.start_step - b.start_step)
}

/** Which attempt a stored step belongs to, and the step within it. */
export function attemptAt(step: number, attempts: Attempt[]): { attempt: number; step: number } {
  const a = attempts.findLast((a) => a.start_step <= step)
  return a ? { attempt: a.number, step: step - a.start_step } : { attempt: 1, step }
}

/** "attempt 2 · step 150" once the run has restarted (attempt 1 too, so it isn't ambiguous), else "step 150". */
export function fmtStep(step: number, attempts: Attempt[]): string {
  const at = attemptAt(step, attempts)
  return `${attempts.length ? `attempt ${at.attempt} · ` : ''}step ${at.step.toLocaleString()}`
}

/** The run page provides its attempts so step labels anywhere below it can be re-based. */
export const AttemptsContext = createContext<Attempt[]>([])
export const useAttempts = () => useContext(AttemptsContext)
