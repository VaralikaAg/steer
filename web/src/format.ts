import type { Probe } from './types'

/** Timestamps are UTC; SQLite can drop the offset, so treat naive ISO strings as UTC. */
export function parseDate(s: string): Date {
  return new Date(/(Z|[+-]\d\d:?\d\d)$/.test(s) ? s : `${s}Z`)
}

export const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

export function fmtTime(s: string | null): string {
  return s ? parseDate(s).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) : '—'
}

/** GPU time: 45 -> "45 min", 192 -> "3 h 12 min", 0.4 -> "<1 min". */
export function fmtMinutes(m: number): string {
  if (m <= 0) return '0 min'
  if (m < 1) return '<1 min'
  const total = Math.round(m)
  const h = Math.floor(total / 60)
  const min = total % 60
  return h ? (min ? `${h} h ${min} min` : `${h} h`) : `${min} min`
}

export const fmtUsd = (v: number) => v.toLocaleString(undefined, { style: 'currency', currency: 'USD' })

/** Compact param values: 0.0003 -> "3e-4", 0.123456 -> "0.1235". */
export function fmtValue(v: unknown): string {
  if (typeof v !== 'number') return String(v)
  if (v !== 0 && Math.abs(v) < 1e-2) return v.toExponential(2).replace(/\.?0+e/, 'e')
  return String(Number(v.toPrecision(4)))
}

/** "Current settings" for the control (index 0), otherwise what the variant changes, e.g. "lr 5e-3". */
export function branchLabel(variants: Probe['variants'], i: number): string {
  if (i === 0) return 'Current settings'
  const control = variants[0] ?? {}
  const entries = Object.entries(variants[i] ?? {})
  const changed = entries.filter(([k, v]) => control[k] !== v)
  return (changed.length ? changed : entries).map(([k, v]) => `${k} ${fmtValue(v)}`).join(', ') || `Setting ${i + 1}`
}
