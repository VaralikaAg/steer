import type { Param, ParamSchema, ParamValue, Probe } from './types'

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

/** Compact param values: 0.0003 -> "3e-4", 0.001 -> "0.001", 0.123456 -> "0.1235". */
export function fmtValue(v: unknown): string {
  if (typeof v !== 'number') return String(v)
  if (v !== 0 && Math.abs(v) < 1e-3) return v.toExponential(2).replace(/\.?0+e/, 'e')
  return String(Number(v.toPrecision(4)))
}

/** Metric values (loss, acc) keep 4 significant digits, so 1.0002 reads "1.000", not a rounded "1"; 18290.4 -> "18,290". */
export function fmtMetric(v: number): string {
  if (!Number.isFinite(v)) return String(v)
  const a = Math.abs(v)
  if (a >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 })
  if (a !== 0 && a < 1e-3) return v.toExponential(2)
  return v.toPrecision(4)
}

/** "Current settings" for the control (index 0), otherwise what the variant changes, e.g. "lr 5e-3". */
export function branchLabel(variants: Probe['variants'], i: number): string {
  if (i === 0) return 'Current settings'
  const control = variants[0] ?? {}
  const entries = Object.entries(variants[i] ?? {})
  const changed = entries.filter(([k, v]) => control[k] !== v)
  return (changed.length ? changed : entries).map(([k, v]) => `${k} ${fmtValue(v)}`).join(', ') || `Setting ${i + 1}`
}

/** A checkpoint path's file name, e.g. "run-step1200.pt". */
export const basename = (path: string) => path.split(/[\\/]/).at(-1) ?? path

/** What the run does on a restart, e.g. "Restart from fresh weights with lr 0.01". */
export function restartLabel(source: string, params: Record<string, ParamValue> = {}, resetOptimizer = true): string {
  const edits = Object.entries(params).map(([k, v]) => `${k} ${fmtValue(v)}`)
  return `Restart from ${source === 'fresh' ? 'fresh weights' : basename(source)}${edits.length ? ` with ${edits.join(', ')}` : ''}${
    resetOptimizer ? '' : ', keeping the optimizer state'
  }`
}

/** A param's allowed range in words, or undefined when it has none. */
export function fmtRange(schema: ParamSchema): string | undefined {
  const { minimum: lo, maximum: hi } = schema
  if (lo !== undefined && hi !== undefined) return `Between ${fmtValue(lo)} and ${fmtValue(hi)}`
  if (lo !== undefined) return `At least ${fmtValue(lo)}`
  if (hi !== undefined) return `At most ${fmtValue(hi)}`
}

export const isNumeric = (schema: ParamSchema) => schema.type === 'number' || schema.type === 'integer'

/** Each param's value as its edit field holds it: booleans for checkboxes, text otherwise. */
export const paramDrafts = (params: Param[]): Record<string, string | boolean> =>
  Object.fromEntries(params.map((p) => [p.name, typeof p.value === 'boolean' ? p.value : String(p.value)]))

/** An edit field's draft as the value to send: numbers for numeric params. */
export const draftValue = ({ schema }: Param, draft: string | boolean): ParamValue => (isNumeric(schema) ? Number(draft) : draft)

/** Why an edited value is invalid for its param's schema, or undefined if it's fine. */
export function paramError({ schema }: Param, draft: string | boolean): string | undefined {
  if (!isNumeric(schema)) return undefined
  const n = Number(draft)
  if (draft === '' || !Number.isFinite(n)) return 'Enter a number'
  if (schema.type === 'integer' && !Number.isInteger(n)) return 'Enter a whole number'
  if (schema.minimum !== undefined && n < schema.minimum) return `At least ${fmtValue(schema.minimum)}`
  if (schema.maximum !== undefined && n > schema.maximum) return `At most ${fmtValue(schema.maximum)}`
}
