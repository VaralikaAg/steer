import { useRef, useState, type FormEvent } from 'react'
import { api } from './api'
import { attemptAt, fmtStep, useAttempts } from './attempts'
import { basename, fmtRange, paramError, restartLabel } from './format'
import type { JournalEntry, ParamValue, RunDetail } from './types'
import { btn, btnPrimary, btnQuiet, ErrorText, input, sectionTitle, Segmented } from './ui'

const OPTIMIZER = [
  { value: 'reset', label: 'Reset' },
  { value: 'keep', label: 'Keep' },
] as const

/**
 * Restart a live run (F6): a button that opens a modal to pick the start point, param edits and optimizer state, then confirm.
 * The button shows only while `available`; the dialog stays mounted so a run that disconnects mid-dialog says so instead of vanishing.
 */
export function RestartButton({ run, journal, available }: { run: RunDetail; journal: JournalEntry[]; available: boolean }) {
  const dialog = useRef<HTMLDialogElement>(null)
  // Bumped on each open so the form starts from the run's current values.
  const [opened, setOpened] = useState(0)
  return (
    <>
      {available && (
        <button
          className={btn}
          onClick={() => {
            setOpened((n) => n + 1)
            dialog.current?.showModal()
          }}
        >
          Restart
        </button>
      )}
      <dialog
        ref={dialog}
        aria-labelledby="restart-title"
        className="m-auto max-h-[calc(100svh-2rem)] w-[min(34rem,calc(100vw-2rem))] overflow-y-auto rounded-xl border border-rule bg-surface p-5 text-ink backdrop:bg-black/40 sm:p-6 [[data-theme=dark]_&]:backdrop:bg-black/75"
      >
        {opened > 0 && <RestartForm key={opened} run={run} journal={journal} available={available} close={() => dialog.current?.close()} />}
      </dialog>
    </>
  )
}

function RestartForm({ run, journal, available, close }: { run: RunDetail; journal: JournalEntry[]; available: boolean; close: () => void }) {
  const attempts = useAttempts()
  // Newest first; one entry per file. A tripped guardrail also saves one, as data.checkpoint (null without a model).
  const checkpoints = [
    ...new Map(
      journal.flatMap((j) => {
        const d = j.data as { path?: unknown; checkpoint?: unknown } | null
        const path = j.kind === 'checkpoint' ? d?.path : j.kind === 'guardrail' ? d?.checkpoint : undefined
        return typeof path === 'string' ? [[path, j.step] as const] : []
      }),
    ),
  ].reverse()
  const [from, setFrom] = useState<'fresh' | 'checkpoint'>('fresh')
  const [path, setPath] = useState(checkpoints[0]?.[0] ?? '')
  const [drafts, setDrafts] = useState<Record<string, string | boolean>>(() =>
    Object.fromEntries(run.params.map((p) => [p.name, typeof p.value === 'boolean' ? p.value : String(p.value)])),
  )
  const [optimizer, setOptimizer] = useState<'reset' | 'keep'>('reset')
  const [confirming, setConfirming] = useState(false)
  const [state, setState] = useState<{ busy?: boolean; error?: string }>({})

  const isNumeric = (t: string) => t === 'number' || t === 'integer'
  const invalid = run.params.some((p) => paramError(p, drafts[p.name]))
  // Only edited params are sent.
  const params: Record<string, ParamValue> = Object.fromEntries(
    run.params.flatMap((p) => {
      const v = isNumeric(p.schema.type) ? Number(drafts[p.name]) : drafts[p.name]
      return v === p.value ? [] : [[p.name, v]]
    }),
  )
  const source = from === 'checkpoint' && path ? path : 'fresh'
  const body = { source, params, reset_optimizer: optimizer === 'reset' }
  const next = attemptAt(run.current_step, attempts).attempt + 1

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!available) return
    setState({})
    if (!confirming) return setConfirming(true)
    setState({ busy: true })
    api(`/api/runs/${run.id}/restart`, 'POST', body).then(close, (err: Error) => setState({ error: err.message }))
  }

  return (
    <form onSubmit={submit}>
      <h2 id="restart-title" className={sectionTitle}>
        Restart the run
      </h2>
      {confirming ? (
        <div className="mt-3 space-y-2">
          <p className="font-mono text-[15px] font-medium">{restartLabel(source, params, body.reset_optimizer)}</p>
          <p className="text-sm">
            Restart can't be undone. Attempt {next} will start at step 0.
          </p>
          <p className="text-sm text-muted">Earlier attempts stay on the charts.</p>
        </div>
      ) : (
        <div className="mt-1 space-y-5">
          <p className="text-sm text-muted">The run keeps its page and its GPU. Training starts again at step 0 as attempt {next}.</p>
          <fieldset>
            <legend className="text-sm font-medium">Start from</legend>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              {checkpoints.length > 0 ? (
                <Segmented
                  label="Start from"
                  value={from}
                  options={[
                    { value: 'fresh', label: 'Fresh random weights' },
                    { value: 'checkpoint', label: 'A checkpoint' },
                  ]}
                  onChange={setFrom}
                />
              ) : (
                <p className="text-sm">Fresh random weights</p>
              )}
              {from === 'checkpoint' && (
                <select className={`${input} pr-8`} value={path} onChange={(e) => setPath(e.target.value)} aria-label="Checkpoint">
                  {checkpoints.map(([p, step]) => (
                    <option key={p} value={p}>
                      {fmtStep(step, attempts)} · {basename(p)}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </fieldset>

          {run.params.length > 0 && (
            <details>
              <summary className="cursor-pointer text-sm font-medium select-none">
                Change parameters <span className="font-normal text-muted">(optional{Object.keys(params).length ? `, ${Object.keys(params).length} changed` : ''})</span>
              </summary>
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                {run.params.map((p) => {
                  const d = drafts[p.name]
                  const set = (v: string | boolean) => setDrafts((all) => ({ ...all, [p.name]: v }))
                  const error = paramError(p, d)
                  return (
                    <label key={p.name} className="block min-w-0">
                      <span className="font-mono text-sm text-muted">{p.name}</span>
                      {typeof d === 'boolean' ? (
                        <span className="mt-1 flex items-center gap-2 text-sm">
                          <input type="checkbox" className="size-4 accent-[var(--ink)]" checked={d} onChange={(e) => set(e.target.checked)} />
                          Enabled
                        </span>
                      ) : (
                        <input
                          className={`${input} mt-1 font-mono`}
                          type={isNumeric(p.schema.type) ? 'number' : 'text'}
                          inputMode={isNumeric(p.schema.type) ? 'decimal' : undefined}
                          step={p.schema.type === 'integer' ? 1 : 'any'}
                          value={d}
                          onChange={(e) => set(e.target.value)}
                          aria-invalid={!!error}
                        />
                      )}
                      {(error ?? fmtRange(p.schema)) && (
                        <span className={`mt-1 block text-xs ${error ? 'text-bad' : 'text-muted'}`}>{error ?? fmtRange(p.schema)}</span>
                      )}
                    </label>
                  )
                })}
              </div>
            </details>
          )}

          <fieldset>
            <legend className="text-sm font-medium">Optimizer state</legend>
            <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
              <Segmented label="Optimizer state" value={optimizer} options={[...OPTIMIZER]} onChange={setOptimizer} />
              <span className="text-sm text-muted">{optimizer === 'reset' ? 'Recommended: momentum starts empty.' : 'Keeps momentum from this attempt.'}</span>
            </div>
          </fieldset>
        </div>
      )}
      {!available && <p className="mt-4 text-sm text-bad">The run disconnected; it can’t be restarted now.</p>}
      <ErrorText>{state.error}</ErrorText>
      <div className="mt-6 flex flex-wrap justify-end gap-2">
        <button
          type="button"
          className={btnQuiet}
          onClick={
            confirming
              ? () => {
                  setState({})
                  setConfirming(false)
                }
              : close
          }
        >
          {confirming ? 'Back' : 'Cancel'}
        </button>
        <button className={btnPrimary} disabled={invalid || state.busy || !available}>
          {confirming ? `Restart as attempt ${next}` : 'Continue'}
        </button>
      </div>
    </form>
  )
}
