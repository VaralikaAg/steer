import { useState, type FormEvent } from 'react'
import { api } from '../api'
import { CrewGlyph, Log, LogRow, Who, type MarkKind } from '../crew'
import { attemptAt, fmtStep, useAttempts, type Attempt } from '../attempts'
import { branchLabel, cap, fmtTime, fmtValue, restartLabel } from '../format'
import type { LiveCurves } from '../metrics'
import { CREW, type Autonomy, type CrewName, type JournalEntry, type Policy, type Probe, type RunDetail, type Suggestion } from '../types'
import { btn, btnPrimary, btnQuiet, ErrorText, input, panel, sectionTitle, Segmented } from '../ui'

const AUTONOMY: { value: Autonomy; label: string; help: string }[] = [
  { value: 'suggest', label: 'Suggest', help: 'Agents only suggest. Every action waits for you.' },
  { value: 'approve', label: 'Approve', help: 'Agents can pause and save checkpoints on their own. Parameter changes wait for you.' },
  { value: 'auto', label: 'Auto', help: 'Agents apply changes inside the policy limits. Anything else waits for you.' },
]

function title(s: Suggestion, run: RunDetail): string {
  if (s.action === 'restart') return restartLabel(s.args.source ?? 'fresh', s.args.params, s.args.reset_optimizer ?? true)
  if (s.action === 'probe')
    return `Test ${s.args.variants?.length ?? 'several'} settings for ${s.args.steps?.toLocaleString() ?? 'a few'} steps each`
  if (s.action !== 'set_param') {
    return { pause: 'Pause the run', resume: 'Resume the run', checkpoint: 'Save a checkpoint' }[s.action]
  }
  const current = run.params.find((p) => p.name === s.args.name)?.value
  return `${s.args.name} ${current === undefined ? '' : `${fmtValue(current)} → `}${fmtValue(s.args.value)}`
}

type Duty = { state: string; detail?: string; active?: boolean }

/** What each crew member is doing right now, read off the journal, the latest probe and the pending suggestions. */
function duties(
  run: RunDetail,
  journal: JournalEntry[],
  probe: Probe | undefined,
  live: LiveCurves,
  pending: Suggestion[],
  attempts: Attempt[],
): Record<CrewName, Duty> {
  const ended = run.status === 'finished' || run.status === 'crashed'
  const last = (agent: CrewName, kind?: string) => journal.findLast((j) => j.agent === agent && (!kind || j.kind === kind))
  const at = (e: JournalEntry) => fmtStep(e.step, attempts)

  const alert = last('watchdog', 'alert')
  const watchdog: Duty = {
    state: ended
      ? 'Off watch. The run has ended.'
      : !run.live
        ? 'Waiting for the run to reconnect'
        : run.status === 'paused'
          ? 'Holding while the run is paused'
          : 'Watching every step',
    detail: alert ? `Last alert at ${at(alert)}: ${alert.message}` : 'No alerts so far.',
    active: !ended && run.live && run.status === 'running',
  }

  const doc = last('doctor')
  const fixes = pending.filter((s) => s.agent === 'doctor').length
  const doctor: Duty =
    doc?.kind === 'thought'
      ? { state: 'Thinking…', detail: doc.message, active: true }
      : fixes
        ? { state: `Suggested ${fixes === 1 ? 'a fix' : `${fixes} fixes`}. ${fixes === 1 ? 'It waits' : 'They wait'} below for a decision.` }
        : doc
          ? { state: `Diagnosed the run at ${at(doc)}`, detail: doc.message }
          : ended
            ? { state: 'Off duty. The run has ended.' }
            : { state: 'On call', detail: 'Wakes when the Watchdog raises an alert, or when someone asks.' }

  const n = probe?.variants.length ?? 0
  const branches = probe ? (live[probe.id] ?? []) : []
  const b = Math.max(
    0,
    branches.findLastIndex((c) => c?.length),
  )
  const k = branches[b]?.at(-1)?.[0]
  const results = probe?.results && 'branches' in probe.results ? probe.results.branches : undefined
  const experimenter: Duty = !probe
    ? { state: 'Standing by', detail: "Tests the Doctor's fixes side by side, then keeps the best one." }
    : probe.status === 'running'
      ? {
          state: `Testing ${n} settings`,
          detail: `Setting ${b + 1} of ${n}${k === undefined ? '' : `, step ${(k + 1).toLocaleString()} of ${probe.steps.toLocaleString()}`}`,
          active: true,
        }
      : probe.status === 'pending'
        ? { state: `Getting ready to test ${n} settings`, active: true }
        : probe.status === 'failed'
          ? {
              state: `The test at ${fmtStep(probe.step, attempts)} failed`,
              detail: probe.results && 'error' in probe.results ? probe.results.error : undefined,
            }
          : {
              state: `Tested ${n} settings at ${fmtStep(probe.step, attempts)}`,
              detail:
                probe.winner == null
                  ? 'No setting finished cleanly.'
                  : probe.winner === 0
                    ? 'The current settings held up.'
                    : `${branchLabel(results?.map((r) => r.params) ?? probe.variants, probe.winner)} won.`,
            }

  const note = last('scribe')
  const scribe: Duty = !note
    ? { state: 'Nothing to write yet', detail: 'Writes a line for each decision, and a post-mortem when the run ends.' }
    : {
        state:
          note.kind === 'postmortem'
            ? 'Wrote the post-mortem'
            : note.kind === 'lesson'
              ? `Saved a lesson at ${at(note)}`
              : `Wrote the journal at ${at(note)}`,
      }

  return { watchdog, doctor, experimenter, scribe }
}

/** The crew roster with each agent's live state, autonomy, suggestions waiting on a person, and the policy limits. */
export function CrewPanel({
  run,
  suggestions,
  journal,
  probes,
  live,
  blocked,
}: {
  run: RunDetail
  suggestions: Suggestion[]
  journal: JournalEntry[]
  probes: Probe[]
  live: LiveCurves
  blocked?: string
}) {
  const [error, setError] = useState<string>()
  const [asked, setAsked] = useState(false)
  const ended = run.status === 'finished' || run.status === 'crashed'
  // Oldest first: an agent posts its alternatives best first. Nothing can be applied to an ended run.
  const pending = ended ? [] : suggestions.filter((s) => s.status === 'pending').toSorted((a, b) => a.id - b.id)
  const level = AUTONOMY.find((a) => a.value === run.policy.autonomy) ?? AUTONOMY[1]
  // Readers who can't act (shared link, viewer, ended or disconnected run) see the state without the controls.
  const canEdit = !blocked
  const duty = duties(run, journal, probes[0], live, pending, useAttempts())
  const thinking = journal.findLast((j) => j.agent === 'doctor')?.kind === 'thought'

  const call = (p: Promise<unknown>) => {
    setError(undefined)
    return p.catch((e: Error) => setError(e.message))
  }
  const ask = () => call(api(`/api/runs/${run.id}/ask`, 'POST').then(() => setAsked(true)))
  // The server echoes the new policy over the socket, which updates the run.
  const setAutonomy = (autonomy: Autonomy) => call(api(`/api/runs/${run.id}/policy`, 'PUT', { ...run.policy, autonomy }))

  return (
    <section aria-label="Crew">
      <div className="flex items-center justify-between gap-3">
        <h2 className={sectionTitle}>Crew</h2>
        {canEdit ? (
          <Segmented label="Agent autonomy" value={level.value} options={AUTONOMY} onChange={setAutonomy} />
        ) : (
          <span className="text-sm text-muted">
            Autonomy: <span className="font-medium text-ink">{level.label}</span>
          </span>
        )}
      </div>
      <p className="mt-1 text-sm text-muted">{level.help}</p>

      <ol className="mt-4 border-b border-rule">
        {CREW.map((agent) => {
          const d = duty[agent]
          return (
            <li key={agent} className="grid grid-cols-[32px_minmax(0,1fr)] gap-x-2 border-t border-rule py-3.5">
              <span className="relative mt-0.5 text-sea">
                <CrewGlyph agent={agent} className="size-6" />
                {d.active && (
                  <span className="absolute -top-0.5 left-5 flex size-2" aria-hidden>
                    <span className="absolute inline-flex size-full animate-ping rounded-full bg-sea opacity-50" />
                    <span className="relative inline-flex size-2 rounded-full bg-sea" />
                  </span>
                )}
              </span>
              <div className="min-w-0">
                <p className="font-display text-base leading-6 font-semibold text-sea">{cap(agent)}</p>
                <p className="text-sm" aria-live={d.active ? 'polite' : undefined}>
                  {d.state}
                </p>
                {d.detail && <p className="mt-0.5 line-clamp-2 text-sm text-muted">{d.detail}</p>}
                {agent === 'doctor' && canEdit && (
                  <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
                    <button className={`${btn} h-8`} onClick={ask} disabled={thinking}>
                      Ask the Doctor
                    </button>
                    {asked && !thinking && (
                      <span className="text-sm text-muted" aria-live="polite">
                        The answer appears in the agent feed.
                      </span>
                    )}
                  </div>
                )}
              </div>
            </li>
          )
        })}
      </ol>
      <ErrorText>{error}</ErrorText>

      {pending.length > 0 && (
        <div className="mt-6">
          <h3 className="text-sm font-medium">{canEdit ? 'Waiting for you' : 'Waiting for a decision'}</h3>
          <ul className="mt-2 space-y-3" aria-label="Suggestions waiting for a decision">
            {pending.map((s) => (
              <SuggestionCard key={s.id} s={s} run={run} canAct={canEdit} />
            ))}
          </ul>
        </div>
      )}

      {canEdit && (
        <details className="mt-4">
          <summary className="cursor-pointer text-sm text-muted select-none hover:text-ink">Limits</summary>
          {/* Keyed by policy: a saved (or someone else's) change remounts the form with the new values. */}
          <LimitsForm key={JSON.stringify(run.policy)} run={run} />
        </details>
      )}
    </section>
  )
}

const bound = (s: string) => (s.trim() === '' ? null : Number(s))

/** Edit the policy's limits: per-parameter bounds, whether lr may go up, the action rate and the probe budget. */
function LimitsForm({ run }: { run: RunDetail }) {
  const { policy } = run
  const numeric = run.params.filter((p) => p.schema.type === 'number' || p.schema.type === 'integer')
  const [bounds, setBounds] = useState(() =>
    Object.fromEntries(numeric.map((p) => [p.name, (policy.bounds[p.name] ?? [null, null]).map((b) => (b == null ? '' : String(b)))])),
  )
  const [lrUp, setLrUp] = useState(policy.lr_may_increase)
  const [perHour, setPerHour] = useState(String(policy.max_actions_per_hour))
  const [budget, setBudget] = useState(String(policy.probe_budget_steps))
  const [state, setState] = useState<{ busy?: boolean; error?: string }>({})

  const save = (e: FormEvent) => {
    e.preventDefault()
    const next: Policy = {
      ...policy,
      bounds: { ...policy.bounds },
      lr_may_increase: lrUp,
      max_actions_per_hour: Number(perHour),
      probe_budget_steps: Number(budget),
    }
    for (const [name, [lo, hi]] of Object.entries(bounds)) {
      if (lo.trim() === '' && hi.trim() === '') delete next.bounds[name]
      else next.bounds[name] = [bound(lo), bound(hi)]
    }
    setState({ busy: true })
    // On success the server echoes the policy, which remounts this form.
    api(`/api/runs/${run.id}/policy`, 'PUT', next).then(
      () => setState({}),
      (err: Error) => setState({ error: err.message }),
    )
  }
  const small = `${input} h-8 font-mono`

  return (
    <form onSubmit={save} className={`${panel} mt-2 p-4`}>
      <fieldset disabled={state.busy} className="space-y-4">
        <legend className="sr-only">Agent limits</legend>
        {numeric.length > 0 && (
          <div>
            <p className="text-sm text-muted">Agents keep each parameter inside these values. Leave blank for no limit.</p>
            <div className="mt-2 grid grid-cols-[minmax(0,1fr)_76px_76px] items-center gap-x-2 gap-y-2 text-sm">
              <span />
              <span className="text-xs text-muted">Min</span>
              <span className="text-xs text-muted">Max</span>
              {numeric.map((p) => (
                <div key={p.name} className="contents">
                  <span className="truncate font-mono">{p.name}</span>
                  {[0, 1].map((side) => (
                    <input
                      key={side}
                      className={small}
                      type="number"
                      inputMode="decimal"
                      step="any"
                      value={bounds[p.name][side]}
                      onChange={(e) =>
                        setBounds((b) => ({ ...b, [p.name]: side ? [b[p.name][0], e.target.value] : [e.target.value, b[p.name][1]] }))
                      }
                      aria-label={`${side ? 'Maximum' : 'Minimum'} for ${p.name}`}
                    />
                  ))}
                </div>
              ))}
            </div>
          </div>
        )}
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" className="size-4 accent-[var(--ink)]" checked={lrUp} onChange={(e) => setLrUp(e.target.checked)} />
          Allow agents to raise lr
        </label>
        <label className="grid grid-cols-[minmax(0,1fr)_96px] items-center gap-2 text-sm">
          Automatic actions per hour
          <input
            className={small}
            type="number"
            min={0}
            max={100}
            step={1}
            required
            value={perHour}
            onChange={(e) => setPerHour(e.target.value)}
          />
        </label>
        <label className="grid grid-cols-[minmax(0,1fr)_96px] items-center gap-2 text-sm">
          <span>
            Experiment budget
            <span className="block text-xs text-muted">Extra training steps one experiment may use</span>
          </span>
          <input
            className={small}
            type="number"
            min={0}
            max={100000}
            step={1}
            required
            value={budget}
            onChange={(e) => setBudget(e.target.value)}
          />
        </label>
        <button className={btnPrimary} disabled={state.busy}>
          Save limits
        </button>
      </fieldset>
      <ErrorText>{state.error}</ErrorText>
    </form>
  )
}

/** `canAct` false (a reader who can't change the run) shows the suggestion without Apply/Dismiss. */
function SuggestionCard({ s, run, canAct }: { s: Suggestion; run: RunDetail; canAct: boolean }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string>()
  const attempts = useAttempts()
  const resolve = (decision: 'apply' | 'dismiss') => {
    if (decision === 'apply' && s.action === 'restart') {
      const next = attemptAt(run.current_step, attempts).attempt + 1
      if (!confirm(`Restart can't be undone. Attempt ${next} will start at step 0.`)) return
    }
    setBusy(true)
    setError(undefined)
    // On success the server's suggestion message removes this card.
    api(`/api/runs/${run.id}/suggestions/${s.id}/${decision}`, 'POST')
      .catch((e: Error) => setError(e.message))
      .finally(() => setBusy(false))
  }
  return (
    <li className="rounded-lg border border-signal/45 border-l-[3px] border-l-signal bg-surface p-4">
      <p className="flex flex-wrap items-baseline gap-x-2 text-sm">
        <Who name={s.agent} />
        <span className="text-muted">at {fmtStep(s.step, attempts)}</span>
      </p>
      <p className="mt-2 font-mono text-[15px] font-medium">{title(s, run)}</p>
      {s.action === 'probe' && s.args.variants && (
        <ul className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-xs text-muted">
          {s.args.variants.map((_, i) => (
            <li key={i}>{branchLabel(s.args.variants!, i)}</li>
          ))}
        </ul>
      )}
      <p className="mt-1.5 text-sm leading-relaxed">{s.reason}</p>
      {canAct && (
        <div className="mt-3 flex gap-2">
          <button className={btnPrimary} disabled={busy} onClick={() => resolve('apply')}>
            {s.action === 'probe' ? 'Run the test' : s.action === 'set_param' && run.status === 'paused' ? 'Apply and resume' : 'Apply'}
          </button>
          <button className={btnQuiet} disabled={busy} onClick={() => resolve('dismiss')}>
            Dismiss
          </button>
        </div>
      )}
      <ErrorText>{error}</ErrorText>
    </li>
  )
}

const KIND: Record<string, { label?: string; mark?: MarkKind }> = {
  action: { label: 'Acted', mark: 'change' },
  suggestion: { label: 'Suggested', mark: 'suggestion' },
  thought: { label: 'Thinking' },
  diagnosis: { label: 'Diagnosis' },
  alert: { label: 'Alert', mark: 'warn' },
  error: { label: 'Error', mark: 'bad' },
  lesson: { label: 'Lesson saved' },
  restart: { label: 'Restarted', mark: 'change' },
}

function Entries({ title, help, empty, entries }: { title: string; help: string; empty: string; entries: JournalEntry[] }) {
  return (
    <Log title={title} help={help} empty={empty}>
      {entries.toReversed().map((e) => (
        <LogRow
          key={e.id}
          step={e.step}
          who={<Who name={e.agent} />}
          label={KIND[e.kind]?.label}
          at={e.created_at}
          mark={KIND[e.kind]?.mark}
        >
          {e.message}
        </LogRow>
      ))}
    </Log>
  )
}

/** What the agents noticed, concluded and did, newest first. */
export function AgentFeed({ entries }: { entries: JournalEntry[] }) {
  return (
    <Entries
      title="Agent feed"
      help="What the agents noticed, concluded and did."
      empty="The agents are watching. Their notes show up here when something needs attention."
      entries={entries}
    />
  )
}

/** The Scribe's one-line account of each decision, plus lessons it saved. */
export function RunJournal({ entries }: { entries: JournalEntry[] }) {
  return (
    <Entries
      title="Run journal"
      help="A plain account of each decision, written by the Scribe."
      empty="Nothing to tell yet. Each time an agent or a person makes a decision, the Scribe writes a line here."
      entries={entries}
    />
  )
}

/** The Scribe's write-up of an ended run: the closing entry of the log, set apart at the top of the page. */
export function Postmortem({ entry }: { entry: JournalEntry }) {
  const attempts = useAttempts()
  const at = attemptAt(entry.step, attempts)
  return (
    <section
      aria-label="How this run went"
      className="mb-12 grid border-t-2 border-b border-rule border-t-ink grid-cols-[64px_minmax(0,1fr)] sm:grid-cols-[84px_minmax(0,1fr)]"
    >
      <p className="py-5 pr-3 text-right">
        <span className="block text-xs text-muted">Ended{attempts.length > 0 && `, attempt ${at.attempt}`}</span>
        <span className="font-display text-2xl font-semibold tabular-nums">{at.step.toLocaleString()}</span>
      </p>
      <div className="min-w-0 border-l border-rule py-5 pl-5">
        <h2 className={sectionTitle}>How this run went</h2>
        <p className="mt-2 max-w-[68ch] text-[15px] leading-relaxed whitespace-pre-line">{entry.message}</p>
        <p className="mt-3 flex flex-wrap items-baseline gap-x-1.5 text-sm text-muted">
          <Who name="scribe" /> wrote this when the run ended, {fmtTime(entry.created_at)}
        </p>
      </div>
    </section>
  )
}
