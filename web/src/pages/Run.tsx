import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from 'react'
import { api, useApi } from '../api'
import { attemptAt, attemptsOf, AttemptsContext, fmtStep, useAttempts } from '../attempts'
import { Chart, type Marker } from '../Chart'
import { fmtMinutes, fmtRange, fmtTime, fmtValue, paramError, parseDate } from '../format'
import { lossPoints, mergeMetrics, orderMetricNames, type LiveCurves, type Metrics } from '../metrics'
import { ProbeRace } from '../ProbeRace'
import { RestartButton } from '../Restart'
import type {
  Change,
  Command,
  DashMsg,
  JournalEntry,
  MetricsResponse,
  Param,
  Probe,
  ProjectInfo,
  RunDetail,
  ShareInfo,
  Suggestion,
  User,
} from '../types'
import { Log, LogRow, Mark, Who, type MarkKind } from '../crew'
import { AgentFeed, CrewPanel, Postmortem, RunJournal } from './Agents'
import { btn, btnPrimary, btnQuiet, CopyButton, Empty, ErrorText, input, PageHeader, panel, sectionTitle, Segmented, Status } from '../ui'

type SendCommand = (cmd: Command) => Promise<void>

/** `share` (a share-link token) shows the run read-only to anyone: no login, no live socket, no controls. */
export function RunPage({ id, user, share, tab: urlTab }: { id: string; user?: User; share?: string; tab?: string }) {
  const base = share ? `/api/share/${share}` : `/api/runs/${id}`
  const [run, setRun] = useState<RunDetail>()
  const [metrics, setMetrics] = useState<Metrics>({})
  const [changes, setChanges] = useState<Change[]>([])
  const [journal, setJournal] = useState<JournalEntry[]>([])
  const [suggestions, setSuggestions] = useState<Suggestion[]>([])
  const [probes, setProbes] = useState<Probe[]>([])
  const [probeCurves, setProbeCurves] = useState<LiveCurves>({})
  const [error, setError] = useState<string>()
  const [socketUp, setSocketUp] = useState(true)
  const lastStep = useRef(-1)

  useEffect(() => {
    let ws: WebSocket | undefined
    let timer: number | undefined
    let retries = 0
    let disposed = false

    const addMetrics = (incoming: MetricsResponse) => {
      for (const points of Object.values(incoming)) {
        for (const [s] of points) lastStep.current = Math.max(lastStep.current, s)
      }
      setMetrics((m) => mergeMetrics(m, incoming))
    }

    // shortcut: a live event landing while journal/changes are being refetched can be dropped until the next reconnect; fine at hackathon event rates.
    const refresh = () =>
      Promise.all([
        api<RunDetail>(base).then(setRun),
        api<Change[]>(`${base}/changes`).then(setChanges),
        api<JournalEntry[]>(`${base}/journal`).then(setJournal),
        api<Suggestion[]>(`${base}/suggestions`).then(setSuggestions),
        api<Probe[]>(`${base}/probes`).then(setProbes),
        api<MetricsResponse>(`${base}/metrics?after_step=${lastStep.current}`).then(addMetrics),
      ]).then(
        () => setError(undefined),
        (e: Error) => setError(e.message),
      )

    // Newest first. A live message can arrive before the probe row does, so `base` stands in until then.
    const patchProbe = (probeId: number, patch: Partial<Probe>, base?: Probe) =>
      setProbes((list) => {
        const old = list.find((p) => p.id === probeId) ?? base
        if (!old) return list
        return [{ ...old, ...patch }, ...list.filter((p) => p.id !== probeId)].sort((a, b) => b.id - a.id)
      })

    const onMessage = (msg: DashMsg) => {
      const now = new Date().toISOString()
      switch (msg.type) {
        case 'metrics': {
          const incoming: MetricsResponse = {}
          for (const p of msg.points) (incoming[p.name] ??= []).push([p.step, p.value])
          addMetrics(incoming)
          setRun((r) => r && { ...r, current_step: Math.max(r.current_step, msg.step) })
          break
        }
        case 'change_applied': {
          const author = msg.author_agent ?? (user && msg.author_user_id === user.id ? user.email : 'another user')
          setRun((r) => r && { ...r, params: r.params.map((p) => (p.name === msg.name ? { ...p, value: msg.new } : p)) })
          // Negative ids keep live rows' keys distinct from persisted ones until the refetch below swaps in the
          // saved row, whose real id lets Undo show without a reload. The server stores the change before broadcasting it.
          setChanges((c) => [
            ...c,
            { id: -(c.length + 1), step: msg.step, param: msg.name, old_value: msg.old, new_value: msg.new, author, created_at: now },
          ])
          api<Change[]>(`${base}/changes`).then(setChanges, () => undefined) // the live row stays if this fails
          break
        }
        case 'event':
          setJournal((j) => [
            ...j,
            { id: -(j.length + 1), step: msg.step, agent: 'sdk', kind: msg.kind, message: msg.message, data: msg.data, created_at: now },
          ])
          break
        case 'status':
          setRun((r) => r && { ...r, status: msg.status, live: msg.live, restartable: msg.restartable ?? r.restartable })
          break
        case 'bye':
          setRun((r) => r && { ...r, live: false })
          break
        case 'agent':
          setJournal((j) => [...j, msg.entry])
          break
        case 'suggestion':
          setSuggestions((list) => [msg.suggestion, ...list.filter((s) => s.id !== msg.suggestion.id)])
          break
        case 'policy':
          setRun((r) => r && { ...r, policy: msg.policy })
          break
        case 'probe':
          patchProbe(msg.probe.id, msg.probe, msg.probe)
          break
        case 'probe_started': {
          const started = { step: msg.step, steps: msg.steps, variants: msg.variants, status: 'running' as const }
          patchProbe(msg.probe_id, started, {
            id: msg.probe_id,
            agent: 'experimenter',
            results: null,
            winner: null,
            created_at: now,
            finished_at: null,
            ...started,
          })
          break
        }
        case 'probe_metrics': {
          const points = lossPoints(msg.points)
          if (!points.length) break
          setProbeCurves((all) => {
            const branches = [...(all[msg.probe_id] ?? [])]
            const curve = branches[msg.branch] ?? []
            const last = curve.at(-1)?.[0] ?? -Infinity
            branches[msg.branch] = curve.concat(points.filter(([k]) => k > last))
            return { ...all, [msg.probe_id]: branches }
          })
          break
        }
        case 'probe_result':
          patchProbe(
            msg.probe_id,
            msg.error
              ? { status: 'failed', results: { error: msg.error }, finished_at: now }
              : { status: 'done', results: { branches: msg.branches ?? [] }, winner: msg.winner ?? null, finished_at: now },
          )
      }
    }

    const connect = () => {
      ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/dash/${id}`)
      ws.onopen = () => {
        retries = 0
        setSocketUp(true)
        refresh() // fill anything missed while the socket was down
      }
      ws.onmessage = (e) => onMessage(JSON.parse(e.data))
      ws.onclose = (e) => {
        if (disposed) return
        setSocketUp(false)
        if (e.code === 4403) return setError('You do not have access to this run.')
        timer = window.setTimeout(connect, Math.min(30_000, 1000 * 2 ** retries++))
      }
    }

    refresh() // don't wait on the socket to show the page
    if (!share) connect() // the live socket needs a login
    return () => {
      disposed = true
      clearTimeout(timer)
      ws?.close()
    }
  }, [id, user, base, share])

  const markers = useMemo<Marker[]>(
    () => [
      ...changes.map((c) => ({ step: c.step, label: `${c.param} ${fmtValue(c.old_value)} → ${fmtValue(c.new_value)}` })),
      ...probes.map((p) => ({ step: p.step, label: `Tested ${p.variants.length} settings`, probe: true })),
    ],
    [changes, probes],
  )
  const attempts = useMemo(() => attemptsOf(journal), [journal])
  const [project, setProject] = useState<ProjectInfo>()
  const projectId = run?.project_id
  useEffect(() => {
    if (projectId !== undefined && !share) api<ProjectInfo>(`/api/projects/${projectId}`).then(setProject, () => undefined) // name is cosmetic
  }, [projectId, share])

  const canShare = !share && run?.role !== 'viewer'
  // The tab lives in the URL (#/runs/7/activity) so refresh and shared links keep it; unknown or forbidden ones fall back.
  const tab: Tab = urlTab === 'activity' || (urlTab === 'share' && canShare) ? urlTab : 'overview'
  const loaded = !!run
  useEffect(() => {
    // A fallback rewrites the URL so it says what's shown (no hashchange, so no extra render or history entry).
    if (loaded && (urlTab ?? 'overview') !== tab)
      history.replaceState(null, '', tabHash(id, share, tab))
  }, [loaded, urlTab, tab, share, id])

  if (!run) return error ? <ErrorText>{error}</ErrorText> : <p className="text-muted">Loading run…</p>

  const ended = run.status === 'finished' || run.status === 'crashed'
  const blocked = share
    ? 'This is a read-only shared view.'
    : ended
    ? 'This run has ended.'
    : run.role === 'viewer'
      ? 'You have view-only access to this project.'
      : !run.live
        ? 'The run isn’t connected right now, so changes are off.'
        : undefined
  const command: SendCommand = (cmd) => api(`/api/runs/${id}/commands`, 'POST', cmd)
  const [primary, ...rest] = orderMetricNames(Object.keys(metrics))
  const postmortem = ended ? journal.findLast((j) => j.agent === 'scribe' && j.kind === 'postmortem') : undefined
  const latest = primary ? metrics[primary][1].at(-1) : undefined
  const now = attemptAt(run.current_step, attempts)
  const restartable = !!run.restartable && !blocked && (run.status === 'running' || run.status === 'paused')
  const facts = [
    ['Model', run.model_family],
    ['Optimizer', run.optimizer],
    ['GPU', run.gpu_info?.name],
    ['Started', fmtTime(run.started_at)],
    ['Agent fixes', run.agent_fixes ? `${run.agent_fixes}, saved ${fmtMinutes(run.gpu_minutes_saved)} of GPU time` : undefined],
  ].filter((f): f is [string, string] => !!f[1])

  return (
    <AttemptsContext value={attempts}>
      <PageHeader
        seed={run.name}
        crumbs={
          share
            ? [{ label: 'Shared run' }]
            : [
                { label: 'Projects', href: '#/projects' },
                { label: project?.name ?? 'Project', href: `#/projects/${run.project_id}` },
                { label: run.name },
              ]
        }
        title={run.name}
        aside={
          canShare && (
            <Controls status={run.status} show={!blocked} command={command}>
              <RestartButton run={run} journal={journal} available={restartable} />
            </Controls>
          )
        }
      >
        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1">
          <Status status={run.status} live={run.live} />
          {!socketUp && !share && <span className="text-sm text-warn">Live updates dropped. Reconnecting…</span>}
          {run.share_expires_at && (
            <span className="text-sm text-muted">Read-only link · expires {fmtTime(run.share_expires_at)}</span>
          )}
        </div>
        <dl className="mt-8 flex flex-wrap items-end gap-x-10 gap-y-6">
          <Readout label={now.attempt > 1 ? `Step, attempt ${now.attempt}` : 'Step'} value={now.step.toLocaleString()} big />
          {latest !== undefined && <Readout label={`Latest ${primary}`} value={fmtValue(latest)} big />}
          <div className="flex flex-wrap gap-x-8 gap-y-4 sm:border-l sm:border-rule sm:pl-10">
            {facts.map(([label, value]) => (
              <Readout key={label} label={label} value={value} />
            ))}
          </div>
        </dl>
      </PageHeader>
      <ErrorText>{error}</ErrorText>
      <Tabs
        value={tab}
        onChange={(t) => (location.hash = tabHash(id, share, t))}
        tabs={[
          { value: 'overview', label: 'Overview' },
          { value: 'activity', label: `Activity (${changes.length + journal.length})` },
          ...(canShare ? [{ value: 'share' as const, label: 'Share' }] : []),
        ]}
      />

      <div role="tabpanel" id={`run-panel-${tab}`} aria-labelledby={`run-tab-${tab}`}>
      {tab === 'overview' && postmortem && <Postmortem entry={postmortem} />}
      {tab === 'overview' && (
        <div className="grid items-start gap-x-10 gap-y-12 lg:grid-cols-[minmax(0,1fr)_320px]">
          <div className="min-w-0 space-y-6">
            <section aria-label="Metrics" className={`${panel} p-4 sm:p-6`}>
              {!primary ? (
                <Empty>No metrics yet. They appear once the training script calls steer.step().</Empty>
              ) : (
                <>
                  <Chart title={primary} data={metrics[primary]} markers={markers} attempts={attempts} height={300} clip />
                  {rest.length > 0 && (
                    <div className="mt-6 grid gap-x-8 gap-y-6 border-t border-rule pt-6 md:grid-cols-2">
                      {rest.map((name) => (
                        <Chart key={name} title={name} data={metrics[name]} markers={markers} attempts={attempts} height={140} labels={false} />
                      ))}
                    </div>
                  )}
                </>
              )}
            </section>
            <ProbeRace probes={probes} live={probeCurves} />
          </div>

          <aside className="space-y-12">
            <CrewPanel run={run} suggestions={suggestions} journal={journal} probes={probes} live={probeCurves} blocked={blocked} />
            <section aria-label="Parameters">
              <h2 className={sectionTitle}>Parameters</h2>
              <p className="mt-1 text-sm text-muted">{blocked ?? 'Changes apply at the next training step.'}</p>
              <div className="mt-4 border-b border-rule">
                {run.params.length === 0 && <Empty>This run didn’t register any parameters.</Empty>}
                {run.params.map((p) => (
                  // Keyed by value: a confirmed change remounts the row, closing the editor.
                  <ParamRow
                    key={`${p.name}=${JSON.stringify(p.value)}`}
                    param={p}
                    last={changes.findLast((c) => c.param === p.name)}
                    disabled={!!blocked}
                    command={command}
                  />
                ))}
              </div>
            </section>
            {!share && (ended || run.status === 'disconnected') && run.params.length > 0 && <RerunPanel params={run.params} />}
          </aside>
        </div>
      )}

      {tab === 'share' && (
        <div className="max-w-xl">
          <SharePanel runId={run.id} owner={run.role === 'owner'} />
        </div>
      )}

      {tab === 'activity' && (
        <div className="grid gap-x-10 gap-y-14 lg:grid-cols-2">
          <div className="lg:col-span-2">
            <Timeline
              changes={changes}
              journal={journal.filter((j) => j.agent === 'sdk')}
              undo={blocked ? undefined : (c) => api(`/api/runs/${id}/changes/${c.id}/undo`, 'POST')}
            />
          </div>
          <AgentFeed entries={journal.filter((j) => j.agent !== 'sdk' && j.agent !== 'scribe')} />
          <RunJournal entries={journal.filter((j) => j.agent === 'scribe' && j.kind !== 'postmortem')} />
        </div>
      )}
      </div>
    </AttemptsContext>
  )
}

type Tab = 'overview' | 'activity' | 'share'
const tabHash = (id: string, share: string | undefined, t: Tab) => `#/${share ? 'share' : 'runs'}/${id}${t === 'overview' ? '' : `/${t}`}`

/** Splits the run page so charts and controls aren't buried under the logs. Arrow keys, Home and End move between tabs. */
function Tabs({ value, onChange, tabs }: { value: Tab; onChange: (t: Tab) => void; tabs: { value: Tab; label: string }[] }) {
  const onKeyDown = (e: KeyboardEvent) => {
    const i = tabs.findIndex((t) => t.value === value)
    const j = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: tabs.length - 1 }[e.key]
    if (j === undefined) return
    e.preventDefault()
    const next = tabs[(j + tabs.length) % tabs.length].value
    onChange(next)
    document.getElementById(`run-tab-${next}`)?.focus()
  }
  return (
    <div role="tablist" aria-label="Run sections" className="-mt-4 mb-8 flex gap-6 border-b border-rule" onKeyDown={onKeyDown}>
      {tabs.map((t) => (
        <button
          key={t.value}
          id={`run-tab-${t.value}`}
          type="button"
          role="tab"
          aria-selected={value === t.value}
          aria-controls={`run-panel-${t.value}`}
          tabIndex={value === t.value ? 0 : -1}
          onClick={() => onChange(t.value)}
          className={`-mb-px border-b-2 pb-3 text-sm font-medium transition-colors ${
            value === t.value ? 'border-ink text-ink' : 'border-transparent text-muted hover:text-ink'
          }`}
        >
          {t.label}
        </button>
      ))}
    </div>
  )
}

/** An instrument readout: a small label over a value; `big` ones are the numbers you glance at. */
function Readout({ label, value, big }: { label: string; value: string; big?: boolean }) {
  return (
    <div className="min-w-0">
      <dt className="text-sm text-muted">{label}</dt>
      <dd className={big ? 'mt-1 font-display text-[44px] leading-none font-semibold tabular-nums' : 'mt-1 text-base font-medium'}>
        {value}
      </dd>
    </div>
  )
}

function Controls({
  status,
  show,
  command,
  children,
}: {
  status: RunDetail['status']
  /** Save checkpoint and Pause/Resume; hidden when the reader can't use them. */
  show: boolean
  command: SendCommand
  /** Extra buttons before the usual ones, e.g. Restart. */
  children?: ReactNode
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string>()
  const send = (type: 'pause' | 'resume' | 'checkpoint') => {
    setBusy(true)
    setError(undefined)
    command({ type })
      .catch((e: Error) => setError(e.message))
      .finally(() => setBusy(false))
  }
  const paused = status === 'paused'

  return (
    <div className="flex flex-col items-end">
      <div className="flex flex-wrap justify-end gap-2">
        {children}
        {show && (
          <>
            <button className={btn} disabled={busy} onClick={() => send('checkpoint')}>
              Save checkpoint
            </button>
            <button className={btnPrimary} disabled={busy} onClick={() => send(paused ? 'resume' : 'pause')}>
              {paused ? 'Resume' : 'Pause'}
            </button>
          </>
        )}
      </div>
      <ErrorText>{error}</ErrorText>
    </div>
  )
}

function ParamRow({ param, last, disabled, command }: { param: Param; last?: Change; disabled: boolean; command: SendCommand }) {
  const { name, value, schema } = param
  const attempts = useAttempts()
  const numeric = schema.type === 'number' || schema.type === 'integer'
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState<string | boolean>(typeof value === 'boolean' ? value : String(value))
  const [state, setState] = useState<{ sent?: boolean; error?: string }>({})

  const submit = (e: FormEvent) => {
    e.preventDefault()
    setState({})
    command({ type: 'set_param', name, value: numeric ? Number(draft) : draft }).then(
      () => setState({ sent: true }),
      (err: Error) => setState({ error: err.message }),
    )
  }
  const range = fmtRange(schema)

  return (
    <div className="border-t border-rule py-3">
      <div className="flex items-end justify-between gap-3">
        <div className="min-w-0">
          <p className="truncate font-mono text-sm text-muted">{name}</p>
          <p className={`mt-0.5 font-mono text-2xl leading-tight font-medium ${state.sent ? 'text-faint' : ''}`}>{fmtValue(value)}</p>
        </div>
        {!editing && !disabled && (
          <button className={`${btnQuiet} h-8`} onClick={() => setEditing(true)} aria-label={`Change ${name}`}>
            Change
          </button>
        )}
      </div>
      {last && !editing && (
        <p className="mt-1 flex items-center gap-2 text-xs text-muted">
          <Mark kind="change" />
          Changed from {fmtValue(last.old_value)} at {fmtStep(last.step, attempts)}
        </p>
      )}
      {editing && (
        <form onSubmit={submit} className="mt-3">
          <div className="flex items-center gap-2">
            {schema.type === 'boolean' ? (
              <label className="flex flex-1 items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  className="size-4 accent-[var(--ink)]"
                  checked={draft === true}
                  onChange={(e) => setDraft(e.target.checked)}
                  disabled={disabled}
                />
                Enabled
              </label>
            ) : (
              <input
                className={`${input} font-mono`}
                type={numeric ? 'number' : 'text'}
                inputMode={numeric ? 'decimal' : undefined}
                min={schema.minimum}
                max={schema.maximum}
                step={schema.type === 'integer' ? 1 : 'any'}
                required={numeric}
                value={draft as string}
                onChange={(e) => setDraft(e.target.value)}
                disabled={disabled}
                aria-label={`New value for ${name}`}
                autoFocus
              />
            )}
            <button className={btnPrimary} disabled={disabled || state.sent}>
              Apply
            </button>
          </div>
          <div className="mt-1.5 flex items-center justify-between gap-2 text-xs text-muted">
            <span>{state.sent ? <span className="text-signal">Sent. Waiting for the run to apply it…</span> : range}</span>
            <button type="button" className="hover:text-ink" onClick={() => setEditing(false)}>
              Cancel
            </button>
          </div>
          <ErrorText>{state.error}</ErrorText>
        </form>
      )}
    </div>
  )
}

type RerunTarget = 'terminal' | 'slurm' | 'notebook'
const RERUN_TARGETS: { value: RerunTarget; label: string }[] = [
  { value: 'terminal', label: 'Terminal' },
  { value: 'slurm', label: 'Slurm' },
  { value: 'notebook', label: 'Colab / Kaggle' },
]

const SHARE_DAYS = [
  { value: '7', label: '7 days' },
  { value: '30', label: '30 days' },
  { value: '90', label: '90 days' },
]

/** Create a read-only link anyone can open without logging in. Owners also see and revoke the run's links. */
function SharePanel({ runId, owner }: { runId: number; owner: boolean }) {
  const [days, setDays] = useState('30')
  const [made, setMade] = useState<{ url: string; expires_at: string }>()
  const [error, setError] = useState<string>()
  const [listKey, setListKey] = useState(0)
  const create = () => {
    setError(undefined)
    api<{ url_path: string; expires_at: string }>(`/api/runs/${runId}/share`, 'POST', { days: Number(days) }).then(
      (r) => {
        setMade({ url: `${location.origin}${location.pathname}${r.url_path}`, expires_at: r.expires_at })
        setListKey((k) => k + 1)
      },
      (e: Error) => setError(e.message),
    )
  }
  return (
    <section aria-label="Share">
      <h2 className={sectionTitle}>Share</h2>
      <p className="mt-1 text-sm text-muted">A read-only link anyone can open without an account. People's emails are hidden.</p>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Segmented label="Link expires after" value={days} options={SHARE_DAYS} onChange={setDays} />
        <button className={btn} onClick={create}>
          Create link
        </button>
      </div>
      {made && (
        <div className="mt-3 flex items-center gap-2 rounded-md border border-rule bg-paper py-1 pr-1 pl-3">
          <code className="min-w-0 flex-1 truncate font-mono text-xs">{made.url}</code>
          <CopyButton text={made.url} label="Copy link" />
        </div>
      )}
      {made && <p className="mt-1.5 text-xs text-muted">Expires {fmtTime(made.expires_at)}. You won't see this link again.</p>}
      <ErrorText>{error}</ErrorText>
      {owner && <ShareList key={listKey} runId={runId} />}
    </section>
  )
}

function ShareList({ runId }: { runId: number }) {
  const shares = useApi<ShareInfo[]>(`/api/runs/${runId}/shares`)
  const [error, setError] = useState<string>()
  const active = shares.data?.filter((s) => !s.revoked_at && new Date(s.expires_at) > new Date()) ?? []
  const revoke = (s: ShareInfo) => {
    if (!confirm('Revoke this link? Anyone using it will lose access.')) return
    api(`/api/runs/${runId}/shares/${s.id}`, 'DELETE').then(shares.reload, (e: Error) => setError(e.message))
  }
  return (
    <>
      {active.length > 0 && (
        <ul className="mt-4 divide-y divide-rule border-t border-rule">
      {active.map((s) => (
        <li key={s.id} className="flex items-center justify-between gap-3 py-2 text-xs text-muted">
          <span className="min-w-0 truncate">
            By {s.created_by ?? 'someone'}, expires {fmtTime(s.expires_at)}
          </span>
          <button className={`${btnQuiet} hover:text-bad`} onClick={() => revoke(s)}>
            Revoke
          </button>
        </li>
      ))}
        </ul>
      )}
      <ErrorText>{error ?? shares.error}</ErrorText>
    </>
  )
}

/** A command that starts the script again with edited params, via the SDK's STEER_OVERRIDES env var. Steer can't
 * start the process itself, so the user runs it wherever the GPU is. */
function RerunPanel({ params }: { params: Param[] }) {
  const [drafts, setDrafts] = useState<Record<string, string | boolean>>(() =>
    Object.fromEntries(params.map((p) => [p.name, typeof p.value === 'boolean' ? p.value : String(p.value)])),
  )
  const [target, setTarget] = useState<RerunTarget>('terminal')
  const invalid = params.some((p) => paramError(p, drafts[p.name]))
  // Every param goes in, not only edited ones: the run may itself have started from overrides or live changes.
  const json = JSON.stringify(
    Object.fromEntries(
      params.map((p) => {
        const d = drafts[p.name]
        return [p.name, p.schema.type === 'number' || p.schema.type === 'integer' ? Number(d) : d]
      }),
    ),
  )
  const sh = `'${json.replaceAll("'", `'\\''`)}'`
  const commands: Record<RerunTarget, string[]> = {
    terminal: [`STEER_OVERRIDES=${sh} python train.py`],
    slurm: [`STEER_OVERRIDES=${sh} sbatch train.sh`, `# If your cluster doesn't pass env vars to jobs, add this to train.sh above the python line:\nexport STEER_OVERRIDES=${sh}`],
    notebook: [`import os\nos.environ["STEER_OVERRIDES"] = ${JSON.stringify(json)}  # run before the cell that calls steer.init`],
  }

  return (
    <section aria-label="Re-run with changes">
      <h2 className={sectionTitle}>Re-run with changes</h2>
      <p className="mt-1 text-sm text-muted">
        Starts from the values this run ended with. Edit any, then run the command where you trained. Replace{' '}
        <span className="font-mono">train.py</span> with your script. Values hard-coded in the script can’t be changed here.
      </p>
      <div className="mt-4 space-y-3">
        {params.map((p) => {
          const d = drafts[p.name]
          const set = (v: string | boolean) => setDrafts((all) => ({ ...all, [p.name]: v }))
          const error = paramError(p, d)
          const numeric = p.schema.type === 'number' || p.schema.type === 'integer'
          return (
            <label key={p.name} className="block">
              <span className="font-mono text-sm text-muted">{p.name}</span>
              {typeof d === 'boolean' ? (
                <span className="mt-1 flex items-center gap-2 text-sm">
                  <input type="checkbox" className="size-4 accent-[var(--ink)]" checked={d} onChange={(e) => set(e.target.checked)} />
                  Enabled
                </span>
              ) : (
                <input
                  className={`${input} mt-1 font-mono`}
                  type={numeric ? 'number' : 'text'}
                  inputMode={numeric ? 'decimal' : undefined}
                  step={p.schema.type === 'integer' ? 1 : 'any'}
                  value={d}
                  onChange={(e) => set(e.target.value)}
                  aria-invalid={!!error}
                />
              )}
              {error && <span className="mt-1 block text-xs text-bad">{error}</span>}
            </label>
          )
        })}
      </div>
      <div className="mt-5">
        <Segmented label="Where you train" value={target} options={RERUN_TARGETS} onChange={setTarget} />
      </div>
      {invalid ? (
        <p className="mt-3 text-sm text-bad">Fix the values above to get a command.</p>
      ) : (
        commands[target].map((cmd) => (
          <div key={cmd} className="mt-3">
            <pre className="overflow-x-auto rounded-md border border-rule bg-paper p-3 font-mono text-xs whitespace-pre-wrap break-all">{cmd}</pre>
            <div className="mt-1 flex justify-end">
              <CopyButton text={cmd} />
            </div>
          </div>
        ))
      )}
    </section>
  )
}

const EVENT_MARK: Record<string, MarkKind> = { guardrail: 'bad', rejected: 'bad', paused: 'warn', resumed: 'ok', attempt: 'change' }

/** Parameter changes and run events in one log, newest first. Changes carry the signal mark used on the charts. */
function Timeline({
  changes,
  journal,
  undo,
}: {
  changes: Change[]
  journal: JournalEntry[]
  undo?: (c: Change) => Promise<unknown> // only when the user can control a live run
}) {
  const [error, setError] = useState<string>()
  // Only the newest change to a param can be undone. Live rows (negative ids) aren't saved yet, so they can't.
  const latest = new Map(changes.map((c) => [c.param, c]))
  const onUndo = (c: Change) => {
    if (!undo || !confirm(`Set ${c.param} back to ${fmtValue(c.old_value)}?`)) return
    undo(c).then(
      () => setError(undefined),
      (e: Error) => setError(e.message),
    )
  }
  const rows = [
    ...changes.map((c) => ({
      key: `c${c.id}`,
      step: c.step,
      at: c.created_at,
      mark: 'change' as const,
      who: c.author,
      text: (
        <>
          <span className="font-mono">{c.param}</span> changed from {fmtValue(c.old_value)} to {fmtValue(c.new_value)}
          {undo && c.id > 0 && latest.get(c.param) === c && (
            <button className={`${btnQuiet} ml-2 h-6`} onClick={() => onUndo(c)}>
              Undo
            </button>
          )}
        </>
      ),
    })),
    ...journal.map((j) => ({ key: `j${j.id}`, step: j.step, at: j.created_at, mark: EVENT_MARK[j.kind], who: null, text: j.message })),
  ].sort((a, b) => b.step - a.step || parseDate(b.at).getTime() - parseDate(a.at).getTime())

  return (
    <>
      <Log
        title="Timeline"
        help="Parameter changes and training events, newest first."
        empty="Nothing has happened yet. Changes and guardrail alerts will show up here."
      >
        {rows.map((r) => (
          <LogRow key={r.key} step={r.step} who={<Who name={r.who} />} at={r.at} mark={r.mark}>
            {r.text}
          </LogRow>
        ))}
      </Log>
      <ErrorText>{error}</ErrorText>
    </>
  )
}
