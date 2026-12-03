import { useState, type FormEvent } from 'react'
import { api, useApi } from '../api'
import { fmtMinutes, fmtTime, fmtUsd, fmtValue } from '../format'
import type { ApiKey, Impact, Lesson, LlmKeys, Member, NewApiKey, ProjectInfo, Role, Run, User } from '../types'
import {
  btn,
  btnPrimary,
  btnQuiet,
  CopyButton,
  Empty,
  ErrorText,
  input,
  ledger,
  PageHeader,
  rowLink,
  sectionTitle,
  Status,
  td,
  th,
} from '../ui'

export function ProjectPage({ id }: { id: string }) {
  const project = useApi<ProjectInfo>(`/api/projects/${id}`)
  const runs = useApi<Run[]>(`/api/projects/${id}/runs`)
  const name = project.data?.name
  const [picked, setPicked] = useState<number[]>([])
  const toggle = (runId: number) =>
    setPicked((p) => (p.includes(runId) ? p.filter((x) => x !== runId) : p.length < MAX_COMPARE ? [...p, runId] : p))

  return (
    <div>
      <PageHeader
        seed={name ?? ''}
        crumbs={[{ label: 'Projects', href: '#/projects' }, { label: name ?? 'Project' }]}
        title={name ?? 'Project'}
      >
        {project.data && <ImpactStrip impact={project.data.impact} />}
      </PageHeader>
      <ErrorText>{project.error ?? runs.error}</ErrorText>

      <section>
        <div className="flex items-center justify-between gap-4">
          <h2 className={sectionTitle}>Runs</h2>
          <div className="flex items-center gap-1">
            <button className={btnQuiet} onClick={runs.reload}>
              Refresh
            </button>
            {(runs.data?.length ?? 0) > 1 && (
              <button
                className={btn}
                disabled={picked.length < 2}
                onClick={() => (location.hash = `#/compare/${id}/${picked.join(',')}`)}
                title="Tick 2 or 3 runs to overlay their curves"
              >
                Compare{picked.length ? ` ${picked.length}` : ''}
              </button>
            )}
          </div>
        </div>
        <div className={`${ledger} mt-3`}>
          {runs.data?.length === 0 ? (
            <Empty>No runs yet. Start a training script with one of this project's API keys.</Empty>
          ) : (
            <table className="w-full">
              <thead>
                <tr>
                  <th className={`${th} w-8`}>
                    <span className="sr-only">Compare</span>
                  </th>
                  <th className={th}>Run</th>
                  <th className={th}>Status</th>
                  <th className={`${th} hidden text-right sm:table-cell`}>Step</th>
                  <th className={`${th} text-right`}>Agent fixes</th>
                  <th className={`${th} hidden sm:table-cell`}>Started</th>
                </tr>
              </thead>
              <tbody>
                {runs.data?.map((r) => (
                  <tr key={r.id} className={rowLink}>
                    <td className={td}>
                      {/* Above the row link's ::after, so ticking doesn't open the run. */}
                      <input
                        type="checkbox"
                        className="relative z-10 size-4 accent-[var(--signal)] align-middle"
                        checked={picked.includes(r.id)}
                        disabled={!picked.includes(r.id) && picked.length >= MAX_COMPARE}
                        onChange={() => toggle(r.id)}
                        aria-label={`Compare ${r.name}`}
                      />
                    </td>
                    <td className={`${td} font-medium`}>
                      {/* The link's ::after covers the row, so the whole row is clickable with one tab stop. */}
                      <a href={`#/runs/${r.id}`} className="after:absolute after:inset-0">
                        {r.name}
                      </a>
                    </td>
                    <td className={td}>
                      <Status status={r.status} live={r.live} />
                    </td>
                    <td className={`${td} hidden text-right sm:table-cell`}>{r.current_step.toLocaleString()}</td>
                    <td className={`${td} text-right tabular-nums`}>
                      {r.agent_fixes ? <span className="font-medium text-signal">{r.agent_fixes}</span> : <span className="text-faint">—</span>}
                    </td>
                    <td className={`${td} hidden text-muted sm:table-cell`}>{fmtTime(r.started_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>

      <LessonsSection projectId={id} />

      {project.data?.role === 'owner' && (
        <div className="mt-16 grid grid-cols-1 gap-16 lg:grid-cols-2 lg:gap-12">
          <KeysSection projectId={id} />
          <MembersSection projectId={id} />
        </div>
      )}
      {project.data?.role === 'owner' && <AiProviderSection projectId={id} />}
      {project.data?.role === 'owner' && <DeleteProjectSection projectId={id} name={project.data.name} />}
    </div>
  )
}

function DeleteProjectSection({ projectId, name }: { projectId: string; name: string }) {
  const [error, setError] = useState<string>()
  const remove = () => {
    const typed = prompt(`This permanently deletes "${name}" with all its runs, metrics, keys and members.\nType the project name to confirm:`)
    if (typed === null) return
    if (typed.trim() !== name.trim()) return setError("The name didn't match, so nothing was deleted.")
    setError(undefined)
    api(`/api/projects/${projectId}`, 'DELETE').then(
      () => (location.hash = '#/projects'),
      (err: Error) => setError(err.message),
    )
  }

  return (
    <section className="mt-16 border-t border-rule pt-6">
      <h2 className={sectionTitle}>Delete project</h2>
      <p className="mt-1 text-sm text-muted">Removes every run, metric, key and member. This can't be undone.</p>
      <button className={`${btn} mt-3 hover:text-bad`} onClick={remove}>
        Delete project
      </button>
      <ErrorText>{error}</ErrorText>
    </section>
  )
}

const MAX_COMPARE = 3

/** The project's running tally of what its agents saved; a quiet line until there is something to count. */
function ImpactStrip({ impact }: { impact: Impact }) {
  if (!impact.restarts_avoided) {
    return <p className="mt-3 text-sm text-muted">No agent fixes yet. Time and money saved will be counted here.</p>
  }
  const stats: [string, string][] = [
    [impact.restarts_avoided.toLocaleString(), impact.restarts_avoided === 1 ? 'restart avoided' : 'restarts avoided'],
    [fmtMinutes(impact.gpu_minutes_saved), 'GPU time saved'],
    [fmtUsd(impact.usd_saved), 'saved'],
  ]
  return (
    <div className="mt-8">
      <dl className="flex flex-wrap items-end gap-x-10 gap-y-5">
        {stats.map(([value, label]) => (
          <div key={label} className="flex flex-col-reverse border-l-2 border-signal pl-3">
            <dt className="mt-1.5 text-sm text-muted">{label}</dt>
            <dd className="font-display text-[34px] leading-none font-semibold tabular-nums sm:text-[44px]">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-xs text-faint">
        Across {impact.runs_rescued} {impact.runs_rescued === 1 ? 'run' : 'runs'}, at {fmtUsd(impact.usd_per_gpu_hour)}/GPU-hour. Each agent fix
        counts as a restart avoided, worth the training time before it.
      </p>
    </div>
  )
}

function outcome(delta: number | null): { value?: string; text: string; tone: string } {
  if (delta == null) return { text: 'Not measured yet', tone: 'text-muted' }
  const pct = Math.round(Math.abs(delta) * 100)
  if (pct === 0) return { value: '0%', text: 'No clear change in loss', tone: 'text-muted' }
  return delta > 0
    ? { value: `−${pct}%`, text: 'Loss after the fix', tone: 'text-ok' }
    : { value: `+${pct}%`, text: 'Loss after the fix', tone: 'text-bad' }
}

/** What fixed what in this project's runs, as a logbook; later runs' agents read these before suggesting a change. */
function LessonsSection({ projectId }: { projectId: string }) {
  const lessons = useApi<Lesson[]>(`/api/projects/${projectId}/lessons`)

  return (
    <section className="mt-16">
      <h2 className={sectionTitle}>Lessons</h2>
      <p className="mt-1 max-w-2xl text-sm text-muted">
        What changing a parameter did in earlier runs. Agents read these before they suggest a fix.
      </p>
      <ErrorText>{lessons.error}</ErrorText>
      {lessons.data?.length === 0 ? (
        <Empty>No lessons yet. Steer saves one each time an agent or a person changes a parameter and the run shows what it did.</Empty>
      ) : (
        <ol className="mt-4 border-t border-ink/25">
          {lessons.data?.map((l) => {
            const o = outcome(l.outcome_delta)
            const model = [l.model_family, l.optimizer].filter(Boolean).join(', ')
            return (
              <li
                key={l.id}
                className="grid gap-x-10 gap-y-3 border-b border-rule py-5 sm:grid-cols-[minmax(0,1fr)_9rem] lg:grid-cols-[10rem_minmax(0,1fr)_10rem]"
              >
                <div className="text-sm text-muted sm:col-span-2 lg:col-span-1">
                  <p>{fmtTime(l.created_at)}</p>
                  <p className="mt-0.5">
                    {l.run_id == null ? (
                      (l.run_name ?? 'Deleted run')
                    ) : (
                      <a href={`#/runs/${l.run_id}`} className="text-ink underline decoration-rule underline-offset-4 hover:decoration-ink">
                        {l.run_name ?? `Run ${l.run_id}`}
                      </a>
                    )}
                    {model && <span className="block">{model}</span>}
                  </p>
                </div>
                <div className="min-w-0">
                  <p className="flex flex-wrap items-baseline gap-x-2 border-l-2 border-signal pl-3 text-[17px]">
                    <span className="font-mono text-[15px] font-medium">{l.fix.param}</span>
                    <span className="text-faint line-through decoration-1">{fmtValue(l.fix.old)}</span>
                    <span aria-label="changed to" className="text-faint">
                      →
                    </span>
                    <span className="font-display font-semibold text-signal">{fmtValue(l.fix.new)}</span>
                  </p>
                  <p className="mt-2 max-w-[68ch] pl-3.5 text-sm text-muted">{l.symptom}</p>
                </div>
                <div className={`${o.tone} pl-3.5 sm:pl-0 sm:text-right`}>
                  {o.value && <p className="font-display text-[26px] leading-none font-semibold">{o.value}</p>}
                  <p className="mt-1 text-xs text-muted">{o.text}</p>
                </div>
              </li>
            )
          })}
        </ol>
      )}
    </section>
  )
}

const snippet = (key: string) => `import steer

steer.init(api_key="${key}", server="${location.origin}", run_name="my-run")
lr = steer.param("lr", 3e-4, min=1e-6, max=1e-2)

for step in ...:
    steer.step(step, loss=loss)`

function KeysSection({ projectId }: { projectId: string }) {
  const base = `/api/projects/${projectId}/keys`
  const keys = useApi<ApiKey[]>(base)
  const [created, setCreated] = useState<NewApiKey>()
  const [error, setError] = useState<string>()

  const run = (action: Promise<unknown>) => {
    setError(undefined)
    action.then(keys.reload, (e: Error) => setError(e.message))
  }
  const revoke = (k: ApiKey) => {
    if (confirm(`Revoke key ${k.prefix}…? Training scripts using it will stop connecting.`)) {
      run(api(`${base}/${k.id}`, 'DELETE'))
    }
  }

  return (
    <section>
      <div className="flex items-center justify-between gap-4">
        <h2 className={sectionTitle}>API keys</h2>
        <button className={btn} onClick={() => run(api<NewApiKey>(base, 'POST').then(setCreated))}>
          Create key
        </button>
      </div>
      <p className="mt-1 text-sm text-muted">Training scripts use a key to report to this project.</p>
      <ErrorText>{error ?? keys.error}</ErrorText>

      {created && (
        <div className="mt-4 rounded-r-lg border-l-2 border-signal bg-surface p-4 sm:p-5">
          <p className="font-medium">Copy this key now. You won't be able to see it again.</p>
          <div className="mt-3 flex items-center gap-2 rounded-md border border-rule bg-paper py-1 pr-1 pl-3">
            <code className="min-w-0 flex-1 font-mono text-sm break-all">{created.key}</code>
            <CopyButton text={created.key} label="Copy key" />
          </div>
          <p className="mt-5 text-sm text-muted">Then add it to your training script:</p>
          <pre className="mt-2 overflow-x-auto rounded-md border border-rule bg-paper px-4 py-3 font-mono text-[13px] leading-relaxed">
            {snippet(created.key)}
          </pre>
          <div className="mt-3 flex flex-wrap gap-2">
            <CopyButton text={snippet(created.key)} label="Copy example" />
            <button className={btnQuiet} onClick={() => setCreated(undefined)}>
              Done
            </button>
          </div>
        </div>
      )}

      {keys.data?.length === 0 ? (
        <Empty>No keys yet.</Empty>
      ) : (
        <ul className="mt-4 divide-y divide-rule border-t border-ink/25">
          {keys.data?.map((k) => (
            <li key={k.id} className="flex items-center gap-3 py-3">
              <div className="min-w-0 flex-1">
                <span className={`font-mono text-sm ${k.revoked_at ? 'text-faint line-through' : ''}`}>{k.prefix}…</span>
                <p className="mt-0.5 text-xs text-muted">
                  Created {fmtTime(k.created_at)}, last used {fmtTime(k.last_used_at)}
                </p>
              </div>
              {k.revoked_at ? (
                <span className="text-xs text-muted">Revoked</span>
              ) : (
                <button className={`${btnQuiet} hover:text-bad`} onClick={() => revoke(k)}>
                  Revoke
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

const PROVIDER_LABEL: Record<string, string> = {
  openai: 'OpenAI',
  anthropic: 'Claude (Anthropic)',
  grok: 'Grok (xAI)',
  gemini: 'Gemini (Google)',
  groq: 'Groq',
  openrouter: 'OpenRouter',
  mistral: 'Mistral',
  deepseek: 'DeepSeek',
  together: 'Together',
  ollama: 'Ollama (local)',
  custom: 'Custom (OpenAI-compatible)',
}

/** The project's own AI keys for the Doctor and Scribe, tried in the order added, then the server's key. */
function AiProviderSection({ projectId }: { projectId: string }) {
  const base = `/api/projects/${projectId}/llm-keys`
  const saved = useApi<LlmKeys>(base)
  const [provider, setProvider] = useState('openai')
  const [customUrl, setCustomUrl] = useState('')
  const [model, setModel] = useState('')
  const [key, setKey] = useState('')
  const [show, setShow] = useState(false)
  const [testing, setTesting] = useState(false)
  const [error, setError] = useState<string>()
  const providers = saved.data?.providers ?? {}

  const add = (e: FormEvent) => {
    e.preventDefault()
    setError(undefined)
    setTesting(true)
    api(base, 'POST', { provider, base_url: customUrl, model, api_key: key })
      .then(
        () => {
          setKey('')
          setShow(false)
          saved.reload()
        },
        (err: Error) => setError(err.message),
      )
      .finally(() => setTesting(false))
  }
  const remove = (id: number) => {
    if (!confirm('Remove this key? The agents stop using it right away.')) return
    setError(undefined)
    api(`${base}/${id}`, 'DELETE').then(saved.reload, (err: Error) => setError(err.message))
  }

  return (
    <section className="mt-16">
      <h2 className={sectionTitle}>AI provider</h2>
      <p className="mt-1 max-w-2xl text-sm text-muted">
        Use your own key for the Doctor and Scribe. Keys are tried in the order you add them, then the server's own key.
        Each key is tested before it's saved, stored encrypted, and never shown again.
      </p>

      <form onSubmit={add} className="mt-4 grid max-w-3xl grid-cols-1 gap-2 sm:grid-cols-2">
        <select className={`${input} pr-8`} value={provider} onChange={(e) => setProvider(e.target.value)} aria-label="Provider">
          {Object.keys(providers).map((p) => (
            <option key={p} value={p}>
              {PROVIDER_LABEL[p] ?? p}
            </option>
          ))}
        </select>
        <input
          className={input}
          value={model}
          onChange={(e) => setModel(e.target.value)}
          placeholder="Model, e.g. gpt-4o-mini"
          aria-label="Model"
          required
        />
        {provider === 'custom' ? (
          <input
            className={`${input} sm:col-span-2`}
            type="url"
            value={customUrl}
            onChange={(e) => setCustomUrl(e.target.value)}
            placeholder="https://your-endpoint.example.com/v1"
            aria-label="Base URL"
            required
          />
        ) : (
          <p className="truncate font-mono text-xs text-muted sm:col-span-2" title={providers[provider]}>
            {providers[provider]}
          </p>
        )}
        <div className="flex gap-2 sm:col-span-2">
          <input
            className={`${input} min-w-0 flex-1 font-mono`}
            type={show ? 'text' : 'password'}
            value={key}
            onChange={(e) => setKey(e.target.value)}
            placeholder={provider === 'ollama' ? 'API key (not needed for Ollama)' : 'API key'}
            aria-label="API key"
            autoComplete="off"
            spellCheck={false}
            required={provider !== 'ollama'}
          />
          <button type="button" className={btn} onClick={() => setShow((s) => !s)} aria-pressed={show}>
            {show ? 'Hide' : 'Show'}
          </button>
          <button className={btnPrimary} disabled={testing}>
            {testing ? 'Testing…' : 'Test and save'}
          </button>
        </div>
      </form>
      <ErrorText>{error ?? saved.error}</ErrorText>

      {saved.data?.keys.length === 0 ? (
        <Empty>No keys yet. The agents use the server's key, if it has one.</Empty>
      ) : (
        <ol className="mt-4 max-w-3xl divide-y divide-rule border-t border-ink/25">
          {saved.data?.keys.map((k) => (
            <li key={k.id} className="flex items-center gap-3 py-3">
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm">
                  {PROVIDER_LABEL[k.provider] ?? k.provider} · <span className="font-mono">{k.model}</span>
                </p>
                <p className="mt-0.5 text-xs text-muted">
                  <span className="font-mono">{k.last4 ? `…${k.last4}` : 'key'}</span> · last used {fmtTime(k.last_used_at)}
                </p>
                {k.last_error && <p className="mt-0.5 text-xs break-words text-bad">Last error: {k.last_error}</p>}
              </div>
              <button className={`${btnQuiet} hover:text-bad`} onClick={() => remove(k.id)} aria-label={`Remove ${k.model} key`}>
                Remove
              </button>
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}

const ROLE_HELP: Record<Role, string> = {
  owner: 'Everything, including keys and members',
  controller: 'Can change parameters and pause runs',
  viewer: 'Can watch runs',
}

function MembersSection({ projectId }: { projectId: string }) {
  const members = useApi<Member[]>(`/api/projects/${projectId}/members`)
  const me = useApi<User>('/api/auth/me')
  const [email, setEmail] = useState('')
  const [role, setRole] = useState<Role>('controller')
  const [error, setError] = useState<string>()

  const add = (e: FormEvent) => {
    e.preventDefault()
    setError(undefined)
    api(`/api/projects/${projectId}/members`, 'POST', { email, role }).then(
      () => {
        setEmail('')
        members.reload()
      },
      (err: Error) => setError(err.message),
    )
  }

  const remove = (m: Member) => {
    const self = m.user_id === me.data?.id
    if (!confirm(self ? 'Remove yourself? You will lose access to this project.' : `Remove ${m.email} from this project?`)) return
    setError(undefined)
    api(`/api/projects/${projectId}/members/${m.user_id}`, 'DELETE').then(
      () => (self ? (location.hash = '#/projects') : members.reload()),
      (err: Error) => setError(err.message),
    )
  }

  const owners = members.data?.filter((m) => m.role === 'owner').length
  return (
    <section>
      <h2 className={`${sectionTitle} flex h-9 items-center`}>Members</h2>
      <p className="mt-1 text-sm text-muted">People need a Steer account before you can add them.</p>

      <form onSubmit={add} className="mt-4 grid grid-cols-[minmax(0,1fr)_auto] gap-2 sm:grid-cols-[minmax(0,1fr)_auto_auto]">
        <input
          className={`${input} col-span-2 sm:col-span-1`}
          type="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          placeholder="teammate@example.com"
          aria-label="Email"
          required
        />
        <select className={`${input} pr-8`} value={role} onChange={(e) => setRole(e.target.value as Role)} aria-label="Role">
          <option value="viewer">Viewer</option>
          <option value="controller">Controller</option>
          <option value="owner">Owner</option>
        </select>
        <button className={btnPrimary}>Add member</button>
      </form>
      <ErrorText>{error ?? members.error}</ErrorText>

      <ul className="mt-4 divide-y divide-rule border-t border-ink/25">
        {members.data?.map((m) => (
          <li key={m.user_id} className="flex items-center justify-between gap-4 py-3">
            <span className="min-w-0 flex-1 truncate text-sm">{m.email}</span>
            <span className="text-right text-sm">
              <span className="capitalize">{m.role}</span>
              <span className="hidden text-xs text-muted sm:block">{ROLE_HELP[m.role]}</span>
            </span>
            {/* The server refuses to remove the last owner, so don't offer it. */}
            {!(m.role === 'owner' && owners === 1) && (
              <button className={`${btnQuiet} hover:text-bad`} onClick={() => remove(m)} aria-label={`Remove ${m.email}`}>
                Remove
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}
