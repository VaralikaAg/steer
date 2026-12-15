import { useState, type FormEvent } from 'react'
import { api, useApi } from '../api'
import { fmtMinutes, fmtTime, fmtUsd } from '../format'
import type { Project } from '../types'
import { btn, btnPrimary, btnQuiet, ErrorText, input, ledger, PageHeader, rowLink, td, th } from '../ui'

export function ProjectsPage() {
  const projects = useApi<Project[]>('/api/projects')
  const [creating, setCreating] = useState(false)
  const [name, setName] = useState('')
  const [createError, setCreateError] = useState<string>()
  const [demo, setDemo] = useState<{ busy?: boolean; error?: string }>({})

  const create = (e: FormEvent) => {
    e.preventDefault()
    setCreateError(undefined)
    api<Project>('/api/projects', 'POST', { name: name.trim() }).then(
      (p) => (location.hash = `#/projects/${p.id}`),
      (err: Error) => setCreateError(err.message),
    )
  }

  const startDemo = () => {
    setDemo({ busy: true })
    api<{ project_id: number }>('/api/demo', 'POST').then(
      (d) => (location.hash = `#/projects/${d.project_id}`),
      (err: Error) => setDemo({ error: err.message }),
    )
  }

  return (
    <div>
      <PageHeader
        seed="projects"
        title="Projects"
        aside={
          !creating && (
            <div className="flex flex-wrap gap-2">
              <button className={btnQuiet} onClick={startDemo} disabled={demo.busy}>
                Try a demo run
              </button>
              <button className={btnPrimary} onClick={() => setCreating(true)}>
                New project
              </button>
            </div>
          )
        }
      >
        <p className="mt-3 max-w-xl text-muted">
          Each project holds its runs, the API keys your scripts report with, and the lessons its agents learned.
        </p>
      </PageHeader>

      {creating && (
        <form onSubmit={create} className="mb-10 max-w-xl">
          <label htmlFor="project-name" className="text-sm font-medium">
            Project name
          </label>
          <div className="mt-1.5 flex gap-2">
            <input
              id="project-name"
              className={input}
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="cifar10-resnet"
              maxLength={120}
              required
              autoFocus
            />
            <button className={btnPrimary} disabled={!name.trim()}>
              Create
            </button>
            <button type="button" className={btnQuiet} onClick={() => setCreating(false)}>
              Cancel
            </button>
          </div>
          <ErrorText>{createError}</ErrorText>
        </form>
      )}

      <ErrorText>{demo.error ?? projects.error}</ErrorText>
      <div className={ledger}>
        {projects.data?.length === 0 ? (
          <div className="py-8 text-center text-sm text-muted">
            <p>Create a project to get an API key for your training script.</p>
            <p className="mt-2">
              New here? The demo starts a small run with a learning rate that's too high, so you can watch Steer
              catch it and fix it in under a minute. Nothing to install.
            </p>
            {!creating && (
              <div className="mt-4 flex flex-wrap justify-center gap-2">
                <button className={btnPrimary} onClick={startDemo} disabled={demo.busy}>
                  {demo.busy ? 'Starting…' : 'Try a demo run'}
                </button>
                <button className={btn} onClick={() => setCreating(true)}>
                  New project
                </button>
              </div>
            )}
          </div>
        ) : (
          <table className="w-full">
            <thead>
              <tr>
                <th className={th}>Name</th>
                <th className={`${th} hidden sm:table-cell`}>Your role</th>
                <th className={`${th} text-right`}>Runs</th>
                <th className={`${th} text-right`}>Saved by agents</th>
                <th className={`${th} hidden sm:table-cell`}>Last run started</th>
              </tr>
            </thead>
            <tbody>
              {projects.data?.map((p) => (
                <tr key={p.id} className={rowLink}>
                  <td className={`${td} font-display text-lg font-semibold`}>
                    {/* The link's ::after covers the row, so the whole row is clickable with one tab stop. */}
                    <a href={`#/projects/${p.id}`} className="after:absolute after:inset-0">
                      {p.name}
                    </a>
                  </td>
                  <td className={`${td} hidden capitalize text-muted sm:table-cell`}>{p.role}</td>
                  <td className={`${td} text-right`}>{p.run_count}</td>
                  <td className={`${td} text-right tabular-nums`}>
                    {p.impact.restarts_avoided ? (
                      <>
                        <span className="font-medium text-signal">{fmtMinutes(p.impact.gpu_minutes_saved)}</span>
                        <span className="block text-xs text-muted">{fmtUsd(p.impact.usd_saved)}</span>
                      </>
                    ) : (
                      <span className="text-faint">—</span>
                    )}
                  </td>
                  <td className={`${td} hidden text-muted sm:table-cell`}>{fmtTime(p.last_activity)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
