import { useEffect, useState } from 'react'
import { api, ApiError } from './api'
import { ComparePage } from './pages/Compare'
import { LoginPage } from './pages/Login'
import { ProjectPage } from './pages/Project'
import { ProjectsPage } from './pages/Projects'
import { RunPage } from './pages/Run'
import type { User } from './types'
import { btnQuiet, ErrorText, Logo, ThemeToggle } from './ui'

function useHash() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const onChange = () => setHash(location.hash)
    addEventListener('hashchange', onChange)
    return () => removeEventListener('hashchange', onChange)
  }, [])
  return hash
}

export default function App() {
  // Routes: #/login, #/signup, #/projects, #/projects/:id[/ai], #/runs/:id[/:tab[/:probeId]], #/compare/:projectId/:runId,runId[/:metric],
  // #/share/:token[/:tab[/:probeId]] (no login)
  const [page, id, extra, sub] = useHash().replace(/^#\/?/, '').split('/')
  const [user, setUser] = useState<User>()
  const [error, setError] = useState<string>()
  const needsUser = !user && page !== 'login' && page !== 'signup' && page !== 'share'

  useEffect(() => {
    if (!needsUser) return
    // A 401 already redirected to #/login inside api().
    api<User>('/api/auth/me').then(setUser, (e: Error) => {
      if (!(e instanceof ApiError && e.status === 401)) setError(e.message)
    })
  }, [needsUser])

  if (page === 'login' || page === 'signup') {
    return (
      <LoginPage
        signup={page === 'signup'}
        onAuth={(u) => {
          setUser(u)
          location.hash = '#/projects'
        }}
      />
    )
  }
  if (page === 'share' && id) {
    return (
      <div className="min-h-svh">
        <header className="relative z-10">
          <div className="mx-auto flex h-14 max-w-[1200px] items-center justify-between gap-4 px-4 sm:px-6">
            <a href="#/login" className="-ml-1 flex items-center gap-2 rounded-md px-1 font-display text-xl font-semibold">
              <Logo className="size-[22px]" />
              Steer
            </a>
            <div className="flex items-center gap-3">
              <span className="hidden text-sm text-muted sm:inline">Shared read-only view</span>
              <ThemeToggle />
            </div>
          </div>
        </header>
        <main className="mx-auto max-w-[1200px] px-4 py-8 sm:px-6">
          <RunPage key={id} id={id} share={id} tab={extra} probe={sub} />
        </main>
      </div>
    )
  }
  if (!user) {
    return <main className="p-6">{error ? <ErrorText>{error}</ErrorText> : <p className="text-muted">Loading…</p>}</main>
  }

  const logout = () =>
    api('/api/auth/logout', 'POST').then(
      () => {
        setUser(undefined)
        location.hash = '#/login'
      },
      (e: Error) => setError(e.message),
    )

  return (
    <div className="min-h-svh">
      {/* No rule underneath: each page's PageHeader terrain runs up behind the bar. */}
      <header className="relative z-10">
        <div className="mx-auto flex h-14 max-w-[1200px] items-center justify-between gap-4 px-4 sm:px-6">
          <a href="#/projects" className="-ml-1 flex items-center gap-2 rounded-md px-1 font-display text-xl font-semibold">
            <Logo className="size-[22px]" />
            Steer
          </a>
          <div className="flex min-w-0 items-center gap-1">
            <span className="mr-2 hidden truncate text-sm text-muted sm:inline">{user.name || user.email}</span>
            <ThemeToggle />
            <button className={btnQuiet} onClick={logout}>
              Log out
            </button>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-[1200px] px-4 py-8 sm:px-6">
        <ErrorText>{error}</ErrorText>
        {page === 'compare' && id && extra ? (
          <ComparePage
            key={`${id}/${extra}`}
            projectId={id}
            runIds={extra.split(',').map(Number).filter(Number.isInteger)}
            metric={sub}
          />
        ) : page === 'runs' && id ? (
          <RunPage key={id} id={id} user={user} tab={extra} probe={sub} />
        ) : page === 'projects' && id ? (
          <ProjectPage key={id} id={id} user={user} section={extra} />
        ) : (
          <ProjectsPage />
        )}
      </main>
    </div>
  )
}
