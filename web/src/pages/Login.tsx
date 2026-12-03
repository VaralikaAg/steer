import { useState, type FormEvent } from 'react'
import { api } from '../api'
import { Contours } from '../Contours'
import type { User } from '../types'
import { btnPrimary, ErrorText, input, Logo, ThemeToggle } from '../ui'

/** `signup` comes from the URL (#/signup vs #/login) so reload and Back keep the form the reader chose. */
export function LoginPage({ onAuth, signup }: { onAuth: (user: User) => void; signup: boolean }) {
  const mode = signup ? 'signup' : 'login'
  const [form, setForm] = useState({ email: '', password: '', name: '' })
  const [confirm, setConfirm] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState<string>()
  const [busy, setBusy] = useState(false)

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (signup && form.password !== confirm) return setError("Passwords don't match.")
    setBusy(true)
    setError(undefined)
    const body = signup ? form : { email: form.email, password: form.password }
    api<User>(`/api/auth/${mode}`, 'POST', body)
      .then(onAuth, (err: Error) => setError(err.message))
      .finally(() => setBusy(false))
  }
  const field = (key: keyof typeof form) => ({
    value: form[key],
    onChange: (e: { target: { value: string } }) => setForm({ ...form, [key]: e.target.value }),
    className: `${input} mt-1.5`,
  })

  return (
    <div className="relative grid min-h-svh lg:grid-cols-[minmax(0,7fr)_minmax(420px,5fr)]">
      <div className="absolute top-3 right-3 z-10 sm:top-5 sm:right-5">
        <ThemeToggle />
      </div>
      {/* The terrain: a band on phones, the whole left side on wide screens. */}
      <section className="relative isolate flex min-h-[300px] flex-col justify-between border-b border-rule p-5 sm:p-8 lg:border-r lg:border-b-0 lg:p-12">
        <Contours seed="steer" className="absolute inset-0 -z-10 size-full text-contour" />
        <div className="flex items-center gap-2 font-display text-xl font-semibold">
          <Logo className="size-[22px]" />
          Steer
        </div>
        <div className="mt-24 max-w-[540px] lg:mt-0">
          <h1 className="font-display text-[34px] leading-[1.02] font-semibold sm:text-[44px] lg:text-[52px]">
            Agents that keep your training run on course while it trains.
          </h1>
          <p className="mt-4 max-w-[440px] text-muted sm:text-[17px]">
            They watch the loss, test fixes on a snapshot, apply the one that works and remember what helped for next time.
          </p>
        </div>
      </section>

      <main className="flex items-center justify-center px-5 py-12 sm:px-8">
        <form onSubmit={submit} className="w-full max-w-[360px]">
          <h2 className="font-display text-[30px] leading-tight font-semibold">{signup ? 'Create your account' : 'Sign in'}</h2>
          <p className="mt-1.5 text-muted">{signup ? 'Then create a project to get an API key.' : 'Pick up where your runs are now.'}</p>

          <div className="mt-8 space-y-4">
            {signup && (
              <label className="block text-sm font-medium">
                Name
                <input {...field('name')} autoComplete="name" maxLength={120} />
              </label>
            )}
            <label className="block text-sm font-medium">
              Email
              <input {...field('email')} type="email" autoComplete="email" required />
            </label>
            <label className="block text-sm font-medium">
              Password
              <span className="relative block">
                <input
                  {...field('password')}
                  className={`${input} mt-1.5 pr-16`}
                  type={showPassword ? 'text' : 'password'}
                  autoComplete={signup ? 'new-password' : 'current-password'}
                  minLength={signup ? 8 : undefined}
                  required
                />
                <button
                  type="button"
                  className="absolute top-1/2 right-2 mt-[3px] -translate-y-1/2 rounded px-2 py-1 text-xs font-medium text-muted hover:text-ink"
                  onClick={() => setShowPassword(!showPassword)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  aria-pressed={showPassword}
                >
                  {showPassword ? 'Hide' : 'Show'}
                </button>
              </span>
              {signup && <span className="mt-1.5 block text-xs font-normal text-muted">At least 8 characters.</span>}
            </label>
            {signup && (
              <label className="block text-sm font-medium">
                Confirm password
                <input
                  className={`${input} mt-1.5`}
                  type={showPassword ? 'text' : 'password'}
                  value={confirm}
                  onChange={(e) => setConfirm(e.target.value)}
                  autoComplete="new-password"
                  required
                />
              </label>
            )}
          </div>
          <ErrorText>{error}</ErrorText>
          <button className={`${btnPrimary} mt-7 w-full`} disabled={busy}>
            {signup ? 'Create account' : 'Sign in'}
          </button>
          <p className="mt-6 border-t border-rule pt-5 text-sm text-muted">
            {signup ? 'Already have an account?' : 'New to Steer?'}{' '}
            <button
              type="button"
              className="font-medium text-ink underline decoration-rule underline-offset-4 hover:decoration-ink"
              onClick={() => {
                location.hash = signup ? '#/login' : '#/signup'
                setError(undefined)
              }}
            >
              {signup ? 'Sign in' : 'Create an account'}
            </button>
          </p>
        </form>
      </main>
    </div>
  )
}
