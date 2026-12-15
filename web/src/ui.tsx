import { Fragment, useState, type ReactNode } from 'react'
import { Contours } from './Contours'
import { setThemeChoice, useTheme, type ThemeChoice } from './theme'
import type { RunStatus } from './types'

export const panel = 'rounded-xl border border-rule bg-surface'
export const sectionTitle = 'font-display text-lg font-semibold'
// 16px on phones so iOS doesn't zoom into focused inputs.
export const input =
  'h-9 w-full rounded-md border border-rule bg-surface px-3 text-base text-ink placeholder:text-faint outline-none focus-visible:border-ink focus-visible:outline-none disabled:opacity-50 sm:text-sm'
const btnBase =
  'inline-flex h-9 shrink-0 items-center justify-center gap-2 rounded-md px-3.5 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40'
export const btn = `${btnBase} border border-rule bg-surface text-ink hover:border-faint`
export const btnPrimary = `${btnBase} bg-ink text-paper hover:opacity-85`
export const btnQuiet = `${btnBase} px-2 text-muted hover:text-ink`

const STATUS: Record<RunStatus, { label: string; dot: string }> = {
  running: { label: 'Running', dot: 'bg-ok' },
  paused: { label: 'Paused', dot: 'bg-warn' },
  finished: { label: 'Finished', dot: 'bg-faint' },
  crashed: { label: 'Crashed', dot: 'bg-bad' },
  disconnected: { label: 'Disconnected', dot: 'border border-faint' },
}

/** Status as a word with a small colored dot; a running, connected run gets a soft pulse. */
export function Status({ status, live }: { status: RunStatus; live?: boolean }) {
  const s = STATUS[status] ?? STATUS.disconnected
  return (
    <span className="inline-flex items-center gap-2 text-sm">
      <span className="relative inline-flex size-2">
        {live && status === 'running' && <span className="absolute inline-flex size-full animate-ping rounded-full bg-ok opacity-50" />}
        <span className={`relative inline-flex size-2 rounded-full ${s.dot}`} />
      </span>
      {s.label}
    </span>
  )
}

export function Crumbs({ items }: { items: { label: string; href?: string }[] }) {
  return (
    <nav aria-label="Breadcrumb" className="mb-2 flex min-w-0 items-center gap-2 text-sm text-muted">
      {items.map((it, i) => (
        <Fragment key={i}>
          {i > 0 && (
            <span aria-hidden className="text-faint">
              /
            </span>
          )}
          {it.href ? (
            <a href={it.href} className="truncate hover:text-ink">
              {it.label}
            </a>
          ) : (
            <span className="truncate text-ink" aria-current="page">
              {it.label}
            </span>
          )}
        </Fragment>
      ))}
    </nav>
  )
}

/** A ship's helm; the top handle is the heading, in signal orange. */
export function Logo({ className = 'size-6' }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="2.25" strokeLinecap="round" className={className} aria-hidden>
      <circle cx="16" cy="16" r="8.5" />
      <circle cx="16" cy="16" r="2.25" fill="currentColor" />
      <path d="M16 18.5v11.5M3.3 16h10.2M18.5 16h10.2M7 7l7.2 7.2M25 25l-7.2-7.2M25 7l-7.2 7.2M7 25l7.2-7.2" />
      <path d="M16 2v11.5" stroke="var(--signal)" />
    </svg>
  )
}

/**
 * The title band at the top of a page: breadcrumbs, a display-size title, and the page subject's own terrain
 * (a contour map seeded by `seed`) bleeding to the window edges and up behind the top bar.
 */
export function PageHeader({
  seed,
  crumbs,
  title,
  aside,
  children,
}: {
  seed: string
  crumbs?: { label: string; href?: string }[]
  title: ReactNode
  /** Right-aligned actions, e.g. buttons. */
  aside?: ReactNode
  /** Extra rows under the title (status, facts). */
  children?: ReactNode
}) {
  // -mt pulls the band up through main's top padding (2rem) and the top bar (3.5rem); pt gives that room back.
  return (
    <header className="relative isolate -mt-[5.5rem] mb-10 ml-[calc(50%-50vw)] w-screen border-b border-rule">
      <Contours
        seed={seed}
        // The trail starts at half the width; below xl the title can reach that far, so only draw it at xl, where the title is capped.
        trailClassName="max-xl:hidden"
        className="absolute inset-0 -z-10 size-full text-contour [mask-image:linear-gradient(to_right,transparent_4%,black_40%)]"
      />
      <div className="mx-auto max-w-[1200px] px-4 pt-[6.5rem] pb-9 sm:px-6 sm:pt-[7.5rem] sm:pb-11">
        {crumbs && <Crumbs items={crumbs} />}
        <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
          <h1
            className={`min-w-0 font-display leading-[1.05] font-semibold break-words xl:max-w-[36rem] ${
              // Long run names ("demo: learning rate too high") fit one line at xl instead of wrapping at 52px.
              typeof title === 'string' && title.length > 20 ? 'text-[32px] sm:text-[40px]' : 'text-[36px] sm:text-[52px]'
            }`}
          >
            {title}
          </h1>
          {aside}
        </div>
        {children}
      </div>
    </header>
  )
}

/** A small radio group of buttons (theme, agent autonomy). */
export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
  disabled,
}: {
  label: string
  value: T
  options: { value: T; label: string }[]
  onChange: (v: T) => void
  disabled?: boolean
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-md border border-rule bg-surface p-0.5 text-xs">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          disabled={disabled}
          onClick={() => onChange(o.value)}
          className={`rounded px-2 py-1 font-medium transition-colors disabled:cursor-not-allowed ${
            value === o.value ? 'bg-ink text-paper' : 'text-muted enabled:hover:text-ink disabled:opacity-50'
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

const NEXT_THEME: Record<ThemeChoice, ThemeChoice> = { system: 'light', light: 'dark', dark: 'system' }
const THEME_ICON: Record<ThemeChoice, ReactNode> = {
  system: (
    <>
      <circle cx="10" cy="10" r="6.5" />
      <path d="M10 3.5a6.5 6.5 0 0 1 0 13z" fill="currentColor" stroke="none" />
    </>
  ),
  light: (
    <>
      <circle cx="10" cy="10" r="3.5" />
      <path d="M10 1.75v2M10 16.25v2M1.75 10h2M16.25 10h2M4.2 4.2l1.4 1.4M14.4 14.4l1.4 1.4M15.8 4.2l-1.4 1.4M5.6 14.4l-1.4 1.4" />
    </>
  ),
  dark: <path d="M15.5 12.6A6.5 6.5 0 0 1 7.4 4.5a6.5 6.5 0 1 0 8.1 8.1z" />,
}

/** One quiet button that cycles the theme: system, light, dark. */
export function ThemeToggle() {
  const { choice } = useTheme()
  const label = `Theme: ${choice}. Switch to ${NEXT_THEME[choice]}`
  return (
    <button
      type="button"
      className="inline-flex size-9 shrink-0 items-center justify-center rounded-md text-muted transition-colors hover:text-ink"
      onClick={() => setThemeChoice(NEXT_THEME[choice])}
      aria-label={label}
      title={label}
    >
      <svg
        viewBox="0 0 20 20"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        className="size-[18px]"
        aria-hidden
      >
        {THEME_ICON[choice]}
      </svg>
    </button>
  )
}

export function ErrorText({ children }: { children?: ReactNode }) {
  return children ? (
    <p role="alert" className="mt-2 text-sm text-bad">
      {children}
    </p>
  ) : null
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="py-8 text-center text-sm text-muted">{children}</p>
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle')
  // navigator.clipboard is missing on plain-http non-localhost origins, so go through a promise.
  const copy = () =>
    Promise.resolve()
      .then(() => navigator.clipboard.writeText(text))
      .then(
        () => setState('copied'),
        () => setState('failed'),
      )
  return (
    <button type="button" className={btn} onClick={copy}>
      {state === 'copied' ? 'Copied' : state === 'failed' ? "Couldn't copy, select it instead" : label}
    </button>
  )
}

/** Table header/cell classes shared by the projects, runs and keys tables. */
export const th = 'px-4 py-2.5 text-left text-sm font-medium text-muted'
export const td = 'px-4 py-3'
/**
 * An open, ruled table instead of a boxed one: a firm rule under the header, hairlines between rows, and the
 * outer columns flush with the section title.
 */
export const ledger =
  'overflow-x-auto [&_thead]:border-b [&_thead]:border-ink/25 [&_tbody]:divide-y [&_tbody]:divide-rule [&_:is(th,td):first-child]:pl-0 [&_:is(th,td):last-child]:pr-0'
/** A table row whose first link covers the whole row (see the ::after on it); hovering underlines that link. */
export const rowLink = 'relative [&_a]:decoration-faint [&_a]:underline-offset-4 [&:hover_a]:underline'
