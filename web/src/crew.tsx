import type { ReactNode } from 'react'
import { attemptAt, useAttempts } from './attempts'
import { cap, fmtTime } from './format'
import { isCrew, type CrewName } from './types'
import { sectionTitle } from './ui'

// Each glyph is drawn on a 20px grid with a 1.6 stroke, in currentColor.
const GLYPHS: Record<CrewName, ReactNode> = {
  // An eye: watches every metrics batch.
  watchdog: (
    <>
      <path d="M2 10c2.2-3.8 4.9-5.6 8-5.6s5.8 1.8 8 5.6c-2.2 3.8-4.9 5.6-8 5.6S4.2 13.8 2 10Z" />
      <circle cx="10" cy="10" r="2.4" />
    </>
  ),
  // A pulse trace: diagnoses.
  doctor: <path d="M1.5 11h4l2-5 3 9 2.2-6 1.3 2h4.5" />,
  // One path forking into three: speculative branches.
  experimenter: (
    <>
      <path d="M2 10h5c2 0 3-4.5 6-4.5h2M7 10h8M7 10c2 0 3 4.5 6 4.5h2" />
      <circle cx="17" cy="5.5" r="1.4" />
      <circle cx="17" cy="10" r="1.4" />
      <circle cx="17" cy="14.5" r="1.4" />
    </>
  ),
  // A nib writing a line: keeps the log.
  scribe: <path d="M4 14.5 13.5 5a1.9 1.9 0 0 1 2.7 2.7L6.7 17.2 3.5 18l.8-3.2ZM12 6.5l2.7 2.7M10 18h7.5" />,
}

export function CrewGlyph({ agent, className = 'size-5' }: { agent: CrewName; className?: string }) {
  return (
    <svg
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden
    >
      {GLYPHS[agent]}
    </svg>
  )
}

/** Who did something in a log row: a crew member in sea with its glyph, a person in ink, nothing for the training script. */
export function Who({ name }: { name: string | null | undefined }) {
  if (isCrew(name))
    return (
      <span className="inline-flex items-center gap-1.5 font-medium text-sea">
        <CrewGlyph agent={name} className="size-4 shrink-0" />
        {cap(name)}
      </span>
    )
  return name && name !== 'sdk' ? <span className="font-medium">{name}</span> : null
}

/** Signal diamonds are changes to the run (as on the charts); dots are conditions. */
const MARKS = {
  change: 'rotate-45 bg-signal',
  suggestion: 'rotate-45 border border-signal bg-paper',
  ok: 'rounded-full bg-ok',
  warn: 'rounded-full bg-warn',
  bad: 'rounded-full bg-bad',
}
export type MarkKind = keyof typeof MARKS

export function Mark({ kind, className = '' }: { kind: MarkKind; className?: string }) {
  return <span className={`size-[7px] shrink-0 ${MARKS[kind]} ${className}`} aria-hidden />
}

/**
 * One ship's-log line: the step in a left gutter, then who, a short label, the time, and the entry itself.
 * `mark` sits on the margin rule between the two.
 */
export function LogRow({
  step,
  who,
  label,
  at,
  mark,
  children,
}: {
  step: number
  who?: ReactNode
  label?: ReactNode
  at: string
  mark?: MarkKind
  children: ReactNode
}) {
  const attempts = useAttempts()
  const pos = attemptAt(step, attempts)
  return (
    <li className="grid grid-cols-[64px_minmax(0,1fr)] border-t border-rule sm:grid-cols-[84px_minmax(0,1fr)]">
      <span className="py-3 pr-3 text-right font-display text-lg leading-6 font-medium tabular-nums">
        {attempts.length > 0 && <span className="block font-sans text-xs font-normal whitespace-nowrap text-muted">attempt {pos.attempt}</span>}
        {pos.step.toLocaleString()}
      </span>
      <div className="relative min-w-0 border-l border-rule py-3 pl-4">
        {mark && <Mark kind={mark} className="absolute top-[21px] -left-[3px]" />}
        <p className="flex flex-wrap items-baseline gap-x-2.5 text-sm leading-6">
          {who}
          {label && <span className="text-muted">{label}</span>}
          <span className="ml-auto text-xs text-faint">{fmtTime(at)}</span>
        </p>
        <div className="mt-0.5 text-[15px] leading-relaxed break-words">{children}</div>
      </div>
    </li>
  )
}

/** A titled log: hairline rows, newest first, scrolling past a screenful. */
export function Log({ title, help, empty, children }: { title: string; help: string; empty: string; children: ReactNode[] }) {
  return (
    <section aria-label={title}>
      <h2 className={sectionTitle}>{title}</h2>
      <p className="mt-1 text-sm text-muted">{help}</p>
      {children.length === 0 ? (
        <p className="mt-4 border-y border-rule py-6 text-sm text-muted">{empty}</p>
      ) : (
        <ol className="mt-4 max-h-[460px] overflow-y-auto border-b border-rule" aria-live="polite">
          {children}
        </ol>
      )}
    </section>
  )
}
