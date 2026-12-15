// Shapes returned by the Steer API (server/steer_server/api.py) and the dashboard WebSocket.

export type Role = 'owner' | 'controller' | 'viewer'
export type RunStatus = 'running' | 'paused' | 'finished' | 'crashed' | 'disconnected'
export type ParamValue = number | boolean | string

export interface User {
  id: number
  email: string
  name: string
}

/** What the agents' fixes saved: each one is a restart avoided, worth the GPU time trained before it. */
export interface Impact {
  restarts_avoided: number
  runs_rescued: number
  gpu_minutes_saved: number
  usd_saved: number
  usd_per_gpu_hour: number
}

export interface Project {
  id: number
  name: string
  role: Role
  run_count: number
  last_activity: string | null
  impact: Impact
}

export type ProjectInfo = Pick<Project, 'id' | 'name' | 'role' | 'impact'>

export interface ApiKey {
  id: number
  prefix: string
  created_at: string
  last_used_at: string | null
  revoked_at: string | null
}

/** A project's own AI provider key as listed to owners: never the key itself, only its last 4 characters. */
export interface LlmKey {
  id: number
  provider: string
  base_url: string
  model: string
  last4: string
  created_at: string
  last_used_at: string | null
  last_error: string | null
}

/** GET /api/projects/{id}/llm-keys: saved keys in the order they're tried, and each provider's base URL. */
export interface LlmKeys {
  providers: Record<string, string>
  keys: LlmKey[]
}

export interface NewApiKey {
  id: number
  prefix: string
  key: string
}

export interface Run {
  id: number
  project_id: number
  name: string
  status: RunStatus
  model_family: string | null
  optimizer: string | null
  gpu_info: { name: string; memory_gb: number; count: number } | null
  current_step: number
  started_at: string
  ended_at: string | null
  live: boolean
  agent_fixes: number
  gpu_minutes_saved: number
}

export interface ParamSchema {
  type: 'number' | 'integer' | 'boolean' | 'string'
  minimum?: number
  maximum?: number
}

export interface Param {
  name: string
  value: ParamValue
  schema: ParamSchema
}

export type Autonomy = 'suggest' | 'approve' | 'auto'

export interface Policy {
  autonomy: Autonomy
  bounds: Record<string, [number | null, number | null]>
  lr_may_increase: boolean
  max_actions_per_hour: number
  probe_budget_steps: number
}

export interface RunDetail extends Run {
  role: Role
  params: Param[]
  policy: Policy
  /** Only on a share link's view. */
  share_expires_at?: string
  /** The script runs inside `steer.attempts()` and is connected, so it can be restarted (F6). */
  restartable?: boolean
}

/** An agent action waiting for a person (server/steer_server/agents/base.py). */
export interface Suggestion {
  id: number
  step: number
  agent: string
  action: 'set_param' | 'pause' | 'resume' | 'checkpoint' | 'probe' | 'restart'
  args: {
    name?: string
    value?: ParamValue
    probe_id?: number
    steps?: number
    variants?: Record<string, ParamValue>[]
    /** restart: "fresh" or a checkpoint path, the param edits, and whether the optimizer starts empty. */
    source?: string
    params?: Record<string, ParamValue>
    reset_optimizer?: boolean
    attempt?: number
  }
  reason: string
  status: 'pending' | 'applied' | 'dismissed'
  created_at: string
  resolved_at: string | null
}

/** {metricName: [[step, value], ...]} */
export type MetricsResponse = Record<string, [number, number][]>

export interface Change {
  id: number
  step: number
  param: string
  old_value: ParamValue
  new_value: ParamValue
  author: string | null
  created_at: string
}

export interface JournalEntry {
  id: number
  step: number
  agent: string
  kind: string
  message: string
  data: unknown
  created_at: string
}

export interface ProbeBranch {
  params: Record<string, ParamValue>
  score: number | null
  final_loss: number | null
  diverged: boolean
  /** [[step within the branch, loss], ...] */
  curve: [number, number][]
}

/** A speculative probe: each variant trained `steps` steps from the same snapshot, then rewound. variants[0] is the current settings. */
export interface Probe {
  id: number
  step: number
  agent: string
  steps: number
  variants: Record<string, ParamValue>[]
  status: 'pending' | 'running' | 'done' | 'failed'
  results: { branches: ProbeBranch[] } | { error: string } | null
  winner: number | null
  created_at: string
  finished_at: string | null
}

/** What fixed what in an earlier run (server/steer_server/memory.py). */
export interface Lesson {
  id: number
  symptom: string
  fix: { param: string; old: ParamValue; new: ParamValue }
  /** Relative loss change after the fix; >0 means loss went down by that fraction. */
  outcome_delta: number | null
  model_family: string | null
  optimizer: string | null
  run_id: number | null
  run_name: string | null
  created_at: string
}

export type Command = { type: 'set_param'; name: string; value: ParamValue } | { type: 'pause' | 'resume' | 'checkpoint' }

export type DashMsg =
  | { type: 'metrics'; step: number; points: { step: number; name: string; value: number }[] }
  | {
      type: 'change_applied'
      step: number
      name: string
      old: ParamValue
      new: ParamValue
      author_user_id?: number | null
      author_agent?: string | null
    }
  | { type: 'event'; step: number; kind: string; message: string; data?: unknown }
  | { type: 'status'; status: RunStatus; live: boolean; restartable?: boolean }
  | { type: 'bye'; status: string }
  | { type: 'agent'; entry: JournalEntry }
  | { type: 'suggestion'; suggestion: Suggestion }
  | { type: 'policy'; policy: Policy }
  | { type: 'probe'; probe: Probe }
  | { type: 'probe_started'; probe_id: number; step: number; steps: number; variants: Probe['variants'] }
  | { type: 'probe_metrics'; probe_id: number; branch: number; points: { step: number; name: string; value: number }[] }
  | { type: 'probe_result'; probe_id: number; step: number; branches?: ProbeBranch[]; winner?: number | null; error?: string }

/** The project page's live socket: one of its runs connected or changed status. */
export type ProjectMsg = { type: 'run'; run: { id: number; status: RunStatus; live: boolean } }

/** A run's share link as listed to owners (the token itself is shown only once, on creation). */
export interface ShareInfo {
  id: number
  created_at: string
  expires_at: string
  revoked_at: string | null
  created_by: string | null
}

export interface Member {
  user_id: number
  email: string
  name: string
  role: Role
}

/** The agents that live in a run, in the order a problem passes through them. */
export const CREW = ['watchdog', 'doctor', 'experimenter', 'scribe'] as const
export type CrewName = (typeof CREW)[number]
export const isCrew = (s: string | null | undefined): s is CrewName => CREW.includes(s as CrewName)
