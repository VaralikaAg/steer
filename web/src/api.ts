import { useCallback, useEffect, useState } from 'react'

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

/** FastAPI errors are `{detail: string}` or, for validation, `{detail: [{loc, msg}]}`. */
function detailMessage(body: unknown): string | undefined {
  const detail = (body as { detail?: unknown } | null)?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => {
        const field = d.loc?.at(-1)
        return field && field !== 'body' ? `${field}: ${d.msg}` : d.msg
      })
      .join('; ')
  }
}

export async function api<T = void>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    credentials: 'same-origin',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  // A wrong password is also a 401; only a missing/expired session should bounce to the login page.
  if (res.status === 401 && path !== '/api/auth/login') location.hash = '#/login'
  if (!res.ok) {
    const data = await res.json().catch(() => null) // e.g. a proxy error page instead of JSON
    throw new ApiError(res.status, detailMessage(data) ?? `${res.status} ${res.statusText}`)
  }
  return (res.status === 204 ? undefined : await res.json()) as T
}

/** GET `path` on mount (and when it changes); `reload` refetches. */
export function useApi<T>(path: string) {
  const [data, setData] = useState<T>()
  const [error, setError] = useState<string>()
  const reload = useCallback(() => {
    api<T>(path).then(
      (d) => {
        setData(d)
        setError(undefined)
      },
      (e: Error) => setError(e.message),
    )
  }, [path])
  useEffect(reload, [reload])
  return { data, error, reload }
}
