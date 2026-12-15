import { useEffect, useId, useMemo, useRef, useState } from 'react'

/** Deterministic PRNG so the same seed (a run or project name) always draws the same landscape. */
function rng(seed: string) {
  let h = 2166136261
  for (const c of seed) h = Math.imul(h ^ c.charCodeAt(0), 16777619)
  return () => {
    h = Math.imul(h ^ (h >>> 15), 2246822507)
    h = Math.imul(h ^ (h >>> 13), 3266489909)
    return ((h ^= h >>> 16) >>> 0) / 4294967296
  }
}

type Pt = [number, number]
const f = (v: number) => v.toFixed(1)

/** Closed Catmull-Rom curve through the points, as cubic Béziers. */
function closedPath(pts: Pt[]): string {
  const n = pts.length
  let d = `M${f(pts[0][0])},${f(pts[0][1])}`
  for (let i = 0; i < n; i++) {
    const [p0, p1, p2, p3] = [pts[(i - 1 + n) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]]
    d += `C${f(p1[0] + (p2[0] - p0[0]) / 6)},${f(p1[1] + (p2[1] - p0[1]) / 6)} ${f(p2[0] - (p3[0] - p1[0]) / 6)},${f(p2[1] - (p3[1] - p1[1]) / 6)} ${f(p2[0])},${f(p2[1])}`
  }
  return d + 'Z'
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
// Where index-contour labels may sit, as angles around the basin; the trail comes in from angle π.
const LABEL_ANGLES = [0.3, 0.15, 0.45, -0.15, 0.62, -0.35].map((a) => a * Math.PI)

/**
 * A loss landscape drawn as a topographic map, laid out in the element's own pixels so the basin sits in view at
 * any size: wobbly nested contours around one basin (every fifth an "index contour" labelled with its loss, as on
 * survey maps), and a descent path that zigzags while the step size is too big, then settles into the minimum.
 */
function landscape(seed: string, w: number, h: number, ringsWanted?: number) {
  const r = rng(seed)
  const tall = w / h < 1.3
  // Wide bands: basin right of centre, valley roughly level and above the middle, so the trail's end isn't hidden behind a
  // page's action buttons (they sit level with the title's last line). Tall panels: the valley comes down from the top
  // right, clear of a logo top left and text bottom left.
  const cx = w * (tall ? 0.4 + r() * 0.12 : 0.64 + r() * 0.14)
  const cy = tall ? h * (0.44 + r() * 0.1) : Math.max(h * (0.3 + r() * 0.08), Math.min(120, h / 2)) // 120: clear of the top bar
  const stretch = 1.6 + r() * 0.8 // basins are long valleys, not bowls
  const tilt = tall ? Math.PI - 0.5 - r() * 0.3 : (r() - 0.5) * 0.3
  const waves = [2, 3, 5].map((k) => ({ k, a: (0.05 + r() * 0.07) / Math.sqrt(k - 1), phase: r() * Math.PI * 2 }))
  const floor = 0.15 + r() * 0.25 // loss at the bottom of the basin, for the contour labels
  const start = Math.PI + (r() - 0.5) * 0.3
  const step = clamp(h / 11, 15, 34) // ring spacing

  const point = (radius: number, t: number): Pt => {
    const wobble = 1 + waves.reduce((s, wv) => s + wv.a * Math.sin(wv.k * t + wv.phase), 0) * (0.4 + radius / (step * 20))
    const x = Math.cos(t) * radius * stretch * wobble
    const y = Math.sin(t) * radius * wobble
    return [cx + x * Math.cos(tilt) - y * Math.sin(tilt), cy + x * Math.sin(tilt) + y * Math.cos(tilt)]
  }
  const inside = ([x, y]: Pt, m: number) => x > m && x < w - m && y > m && y < h - m

  // Enough rings to reach the farthest corner (the valley is `stretch` times longer than it is wide).
  const reach = Math.hypot(Math.max(cx, w - cx) / stretch, Math.max(cy, h - cy)) * 1.25
  const rings = ringsWanted ?? clamp(Math.ceil(reach / step) + 1, 8, 60)
  const contours = Array.from({ length: rings }, (_, i) => {
    const radius = step * (0.6 + i * (0.92 + r() * 0.16))
    const index = i % 5 === 4
    let label: { at: Pt; angle: number; text: string } | undefined
    const t = index
      ? LABEL_ANGLES.find((a) => {
          const p = point(radius, a)
          return inside(p, 28) && p[0] > w * 0.4 && (!tall || p[1] < h * 0.66)
        })
      : undefined
    if (t !== undefined) {
      const [a, b] = [point(radius, t - 0.01), point(radius, t + 0.01)]
      let angle = (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI
      if (angle > 90) angle -= 180
      if (angle < -90) angle += 180
      label = { at: point(radius, t), angle, text: (floor + ((i + 1) / 5) * 0.5).toFixed(1) }
    }
    return { d: closedPath(Array.from({ length: 48 }, (_, j) => point(radius, (j / 48) * Math.PI * 2))), index, label }
  })

  // Descent: start up the valley, oscillate across it, damp the oscillation half way. Per unit of starting radius
  // the start sits `stretch` along the valley axis and the zigzag swings `cross` across it; keep both in the frame.
  const amp = tall ? 0.55 : 0.35 // narrower swings in short bands
  const cross = Math.sin(amp) * 1.15 // 1.15: headroom for the contour wobble
  const [ax, ay] = [-Math.cos(tilt) * stretch, -Math.sin(tilt) * stretch]
  const [sx, sy] = [Math.abs(Math.sin(tilt)) * cross, Math.abs(Math.cos(tilt)) * cross]
  const [up, down] = [cy - h * 0.14, h * 0.9 - cy]
  // Bands keep the trail out of the left half, where the page title and the impact figures sit.
  const fx = (ax < 0 ? cx - w * (tall ? 0.08 : 0.5) : w * 0.92 - cx) / (Math.abs(ax) + sx)
  const fy = Math.min((ay < 0 ? up : down) / (Math.abs(ay) + sy), (ay < 0 ? down : up) / sy)
  const from = clamp(Math.min(fx, fy), step * 3, step * rings * 0.85)
  const steps = 20
  const descent = Array.from({ length: steps + 1 }, (_, i) => {
    const s = i / steps
    const swing = (i % 2 ? 1 : -1) * amp * Math.max(0, 1 - s * 1.9)
    return point((1 - s) ** 1.3 * from, start + swing)
  })
  return { contours, descent }
}

/** Seconds: contours draw in from the basin outward over DRAW, then the descent trail traces in over TRACE. */
const DRAW = 1.2
const TRACE = 0.9

export function Contours({
  seed,
  rings,
  trail = true,
  trailClassName,
  className,
}: {
  seed: string
  rings?: number
  trail?: boolean
  /** e.g. hide the trail at widths where it would cross the page title. */
  trailClassName?: string
  className?: string
}) {
  const ref = useRef<SVGSVGElement>(null)
  const [size, setSize] = useState<[number, number]>()
  const maskId = useId()

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => {
      const { width, height } = e.contentRect
      if (width > 0 && height > 0) setSize([Math.round(width), Math.round(height)])
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // An empty seed (subject not loaded yet) draws nothing, so the map draws in once, for the real subject.
  const land = useMemo(() => (size && seed ? landscape(seed, size[0], size[1], rings) : undefined), [seed, size, rings])
  const stagger = land ? (DRAW * 0.5) / land.contours.length : 0
  const end = land?.descent.at(-1)
  const points = land?.descent.map((p) => p.map(f).join(',')).join(' ')

  return (
    <svg ref={ref} viewBox={size && `0 0 ${size[0]} ${size[1]}`} className={className} fill="none" aria-hidden>
      {land && (
        <>
          <g stroke="currentColor" strokeLinejoin="round">
            {land.contours.map((c, i) => (
              <path
                key={i}
                d={c.d}
                pathLength={1}
                strokeWidth={c.index ? 1.5 : 0.75}
                className="contour-draw"
                style={{ animationDelay: `${i * stagger}s`, animationDuration: `${DRAW * 0.5}s` }}
              />
            ))}
          </g>
          <g
            fill="var(--faint)"
            stroke="var(--paper)"
            strokeWidth={4}
            strokeLinejoin="round"
            fontSize={10}
            fontWeight={500}
            textAnchor="middle"
            dominantBaseline="central"
            className="contour-fade"
            style={{ animationDelay: `${DRAW * 0.8}s` }}
          >
            {land.contours.map(
              (c, i) =>
                c.label && (
                  <text
                    key={i}
                    transform={`translate(${f(c.label.at[0])} ${f(c.label.at[1])}) rotate(${f(c.label.angle)})`}
                    paintOrder="stroke"
                  >
                    {c.label.text}
                  </text>
                ),
            )}
          </g>
          {trail && end && (
            <g stroke="var(--signal)" strokeLinecap="round" strokeLinejoin="round" className={trailClassName}>
              {/* The dotted trail is revealed by a solid stroke drawing in underneath it as a mask. */}
              <mask id={maskId} maskUnits="userSpaceOnUse" x={0} y={0} width={size![0]} height={size![1]}>
                <polyline
                  points={points}
                  pathLength={1}
                  stroke="white"
                  strokeWidth={8}
                  className="contour-draw"
                  style={{ animationDelay: `${DRAW * 0.75}s`, animationDuration: `${TRACE}s`, animationTimingFunction: 'ease-in-out' }}
                />
              </mask>
              <polyline points={points} strokeWidth={1.75} strokeDasharray="1 5" opacity={0.9} mask={`url(#${maskId})`} />
              <g className="contour-fade" style={{ animationDelay: `${DRAW * 0.75 + TRACE}s` }}>
                <circle cx={end[0]} cy={end[1]} r={4} fill="var(--signal)" stroke="none" />
                <circle cx={end[0]} cy={end[1]} r={9} strokeWidth={1} opacity={0.5} />
              </g>
            </g>
          )}
        </>
      )}
    </svg>
  )
}
