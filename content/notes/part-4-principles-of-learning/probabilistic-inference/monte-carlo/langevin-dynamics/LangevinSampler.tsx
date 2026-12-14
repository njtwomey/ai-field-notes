import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { splitRhat } from '../../_shared/mcmc'

/** Target: an equal-width mixture of three isotropic Gaussians in the plane. */
const MEANS: [number, number][] = [
  [-1.4, -0.8],
  [1.4, -0.8],
  [0, 1.2],
]
const WEIGHTS = [0.35, 0.35, 0.3]
const SD = 0.6
const R = 3.5
const GRID = toFlat(linspace(-R, R, 71))
const BINS = 28
/** Steps drawn per chain; the histogram uses every step. */
const SHOWN = 120
const BIN_EDGES = toFlat(linspace(-R, R, BINS + 1))
const MARGINAL_X = toFlat(linspace(-R, R, 141))
/** Player frames. Steps taken grow with the square of the frame, so the first moves from the starts play slowly. */
const FRAMES = 241
const stepsAt = (f: number, n: number) => Math.round(n * (f / (FRAMES - 1)) ** 2)

// Marginal of x₁ and its variance, for the histogram and the readout.
const marginal = (x: number) =>
  MEANS.reduce(
    (s, [m], k) => s + (WEIGHTS[k] * Math.exp(-((x - m) ** 2) / (2 * SD * SD))) / (SD * Math.sqrt(2 * Math.PI)),
    0,
  )
const MEAN1 = MEANS.reduce((s, [m], k) => s + WEIGHTS[k] * m, 0)
const VAR1 = MEANS.reduce((s, [m], k) => s + WEIGHTS[k] * (SD * SD + m * m), 0) - MEAN1 * MEAN1

/** log p(x) up to a constant, and its gradient, by log-sum-exp over the components. */
function logDensity(x: number, y: number): { lp: number; gx: number; gy: number } {
  const logs = MEANS.map(([mx, my], k) => Math.log(WEIGHTS[k]) - ((x - mx) ** 2 + (y - my) ** 2) / (2 * SD * SD))
  const top = Math.max(...logs)
  const r = logs.map((l) => Math.exp(l - top))
  const total = r[0] + r[1] + r[2]
  let gx = 0
  let gy = 0
  MEANS.forEach(([mx, my], k) => {
    gx -= (r[k] / total) * (x - mx)
    gy -= (r[k] / total) * (y - my)
  })
  return { lp: top + Math.log(total), gx: gx / (SD * SD), gy: gy / (SD * SD) }
}

const DENSITY = GRID.map((y) => GRID.map((x) => Math.exp(logDensity(x, y).lp)))

type Method = 'ula' | 'mala'

/**
 * Proposal y = x + h∇log p(x) + s√(2h) ξ. ULA always moves; MALA accepts with the Metropolis–Hastings ratio for the
 * target p and this proposal, whose covariance is 2hs²I.
 */
function simulate(method: Method, h: number, s: number, steps: number, starts: [number, number][], seed: number) {
  const sd = s * Math.sqrt(2 * h)
  const paths: { x: number[]; y: number[] }[] = []
  let proposed = 0
  let accepted = 0
  for (const [k, start] of starts.entries()) {
    // Each chain has its own random stream, so adding a chain leaves the others unchanged.
    // Each chain has its own random stream, so adding a chain leaves the others unchanged.
    const g = new Generator(keyFromPath(0, seed * 1000 + k))
    let [x, y] = start
    let cur = logDensity(x, y)
    const path = { x: [x], y: [y] }
    for (let t = 0; t < steps; t++) {
      const px = x + h * cur.gx + sd * item(g.normal([]))
      const py = y + h * cur.gy + sd * item(g.normal([]))
      if (method === 'ula') {
        x = px
        y = py
        cur = logDensity(x, y)
      } else {
        const prop = logDensity(px, py)
        const fwd = (px - x - h * cur.gx) ** 2 + (py - y - h * cur.gy) ** 2
        const bwd = (x - px - h * prop.gx) ** 2 + (y - py - h * prop.gy) ** 2
        const logRatio = sd > 0 ? prop.lp - cur.lp - (bwd - fwd) / (2 * sd * sd) : -Infinity
        proposed++
        if (Math.log(item(g.uniform([]))) < logRatio) {
          accepted++
          x = px
          y = py
          cur = prop
        }
      }
      // A chain that leaves the plot by far has diverged; stop it rather than overflow.
      if (!Number.isFinite(x) || Math.abs(x) > 1e3 || Math.abs(y) > 1e3) break
      path.x.push(x)
      path.y.push(y)
    }
    paths.push(path)
  }
  return { paths, acceptance: proposed ? accepted / proposed : null }
}

type Starts = 'same' | 'spread'

/** Spread starts: evenly spaced angles on the square of half-width 3; four chains start at its corners. */
function spreadStarts(n: number): [number, number][] {
  return Array.from({ length: n }, (_, k) => {
    const a = Math.PI / 4 + (2 * Math.PI * k) / n
    const m = Math.max(Math.abs(Math.cos(a)), Math.abs(Math.sin(a)))
    return [(3 * Math.cos(a)) / m, (3 * Math.sin(a)) / m]
  })
}

const METHODS: { value: Method; label: string }[] = [
  { value: 'ula', label: 'ULA' },
  { value: 'mala', label: 'MALA' },
]
const STARTS: { value: Starts; label: string }[] = [
  { value: 'spread', label: 'spread around the plot' },
  { value: 'same', label: 'one shared start' },
]
const SURFACE = heatmap(DENSITY, { x: GRID, y: GRID, ramp: palette.sequential, label: 'p(x)' })
const MARGINAL_Y = MARGINAL_X.map(marginal)

export function LangevinSampler() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'ula' as Method,
    h: 0.1,
    chains: 4,
    starts: 'spread' as Starts,
    s: 1,
    steps: 800,
    seed: 1,
    // The shared start, moved by its handle.
    sx: -3,
    sy: 3,
  })

  const run = useMemo(() => {
    const pts: [number, number][] =
      values.starts === 'same'
        ? Array.from({ length: values.chains }, () => [values.sx, values.sy])
        : spreadStarts(values.chains)
    return simulate(values.method, values.h, values.s, values.steps, pts, values.seed)
  }, [values.method, values.starts, values.chains, values.sx, values.sy, values.h, values.s, values.steps, values.seed])

  // New chains restart the player at step 0; dragging the shared start keeps the frame, so the drag shows its effect.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [values.method, values.starts, values.chains, values.h, values.s, values.steps, values.seed, pause, seek])
  const n = stepsAt(playback.frame, values.steps)

  // The histogram while playing: every chain's steps so far, after a 10% burn-in of them.
  const pooledNow = useMemo(() => run.paths.flatMap((p) => p.x.slice(Math.floor(n / 10) + 1, n + 1)), [run, n])

  const { sampleVar, rhat } = useMemo(() => {
    // Pool every chain after discarding its first 10 % as burn-in.
    const kept = run.paths.map((p) => ({
      x: p.x.slice(Math.floor(p.x.length / 10)),
      y: p.y.slice(Math.floor(p.y.length / 10)),
    }))
    const pooled = kept.flatMap((p) => p.x)
    const n = pooled.length || 1
    const m = pooled.reduce((a, b) => a + b, 0) / n
    const sampleVar = pooled.reduce((a, b) => a + (b - m) ** 2, 0) / n
    // Split R̂ needs chains of equal length; a diverged chain stops early and has no R̂.
    const full = kept.every((p) => p.x.length === kept[0].x.length) && kept[0].x.length >= 4
    const rhat = full ? Math.max(splitRhat(kept.map((p) => p.x)), splitRhat(kept.map((p) => p.y))) : null
    return { sampleVar, rhat }
  }, [run])

  const buildPaths = useCallback(
    (fig: Figure) => {
      const many = run.paths.length > 1
      return cartesian(
        [
          SURFACE,
          lines([
            {
              // Every chain's first steps as one curve, broken between chains, so the legend lists it once.
              name: many ? `chains, latest ${SHOWN} steps` : `chain, latest ${SHOWN} steps`,
              x: run.paths.flatMap((p) => [...p.x.slice(Math.max(0, n - SHOWN), n + 1), NaN]),
              y: run.paths.flatMap((p) => [...p.y.slice(Math.max(0, n - SHOWN), n + 1), NaN]),
              colour: t.tab1,
              ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
            },
          ]),
          points([
            {
              name: 'current state',
              x: run.paths.map((p) => p.x[Math.min(n, p.x.length - 1)]),
              y: run.paths.map((p) => p.y[Math.min(n, p.y.length - 1)]),
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        { figure: fig, x: { label: '$x_1$', limits: [-R, R] }, y: { label: '$x_2$', limits: [-R, R] } },
      )
    },
    [run, n, t],
  )

  const buildHistogram = useCallback(
    (fig: Figure) => {
      const pooled = pooledNow
      const n = pooled.length || 1
      const width = BIN_EDGES[1] - BIN_EDGES[0]
      return cartesian(
        [
          // Bars normalised over every pooled sample, so mass outside the plot is missing, as a density of x₁.
          ...(pooled.length > 0
            ? [
                histogram(pooled, {
                  bins: BINS,
                  range: [-R, R],
                  weights: new Array<number>(pooled.length).fill(1 / (n * width)),
                  name: 'samples of $x_1$',
                  colour: t.tab0,
                  opacity: 0.45,
                }),
              ]
            : []),
          lines([{ name: 'true marginal $p(x_1)$', x: MARGINAL_X, y: MARGINAL_Y, colour: t.fg, width: 2 }]),
        ],
        { figure: fig, x: { label: '$x_1$', limits: [-R, R] }, y: { label: 'density', limits: [0, 0.5] } },
      )
    },
    [pooledNow, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Langevin chains on a three-mode density"
      playback={playback}
      caption="Several chains, each with its own random stream, follow the proposal $x' = x + h\nabla \log p(x) + s\sqrt{2h}\,\xi$ on a mixture of three Gaussians (shaded). Play to watch the chains move: the thin orange lines show each chain's latest 120 steps up to its current state (ink diamond); the chains field sets how many run. The starts are spread around the plot (four chains start at its corners), or share one start (orange) that can be dragged. The histogram (blue) pools every step of every chain so far after a 10% burn-in; split $\hat R$ and the sample variance use the whole run, and $\hat R$ compares the chains: near 1 they agree, well above 1 some are stuck in one mode. With noise scale $s = 1$ and a small step $h$, ULA's histogram of $x_1$ matches the true marginal (ink). As $h$ grows ULA overdisperses: its sample variance exceeds the target's. MALA with the same $h$ accepts fewer moves but keeps the correct variance. At $s = 0$ ULA is gradient ascent on $\log p$ and each chain stops at a mode; intermediate $s$ is the reduced-noise heuristic of energy-based training, which samples a sharpened density. MALA with reduced noise still targets $p$, so it rejects almost every move instead."
      controls={
        <>
          <Choice label="sampler" value={values.method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="step size $h$"
            value={values.h}
            onChange={(v) => set({ h: v })}
            min={0.001}
            max={0.8}
            log
            ladder={[0.01, 0.05, 0.1, 0.3, 0.8]}
          />
          <NumberField
            label="chains"
            value={values.chains}
            onChange={(v) => set({ chains: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <Choice label="starting points" value={values.starts} options={STARTS} onChange={(v) => set({ starts: v })} />
          <NumberField
            label="noise scale $s$"
            value={values.s}
            onChange={(v) => set({ s: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="steps per chain"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={3000}
            step={10}
            integer
          />
          <NumberField
            label="noise seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${stepsAt(f, values.steps)}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'acceptance rate', value: run.acceptance === null ? 'none (ULA)' : formatNumber(run.acceptance) },
        {
          label: 'split $\\hat R$ (worse coordinate)',
          value:
            rhat === null
              ? 'a chain diverged'
              : Number.isNaN(rhat)
                ? 'none (chains frozen)'
                : Number.isFinite(rhat)
                  ? formatNumber(rhat)
                  : '∞',
        },
        { label: 'sample variance of $x_1$', value: formatNumber(sampleVar) },
        { label: 'target variance of $x_1$', value: formatNumber(VAR1) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 380}
          narrowAspect={430 / 380}
          narrowBelow={560}
          build={buildPaths}
          overlay={
            values.starts === 'same' ? (
              <DraggablePoints
                points={[[values.sx, values.sy]]}
                constrain={chain(onGrid(0.05), inBox([-R, R], [-R, R]))}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ sx: p[0], sy: p[1] })
                }}
                colour={t.tab1}
                labels={['start']}
              />
            ) : undefined
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 380}
          narrowAspect={290 / 380}
          narrowBelow={560}
          build={buildHistogram}
        />
      </div>
    </FigureFrame>
  )
}
