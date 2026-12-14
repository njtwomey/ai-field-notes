import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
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
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath, Generator } from 'omai-engine/random'
import { numericTarget, randomWalkMetropolis, sampleChain } from 'omai-engine/sampling'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { effectiveSampleSize, splitRhat } from '../../_shared/mcmc'

type Target = 'banana' | 'bimodal'
type Starts = 'same' | 'spread'

const GX = toFlat(linspace(-5, 5, 81))
const GY = toFlat(linspace(-3, 6, 73))
const SHOWN = 1500
const PATH = 150
/** Trace points drawn per chain; longer chains are thinned for drawing only. */
const TRACE_POINTS = 1000
/** Player frames. Steps taken grow with the square of the frame, so the first moves from the start play slowly. */
const FRAMES = 241
const stepsAt = (f: number, n: number) => Math.round(n * (f / (FRAMES - 1)) ** 2)

/** Unnormalised log densities. Banana: x ~ N(0, 4), y | x ~ N(x²/4 − 1, 0.25). Bimodal: two round Gaussians. */
const logDensity: Record<Target, (x: number, y: number) => number> = {
  banana: (x, y) => -(x * x) / 8 - (y - (x * x) / 4 + 1) ** 2 / 0.5,
  bimodal: (x, y) => {
    const a = -((x + 2.5) ** 2 + y ** 2) / (2 * 0.64)
    const b = -((x - 2.5) ** 2 + (y - 3) ** 2) / (2 * 0.64)
    const top = Math.max(a, b)
    return top + Math.log(Math.exp(a - top) + Math.exp(b - top))
  },
}

const TRUE_MEAN: Record<Target, [number, number]> = { banana: [0, 0], bimodal: [0, 1.5] }

/** One random-walk Metropolis chain of `n` draws from `start`, with Gaussian proposals of standard deviation `scale`. */
function runChain(target: Target, start: [number, number], scale: number, n: number, seed: number) {
  const lp = logDensity[target]
  const kernel = randomWalkMetropolis(
    numericTarget((p) => lp(p[0] ?? 0, p[1] ?? 0), 2),
    { scale },
  )
  const r = sampleChain(kernel, start, { key: keyFromPath(0, seed), numDraws: n })
  const xs: number[] = []
  const ys: number[] = []
  for (let i = 0; i < n; i++) {
    xs.push(r.draws[2 * i] ?? NaN)
    ys.push(r.draws[2 * i + 1] ?? NaN)
  }
  const accepted = r.stats.accepted
  return { xs, ys, rate: accepted ? accepted.reduce((a, b) => a + b, 0) / n : 0 }
}

/** Spread-out starts: seeded points across the plotted box, the same for every seed of the chains themselves. */
function spreadStarts(n: number): [number, number][] {
  const g = new Generator(97)
  return Array.from({ length: n }, () => [-4.5 + 9 * item(g.uniform([])), -2.5 + 8 * item(g.uniform([]))])
}

const TARGETS: { value: Target; label: string }[] = [
  { value: 'banana', label: 'banana' },
  { value: 'bimodal', label: 'two modes' },
]
const STARTS: { value: Starts; label: string }[] = [
  { value: 'same', label: 'one shared start' },
  { value: 'spread', label: 'spread across the plot' },
]

export function MetropolisExplorer() {
  const t = useTokens()
  const { values, set } = useParams({
    target: 'banana' as Target,
    scale: 1,
    chains: 4,
    starts: 'same' as Starts,
    iterations: 3000,
    seed: 1,
    sx: 3.5,
    sy: -2,
  })

  const surface = useMemo(() => {
    const lp = logDensity[values.target]
    const raw = GY.map((y) => GX.map((x) => lp(x, y)))
    const top = Math.max(...raw.flat())
    const z = raw.map((row) => row.map((v) => Math.exp(v - top)))
    return heatmap(z, { x: GX, y: GY, ramp: palette.sequential, label: 'density (peak = 1)' })
  }, [values.target])

  // Each chain has its own seed; with spread starts each also has its own starting point.
  const runs = useMemo(() => {
    const origins: [number, number][] =
      values.starts === 'same'
        ? Array.from({ length: values.chains }, () => [values.sx, values.sy])
        : spreadStarts(values.chains)
    return origins.map((o, k) => ({
      start: o,
      ...runChain(values.target, o, values.scale, values.iterations, values.seed * 1000 + k),
    }))
  }, [values.target, values.starts, values.chains, values.sx, values.sy, values.scale, values.iterations, values.seed])

  const stats = useMemo(() => {
    // Diagnostics on the second half of every chain, after a burn-in of half the run.
    // Diagnostics on the second half of every chain, after a burn-in of half the run.
    const half = Math.floor(values.iterations / 2)
    const bx = runs.map((r) => r.xs.slice(half))
    const by = runs.map((r) => r.ys.slice(half))
    const pooled = (v: number[][]) => v.flat().reduce((a, b) => a + b, 0) / (v.length * v[0].length)
    const ess = (v: number[][]) => v.reduce((a, c) => a + effectiveSampleSize(c), 0)
    return {
      essX: ess(bx),
      essY: ess(by),
      mx: pooled(bx),
      my: pooled(by),
      kept: bx.length * bx[0].length,
      rhat: Math.max(splitRhat(bx), splitRhat(by)),
      rate: runs.reduce((a, r) => a + r.rate, 0) / runs.length,
    }
  }, [runs, values.iterations])

  // New chains restart the player at step 0; dragging the start keeps the frame, so the drag shows its effect.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [values.target, values.starts, values.chains, values.scale, values.iterations, values.seed, pause, seek])
  const n = stepsAt(playback.frame, values.iterations)

  const many = runs.length > 1
  const buildDensity = useCallback(
    (fig: Figure) => {
      const perChain = Math.max(1, Math.floor(SHOWN / runs.length))
      const stride = Math.max(1, Math.ceil(values.iterations / perChain))
      const px: number[] = []
      const py: number[] = []
      for (const r of runs)
        for (let i = 0; i < n; i += stride) {
          px.push(r.xs[i])
          py.push(r.ys[i])
        }
      return cartesian(
        [
          surface,
          ...(px.length ? [points([{ name: 'samples', x: px, y: py, colour: t.tab1, size: 4 }])] : []),
          lines([
            {
              // Every chain's latest steps as one curve, broken between chains, so the legend lists it once.
              name: many ? `latest ${PATH} steps of each chain` : `latest ${PATH} steps`,
              x: runs.flatMap((r) => [
                ...(n <= PATH ? [r.start[0]] : []),
                ...r.xs.slice(Math.max(0, n - PATH), n),
                NaN,
              ]),
              y: runs.flatMap((r) => [
                ...(n <= PATH ? [r.start[1]] : []),
                ...r.ys.slice(Math.max(0, n - PATH), n),
                NaN,
              ]),
              colour: t.tab3,
              ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
            },
          ]),
          points([
            {
              name: 'current state',
              x: runs.map((r) => (n > 0 ? r.xs[n - 1] : r.start[0])),
              y: runs.map((r) => (n > 0 ? r.ys[n - 1] : r.start[1])),
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        { figure: fig, x: { label: '$x_1$', limits: [-5, 5] }, y: { label: '$x_2$', limits: [-3, 6] } },
      )
    },
    [surface, runs, values.iterations, many, n, t],
  )

  const xRange = useHeldRange([1, values.iterations])
  const buildTrace = useCallback(
    (fig: Figure) => {
      const stride = Math.max(1, Math.ceil(values.iterations / TRACE_POINTS))
      const xs: number[] = []
      const ys: number[] = []
      for (const r of runs) {
        for (let i = 0; i < n; i += stride) {
          xs.push(i + 1)
          ys.push(r.xs[i])
        }
        xs.push(NaN)
        ys.push(NaN)
      }
      return cartesian(
        [
          lines([
            {
              name: many ? '$x_1$ of each chain' : '$x_1$',
              x: xs,
              y: ys,
              colour: t.tab0,
              ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
            },
          ]),
        ],
        { figure: fig, x: { label: 'iteration', limits: xRange }, y: { label: '$x_1$', limits: [-5, 5] } },
      )
    },
    [runs, values.iterations, many, xRange, n, t],
  )

  const [tx, ty] = TRUE_MEAN[values.target]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random-walk Metropolis on a two-dimensional target"
      playback={playback}
      caption={`Each step proposes a Gaussian move of standard deviation $\\sigma$ in both coordinates and accepts it with probability $\\min(1, \\pi(\\text{proposal})/\\pi(\\text{current}))$. Several chains run at once, each with its own random stream, drawn as thin lines: their latest ${PATH} steps on the density (amber) ending at the current state (ink diamonds), with the samples so far as orange dots, and their traces of $x_1$ below (blue). Play to watch the chains move. Drag the common start point (amber), or spread the starts across the plot. With a small $\\sigma$ almost every move is accepted but the chains crawl; with a large $\\sigma$ most proposals are rejected and the traces are flat for long stretches. Both give a small effective sample size (summed over chains, on the second half of each run). Split $\\hat R$ compares the chains: near 1 they agree, above about 1.01 they have not mixed. On the bimodal target with a small $\\sigma$, chains from one start all stay in one mode and $\\hat R$ looks fine; spread starts reveal the second mode and $\\hat R$ climbs. True means: (${tx}, ${ty}).`}
      controls={
        <>
          <Choice label="target" value={values.target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <NumberField
            label="proposal scale $\sigma$"
            value={values.scale}
            onChange={(v) => set({ scale: v })}
            min={0.05}
            max={5}
            step={0.05}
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
            label="iterations"
            value={values.iterations}
            onChange={(v) => set({ iterations: v })}
            min={500}
            max={6000}
            step={500}
            integer
          />
          <NumberField
            label="random seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${stepsAt(f, values.iterations)}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'acceptance rate', value: formatNumber(stats.rate) },
        { label: 'split $\\hat R$ (worse coordinate)', value: formatNumber(stats.rhat) },
        { label: 'ESS of $x_1$', value: formatNumber(stats.essX) },
        { label: 'ESS of $x_2$', value: formatNumber(stats.essY) },
        { label: 'kept draws', value: String(stats.kept) },
        { label: 'mean of $x_1$', value: formatNumber(stats.mx) },
        { label: 'mean of $x_2$', value: formatNumber(stats.my) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 380}
          build={buildDensity}
          overlay={
            values.starts === 'same' ? (
              <DraggablePoints
                points={[[values.sx, values.sy]]}
                constrain={chain(onGrid(0.05), inBox([-5, 5], [-3, 6]))}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ sx: p[0], sy: p[1] })
                }}
                colour={t.tab3}
                labels={['start']}
              />
            ) : undefined
          }
        />
        <ResponsiveChart aspect={720 / 180} build={buildTrace} />
      </div>
    </FigureFrame>
  )
}
