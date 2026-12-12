/**
 * Markov chains with omai-engine's stochastic module: a transition graph whose states can be dragged, with a walker
 * (simulateChain) and the exact distribution p₀Pᵗ (distributionAfter) played step by step; gambler's ruin absorption
 * (absorption: the fundamental matrix) against simulated paths; and the distance to stationarity (mixingTime) against
 * the spectral gap (spectralGap). The transition matrices are built here as figure data.
 */
import { totalVariation } from 'omai-engine/information'
import { foldIn, keyFromPath } from 'omai-engine/random'
import {
  absorption,
  classifyStates,
  distributionAfter,
  mixingTime,
  simulateChain,
  spectralGap,
  stationaryDistribution,
} from 'omai-engine/stochastic'
import { item, toFlat } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import { annotations, cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

const fmt = (v: number, digits = 3) =>
  Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : v > 0 ? '∞' : '—'

// ---------------------------------------------------------------------------------------------------------------------
// The chains: transition matrices with a label per state.

type Chain = { P: number[][]; states: string[] }

/** An n × n matrix from a function of its indices. */
const build = (n: number, entry: (i: number, j: number) => number): number[][] =>
  Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => entry(i, j)))

/** Sunny, cloudy and rainy days; π = (21, 13, 12)/46. */
const weatherChain = (): Chain => ({
  P: [
    [0.7, 0.2, 0.1],
    [0.3, 0.4, 0.3],
    [0.2, 0.3, 0.5],
  ],
  states: ['sunny', 'cloudy', 'rainy'],
})

/**
 * A walk on n states that holds with probability h and otherwise steps right with probability (1 − h)(1 + d)/2 and
 * left with (1 − h)(1 − d)/2 (d the drift); on a cycle the ends join, on a path a step off an end holds instead.
 */
function randomWalkChain(n: number, hold: number, topology: 'cycle' | 'path', drift = 0): Chain {
  const right = ((1 - hold) * (1 + drift)) / 2
  const left = ((1 - hold) * (1 - drift)) / 2
  const P = build(n, () => 0)
  P.forEach((row, i) => {
    row[i] = (row[i] ?? 0) + hold
    const r = topology === 'cycle' ? (i + 1) % n : i + 1 < n ? i + 1 : i
    const l = topology === 'cycle' ? (i - 1 + n) % n : i - 1 >= 0 ? i - 1 : i
    row[r] = (row[r] ?? 0) + right
    row[l] = (row[l] ?? 0) + left
  })
  return { P, states: Array.from({ length: n }, (_, i) => String(i)) }
}

/** The Ehrenfest urn with N balls: state i balls in the first urn; a uniformly chosen ball changes urn (or, with h, none). */
const ehrenfestChain = (balls: number, hold: number): Chain => ({
  P: build(balls + 1, (i, j) =>
    j === i ? hold : j === i - 1 ? ((1 - hold) * i) / balls : j === i + 1 ? ((1 - hold) * (balls - i)) / balls : 0,
  ),
  states: Array.from({ length: balls + 1 }, (_, i) => String(i)),
})

/** Gambler's ruin on {0, …, N}: win one with probability p, lose one with 1 − p; 0 and N absorb. */
const gamblersRuinChain = (target: number, p: number): Chain => ({
  P: build(target + 1, (i, j) =>
    i === 0 || i === target ? (i === j ? 1 : 0) : j === i + 1 ? p : j === i - 1 ? 1 - p : 0,
  ),
  states: Array.from({ length: target + 1 }, (_, i) => String(i)),
})

/** One simulated path of a chain from state s0, as state indices at t = 0 … steps. */
const walkPath = (seed: number, P: number[][], s0: number, steps: number): number[] =>
  toFlat(simulateChain(keyFromPath(seed, 'markov', 'walker'), P, s0, steps).values)

// ---------------------------------------------------------------------------------------------------------------------
// The transition graph, drawn on an equal-aspect chart.

type Pt = [number, number]
const RADIUS = 3.2
const FRAME = RADIUS + 2
const NODE = 0.55 // the node's radius in data units, where edges start and end

/** States on a circle, the first at the top. */
const circle = (n: number, r: number): Pt[] =>
  Array.from({ length: n }, (_, i) => [r * Math.sin((2 * Math.PI * i) / n), r * Math.cos((2 * Math.PI * i) / n)])

/**
 * The edges of a chain as broken lines (a quadratic curve from node to node, bent when both directions exist), an
 * arrow head on each, a label of each probability, and a loop away from the centre for a self-transition.
 */
function graphGeometry(P: number[][], at: Pt[]) {
  const ex: number[] = []
  const ey: number[] = []
  const arrows: { from: Pt; to: Pt }[] = []
  const lx: number[] = []
  const ly: number[] = []
  const text: string[] = []
  P.forEach((row, i) =>
    row.forEach((pij, j) => {
      if (!(pij > 0)) return
      const label = pij.toFixed(2).replace(/^0/, '')
      const [xi, yi] = at[i] ?? [0, 0]
      if (i === j) {
        // A loop on the side of the node away from the centre of the drawing.
        const norm = Math.hypot(xi, yi) || 1
        const [ux, uy] = [xi / norm, yi / norm]
        const [cx, cy] = [xi + 0.85 * ux, yi + 0.85 * uy]
        for (let k = 0; k <= 32; k++) {
          const a = (2 * Math.PI * k) / 32
          ex.push(cx + 0.4 * Math.cos(a))
          ey.push(cy + 0.4 * Math.sin(a))
        }
        ex.push(Number.NaN)
        ey.push(Number.NaN)
        lx.push(cx + 0.6 * ux)
        ly.push(cy + 0.6 * uy)
        text.push(label)
        return
      }
      const [xj, yj] = at[j] ?? [0, 0]
      const both = (P[j]?.[i] ?? 0) > 0
      const d = Math.hypot(xj - xi, yj - yi) || 1
      const [ux, uy] = [(xj - xi) / d, (yj - yi) / d]
      // The control point: off the chord to the right of i → j when the reverse edge exists, so the two separate.
      const bend = both ? 0.18 * d : 0
      const [mx, my] = [(xi + xj) / 2 + bend * uy, (yi + yj) / 2 - bend * ux]
      const curve = (t: number): Pt => [
        (1 - t) ** 2 * xi + 2 * (1 - t) * t * mx + t * t * xj,
        (1 - t) ** 2 * yi + 2 * (1 - t) * t * my + t * t * yj,
      ]
      // From the edge of node i to the edge of node j (the curve's parameter at distance NODE from each end).
      const t0 = NODE / d
      const t1 = 1 - NODE / d
      const samples = Array.from({ length: 21 }, (_, k) => curve(t0 + ((t1 - t0) * k) / 20))
      samples.forEach(([x, y]) => {
        ex.push(x)
        ey.push(y)
      })
      ex.push(Number.NaN)
      ey.push(Number.NaN)
      const tail = samples[18]
      const head = samples[20]
      if (tail && head) arrows.push({ from: tail, to: head })
      const [lxm, lym] = curve(0.5)
      lx.push(lxm + (both ? 0.25 * uy : 0))
      ly.push(lym - (both ? 0.25 * ux : 0))
      text.push(label)
    }),
  )
  return { edges: { x: ex, y: ey }, arrows, labels: { x: lx, y: ly, text } }
}

/** The graph: nodes shaded by their probability, the walker ringed, edges with their probabilities; states drag. */
function ChainGraph({
  chain,
  at,
  shade,
  walker,
  onMove,
}: {
  chain: Chain
  at: Pt[]
  shade: readonly number[]
  walker: number
  onMove: (at: Pt[]) => void
}) {
  const t = useTokens()
  const geometry = useMemo(() => graphGeometry(chain.P, at), [chain, at])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'transitions', x: geometry.edges.x, y: geometry.edges.y, colour: t.muted, width: 1.2 }]),
          annotations({ arrows: geometry.arrows.map((a) => ({ from: a.from, to: a.to })) }),
          points([
            {
              x: geometry.labels.x,
              y: geometry.labels.y,
              labels: geometry.labels.text,
              symbol: 'none',
              labelPosition: 'inside',
              labelSize: 10,
            },
          ]),
          // Each state filled in proportion to its probability at step t.
          ...at.map(([x, y], i) =>
            points([
              { x: [x], y: [y], colour: slot(t, 0), size: 34, opacity: 0.12 + 0.88 * Math.min(1, shade[i] ?? 0) },
            ]),
          ),
          points([
            { x: at.map((p) => p[0]), y: at.map((p) => p[1]), colour: t.muted, size: 34, symbol: 'emptyCircle' },
          ]),
          points([
            {
              name: 'walker',
              x: [at[walker]?.[0] ?? 0],
              y: [at[walker]?.[1] ?? 0],
              colour: t.fg,
              size: 44,
              symbol: 'emptyCircle',
            },
          ]),
          points([
            {
              x: at.map((p) => p[0]),
              y: at.map((p) => p[1]),
              labels: chain.states.map((s) => (s.length > 3 ? s.slice(0, 3) : s)),
              symbol: 'none',
              labelPosition: 'inside',
              labelColour: t.fg,
              labelWeight: 'bold',
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          tooltip: false,
          aspect: 'equal',
          x: { limits: [-FRAME, FRAME], show: false, splitLine: false },
          y: { limits: [-FRAME, FRAME], show: false, splitLine: false },
        },
      ),
    [geometry, at, shade, walker, chain, t],
  )
  return (
    <ResponsiveChart
      aspect={1}
      narrowAspect={1}
      build={build}
      overlay={
        <DraggablePoints
          points={at}
          onChange={(p) => onMove(p.map(([x, y]): Pt => [x, y]))}
          constrain={inBox([-FRAME + 1, FRAME - 1], [-FRAME + 1, FRAME - 1])}
          colour={t.muted}
          radius={6}
        />
      }
    />
  )
}

// ── 1 · The chain, its walker and its distribution ───────────────────────────────────────────────────────────────────

type ChainName = 'weather' | 'cycle' | 'ehrenfest'
const CHAINS: { value: ChainName; label: string }[] = [
  { value: 'weather', label: 'weather (sunny, cloudy, rainy)' },
  { value: 'cycle', label: 'random walk on a cycle' },
  { value: 'ehrenfest', label: 'Ehrenfest urn' },
]

export function ChainSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    chain: 'weather' as ChainName,
    states: 6,
    hold: 0,
    drift: 0.3,
    balls: 4,
    start: 0,
    steps: 80,
    seed: 0,
  })
  const chain = useMemo(() => {
    if (v.chain === 'weather') return weatherChain()
    if (v.chain === 'cycle') return randomWalkChain(v.states, v.hold, 'cycle', v.drift)
    return ehrenfestChain(v.balls, v.hold)
  }, [v.chain, v.states, v.hold, v.drift, v.balls])
  const n = chain.states.length
  const s0 = Math.min(v.start, n - 1)
  const [moved, setMoved] = useState<Record<string, Pt[]>>({})
  const layoutKey = `${v.chain}/${n}`
  const at = moved[layoutKey] ?? circle(n, RADIUS)
  const info = useMemo(() => {
    const classes = classifyStates(chain.P)
    let pi: number[] | null = null
    try {
      pi = toFlat(stationaryDistribution(chain.P))
    } catch {
      pi = null
    }
    return { classes, pi, gap: spectralGap(chain.P) }
  }, [chain])
  // The walker's path, the exact distribution p₀Pᵗ and both distances to π at every step.
  const run = useMemo(() => {
    const path = walkPath(v.seed, chain.P, s0, v.steps)
    const p0 = chain.states.map((_, i) => (i === s0 ? 1 : 0))
    const dist: number[][] = [p0]
    for (let k = 1; k <= v.steps; k++) dist.push(toFlat(distributionAfter(chain.P, dist[k - 1] ?? p0, 1)))
    const visits = new Array<number>(n).fill(0)
    const shares: number[][] = path.map((s) => {
      visits[s] = (visits[s] ?? 0) + 1
      return [...visits]
    })
    const tv = (p: number[]) => (info.pi ? item(totalVariation(p, info.pi)) : Number.NaN)
    return {
      path,
      dist,
      shares: shares.map((c, k) => c.map((x) => x / (k + 1))),
      distance: dist.map(tv),
      occupationDistance: shares.map((c, k) => tv(c.map((x) => x / (k + 1)))),
    }
  }, [chain, s0, v.steps, v.seed, n, info.pi])
  const count = run.path.length
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const step = Math.min(pb.frame, count - 1)
  const p = run.dist[step] ?? []
  const occupation = run.shares[step] ?? []
  const lambda = info.gap.moduli[1] ?? 0
  const clip = (x: number) => (Number.isFinite(x) ? Math.max(1e-4, x) : Number.NaN)
  const ts = run.path.map((_, k) => k)
  const idx = chain.states.map((_, i) => i)
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(idx, {
            bins: idx.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: p,
            colour: slot(t, 0),
            name: 'p₀Pᵗ',
          }),
          points([{ name: 'visit share', x: idx, y: occupation, colour: slot(t, 1), size: 9 }]),
          ...(info.pi ? [points([{ name: 'π', x: idx, y: info.pi, colour: t.fg, size: 7 }])] : []),
        ],
        {
          figure: fig,
          x: { label: 'state', limits: [-0.5, n - 0.5], format: (x) => chain.states[x] ?? '' },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [idx, p, occupation, info.pi, n, chain, t],
  )
  const buildDistance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '‖p₀Pᵗ − π‖',
              x: ts.slice(0, step + 1),
              y: run.distance.slice(0, step + 1).map(clip),
              colour: slot(t, 0),
            },
            {
              name: '‖occupation − π‖',
              x: ts.slice(0, step + 1),
              y: run.occupationDistance.slice(0, step + 1).map(clip),
              colour: slot(t, 1),
            },
            {
              name: 'λ⋆ᵗ',
              x: ts,
              y: ts.map((k) => clip((run.distance[0] ?? 1) * lambda ** k)),
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step t', limits: [0, v.steps] },
          y: { label: 'distance to π (TV)', scale: 'log', limits: [1e-4, 1] },
        },
      ),
    [ts, step, run, lambda, v.steps, t],
  )
  const readouts: ReadoutItem[] = [
    { label: 'irreducible', value: info.classes.irreducible ? 'yes' : 'no' },
    { label: 'period', value: info.classes.periods.join(', ') },
    { label: 'λ⋆', value: fmt(lambda) },
    { label: 'relaxation time', value: fmt(info.gap.relaxationTime) },
    { label: 'π', value: info.pi ? info.pi.map((x) => fmt(x, 2)).join(', ') : 'not unique' },
    { label: `step ${step}: walker at`, value: chain.states[run.path[step] ?? 0] ?? '' },
    { label: '‖p₀Pᵗ − π‖', value: fmt(run.distance[step] ?? Number.NaN) },
    { label: '‖occupation − π‖', value: fmt(run.occupationDistance[step] ?? Number.NaN) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="A Markov chain forgets where it started"
      purpose="The distribution of the chain after t steps is p₀Pᵗ; for an irreducible, aperiodic chain it converges to the stationary π = πP from any start, and the distance shrinks roughly like λ⋆ᵗ, the second-largest eigenvalue modulus."
      controls={
        <>
          <Select label="chain" value={v.chain} options={CHAINS} onChange={(chainName) => set({ chain: chainName })} />
          {v.chain === 'cycle' && (
            <NumberField
              label="states"
              value={v.states}
              onChange={(states) => set({ states })}
              min={3}
              max={12}
              step={1}
              integer
              ladder={[4, 5, 6, 8]}
            />
          )}
          {v.chain !== 'weather' && (
            <NumberField
              label="hold probability"
              value={v.hold}
              onChange={(hold) => set({ hold })}
              min={0}
              max={0.9}
              step={0.05}
            />
          )}
          {v.chain === 'cycle' && (
            <NumberField
              label="drift"
              value={v.drift}
              onChange={(drift) => set({ drift })}
              min={-1}
              max={1}
              step={0.05}
            />
          )}
          {v.chain === 'ehrenfest' && (
            <NumberField
              label="balls"
              value={v.balls}
              onChange={(balls) => set({ balls })}
              min={1}
              max={10}
              step={1}
              integer
              ladder={[2, 4, 8]}
            />
          )}
          <NumberField
            label="start state"
            value={v.start}
            onChange={(start) => set({ start })}
            min={0}
            max={11}
            step={1}
            integer
          />
          <NumberField
            label="steps"
            value={v.steps}
            onChange={(steps) => set({ steps })}
            min={1}
            max={5000}
            step={1}
            integer
            slider={false}
            ladder={[40, 80, 400, 2000]}
          />
          <NumberField
            label="seed"
            value={v.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={readouts}
      caption="Drag the states to rearrange the graph; edges carry the transition probabilities and each state is shaded by p₀Pᵗ, its probability at step t, with a ring around the walker's current state. Play, or step with the arrows. Middle: p₀Pᵗ (bars), the walker's share of visits so far, and π (ink points). Right: both distances to π on a log scale, with λ⋆ᵗ for reference. On a cycle with an even number of states and no holding the chain has period 2: p₀Pᵗ oscillates and never converges, while the visit shares still approach π. Holding with some probability makes it aperiodic."
    >
      <div className="flex flex-col gap-2">
        <Player controller={pb} stamp={(f) => `t = ${Math.min(f, count - 1)}`} />
        <div className="grid grid-cols-1 gap-3 md:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
          <ChainGraph
            chain={chain}
            at={at}
            shade={p}
            walker={run.path[step] ?? 0}
            onMove={(next) => setMoved((m) => ({ ...m, [layoutKey]: next }))}
          />
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <ResponsiveChart aspect={0.9} narrowAspect={1.2} build={buildBars} />
            <ResponsiveChart aspect={0.9} narrowAspect={1.2} build={buildDistance} />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}

// ── 2 · Gambler's ruin ───────────────────────────────────────────────────────────────────────────────────────────────

/**
 * Games from stake i0 played until 0 or N: the chain is simulated in blocks of bets from the stakes of the games still
 * going, so the work follows the games' actual lengths. Yields its progress between blocks.
 */
function* playGames(P: number[][], N: number, i0: number, games: number, horizon: number, seed: number) {
  const paths: number[][] = Array.from({ length: games }, () => [i0])
  const BLOCK = 50
  for (let block = 0; block * BLOCK < horizon; block++) {
    const open = paths.flatMap((path, k) => {
      const last = path[path.length - 1] ?? i0
      return last === 0 || last === N ? [] : [k]
    })
    if (open.length === 0) break
    const steps = Math.min(BLOCK, horizon - block * BLOCK)
    const sim = simulateChain(
      foldIn(keyFromPath(seed, 'markov', 'ruin'), block),
      P,
      open.map((k) => paths[k]?.[paths[k].length - 1] ?? i0),
      steps,
    )
    const flat = toFlat(sim.values)
    open.forEach((k, row) => {
      const path = paths[k]
      if (!path) return
      for (let s = 1; s <= steps; s++) {
        const x = flat[row * (steps + 1) + s] ?? 0
        path.push(x)
        if (x === 0 || x === N) break
      }
    })
    yield (block * BLOCK) / horizon
  }
  return paths
}

export function GamblersRuinSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ target: 10, win: 0.47, start: 5, paths: 30, seed: 0 })
  const N = v.target
  const i0 = Math.min(Math.max(1, v.start), N - 1)
  const chain = useMemo(() => gamblersRuinChain(N, v.win), [N, v.win])
  const exact = useMemo(() => {
    const a = absorption(chain.P)
    // The column of the probabilities matrix that belongs to absorbing at N.
    const col = a.absorbing.indexOf(N)
    const rows = toFlat(a.probabilities)
    const k = a.absorbing.length
    return {
      stakes: [...a.transient],
      probs: a.transient.map((_, r) => rows[r * k + col] ?? Number.NaN),
      times: toFlat(a.expectedSteps),
      variances: toFlat(a.varianceSteps),
    }
  }, [chain, N])
  const horizon = Math.max(50, Math.ceil(6 * (exact.times[i0 - 1] ?? 50)))
  const job = useJob<number[][]>({
    inputs: [chain, N, i0, v.paths, horizon, v.seed],
    stages: [{ name: 'playing', run: () => playGames(chain.P, N, i0, v.paths, horizon, v.seed) }],
  })
  const lastSims = useRef<number[][]>([])
  if (job.phase === 'done' && job.result) lastSims.current = job.result
  const sims = lastSims.current
  const longest = Math.max(1, ...sims.map((p) => p.length))
  const pb = usePlayback(longest, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [sims, pause, seek])
  const at = Math.min(pb.frame, longest - 1)
  const wins = (p: number[]) => p[p.length - 1] === N
  const reached = sims.filter(wins).length
  const meanLength = sims.length ? sims.reduce((a, p) => a + p.length - 1, 0) / sims.length : Number.NaN
  const xs = [0, ...exact.stakes, N]
  const buildProb = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'P(reach N)', x: xs, y: [0, ...exact.probs, 1], colour: slot(t, 0), markers: true }]),
          points([{ name: 'start', x: [i0], y: [exact.probs[i0 - 1] ?? 0], colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'stake i', limits: [0, N] },
          y: { label: 'P(reach N before 0)', limits: [0, 1] },
        },
      ),
    [xs, exact, i0, N, t],
  )
  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'expected bets', x: xs, y: [0, ...exact.times, 0], colour: slot(t, 1), markers: true }]),
          points([{ name: 'start', x: [i0], y: [exact.times[i0 - 1] ?? 0], colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'stake i', limits: [0, N] },
          y: { label: 'expected bets until the end' },
        },
      ),
    [xs, exact, i0, N, t],
  )
  const buildPaths = useCallback(
    (fig: Figure) => {
      // Each outcome's games up to the current bet as one broken line, and each game's stake now as a dot.
      const group = (win: boolean) => {
        const games = sims.filter((p) => wins(p) === win)
        return {
          x: games.flatMap((p) => [...p.slice(0, at + 1).map((_, k) => k), Number.NaN]),
          y: games.flatMap((p) => [...p.slice(0, at + 1), Number.NaN]),
          dx: games.map((p) => Math.min(at, p.length - 1)),
          dy: games.map((p) => p[Math.min(at, p.length - 1)] ?? 0),
        }
      }
      const up = group(true)
      const down = group(false)
      return cartesian(
        [
          lines([
            { x: [0, longest - 1], y: [N, N], colour: t.muted, dash: 'dashed', width: 1 },
            { x: [0, longest - 1], y: [0, 0], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
          points([{ x: [longest - 1], y: [0], labels: ['ruin'], symbol: 'none', labelPosition: 'top' }]),
          lines([
            { name: 'reaches N', x: up.x, y: up.y, colour: slot(t, 2), width: 1, opacity: 0.6 },
            { name: 'ruined', x: down.x, y: down.y, colour: slot(t, 3), width: 1, opacity: 0.6 },
          ]),
          points([
            { name: 'reaches N', x: up.dx, y: up.dy, colour: slot(t, 2), size: 7 },
            { name: 'ruined', x: down.dx, y: down.dy, colour: slot(t, 3), size: 7 },
          ]),
        ],
        { figure: fig, x: { label: 'bet', limits: [0, longest - 1] }, y: { label: 'stake', limits: [0, N] } },
      )
    },
    [sims, at, longest, N, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Gambler's ruin: absorption by first-step analysis"
      purpose="Starting from stake i, the chance of reaching N before ruin and the expected number of bets solve linear equations from one step of the chain: hᵢ = p hᵢ₊₁ + q hᵢ₋₁. In a fair game hᵢ = i/N; a small disadvantage makes a distant target almost unreachable."
      controls={
        <>
          <NumberField
            label="target N"
            value={N}
            onChange={(target) => set({ target })}
            min={2}
            max={60}
            step={1}
            integer
            ladder={[5, 10, 20, 50]}
          />
          <NumberField
            label="chance of winning a bet p"
            value={v.win}
            onChange={(win) => set({ win })}
            min={0.3}
            max={0.7}
            step={0.01}
          />
          <NumberField
            label="starting stake i"
            value={v.start}
            onChange={(start) => set({ start })}
            min={1}
            max={59}
            step={1}
            integer
          />
          <NumberField
            label="paths"
            value={v.paths}
            onChange={(paths) => set({ paths })}
            min={1}
            max={500}
            step={1}
            integer
            ladder={[10, 30, 100]}
          />
          <NumberField
            label="seed"
            value={v.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: `from stake ${i0}: P(reach N)`, value: fmt(exact.probs[i0 - 1] ?? Number.NaN) },
        {
          label: 'simulated',
          value: job.phase === 'running' && sims.length === 0 ? '…' : `${reached} of ${sims.length}`,
        },
        { label: 'expected bets', value: fmt(exact.times[i0 - 1] ?? Number.NaN) },
        { label: 'simulated mean bets', value: fmt(meanLength) },
        { label: 'sd of bets', value: fmt(Math.sqrt(exact.variances[i0 - 1] ?? Number.NaN)) },
      ]}
      caption="Left: the absorption probability and the expected duration from every stake, from the fundamental matrix N = (I − Q)⁻¹ (B = NR, t = N1); the ink points are the starting stake. Right: simulated games from that stake, played bet by bet, each stopping at 0 or N; a dot marks each game's stake now, coloured by how it ends. At p = 0.5 the probability is the straight line i/N and the duration the parabola i(N − i); at p = 0.47 with N = 10 the chance from 5 is already down to 0.35."
    >
      <div className="flex flex-col gap-2">
        <Player controller={pb} stamp={(f) => `bet ${Math.min(f, longest - 1)}`} />
        <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_3fr_4fr]">
          <ResponsiveChart aspect={0.95} narrowAspect={1.3} build={buildProb} />
          <ResponsiveChart aspect={0.95} narrowAspect={1.3} build={buildTime} />
          <div style={{ opacity: job.phase === 'running' ? 0.5 : 1, transition: 'opacity 150ms' }}>
            <ResponsiveChart aspect={1.25} narrowAspect={1.3} build={buildPaths} />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}

// ── 3 · Mixing ───────────────────────────────────────────────────────────────────────────────────────────────────────

type Mixing = {
  topology: 'cycle' | 'path'
  time: number
  d: readonly number[]
  absoluteGap: number
  lower: number
  upper: number
}

export function MixingSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ states: 10, hold: 0.5, epsilon: 0.25 })
  const { states: n, hold, epsilon } = v
  const topologies = ['cycle', 'path'] as const
  // Matrix powers up to a few thousand steps for n = 60: one stage per chain, then the curves to a common horizon.
  const job = useJob<Mixing[]>({
    inputs: [n, hold, epsilon],
    stages: [
      {
        name: 'mixing times',
        run: () =>
          topologies.map((topology) => {
            const P = randomWalkChain(n, hold, topology).P
            const m = mixingTime(P, { epsilon, maxSteps: 20000 })
            const gap = spectralGap(P)
            const piMin = Math.min(...toFlat(stationaryDistribution(P)))
            // The reversible-chain bounds (Levin, Peres and Wilmer, Theorems 12.4 and 12.5) from t_rel = 1/(1 − λ⋆).
            const tRel = gap.relaxationTime
            return {
              topology,
              P,
              time: m.time,
              absoluteGap: gap.absoluteGap,
              lower: (tRel - 1) * Math.log(1 / (2 * epsilon)),
              upper: tRel * Math.log(1 / (epsilon * piMin)),
            }
          }),
      },
      {
        name: 'distance curves',
        run: (
          chains: {
            topology: 'cycle' | 'path'
            P: number[][]
            time: number
            absoluteGap: number
            lower: number
            upper: number
          }[],
        ) => {
          // One horizon for both curves: 2.5 times the slower mixing time.
          const slowest = Math.max(...chains.map((c) => (Number.isFinite(c.time) ? c.time : 160)))
          const T = Math.min(Math.ceil(2.5 * slowest), 20000)
          return chains.map(({ P, ...c }) => ({ ...c, d: mixingTime(P, { epsilon: 1e-300, maxSteps: T }).distances }))
        },
      },
    ],
  })
  const last = useRef<Mixing[] | undefined>(undefined)
  if (job.phase === 'done' && job.result) last.current = job.result
  const r = last.current ?? []
  const longest = Math.max(1, ...r.map((c) => c.d.length))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ x: [0, longest - 1], y: [epsilon, epsilon], colour: t.muted, dash: 'dashed', width: 1 }]),
          points([{ x: [longest - 1], y: [epsilon], labels: ['ε'], symbol: 'none', labelPosition: 'top' }]),
          lines(r.map((c, k) => ({ name: c.topology, x: c.d.map((_, s) => s), y: [...c.d], colour: slot(t, k) }))),
          ...r.flatMap((c, k) =>
            Number.isFinite(c.time)
              ? [
                  points([
                    { name: `t_mix (${c.topology})`, x: [c.time], y: [c.d[c.time] ?? 0], colour: slot(t, k), size: 10 },
                  ]),
                ]
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: 'step t', limits: [0, longest - 1] },
          y: { label: 'worst-case distance d(t)', limits: [0, 1] },
        },
      ),
    [r, longest, epsilon, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mixing time and the spectral gap"
      purpose="The mixing time is the first t at which the chain is within ε of π from every start; for a reversible chain the relaxation time 1/(1 − λ⋆) bounds it on both sides, and on a cycle or a path of n states it grows like n²."
      controls={
        <>
          <NumberField
            label="states n"
            value={n}
            onChange={(states) => set({ states })}
            min={3}
            max={60}
            step={1}
            integer
            ladder={[5, 10, 20, 40]}
          />
          <NumberField
            label="hold probability"
            value={hold}
            onChange={(h) => set({ hold: h })}
            min={0.05}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="ε of t_mix(ε)"
            value={epsilon}
            onChange={(e) => set({ epsilon: e })}
            min={0.001}
            max={0.999}
            slider={false}
            ladder={[0.1, 0.25]}
          />
        </>
      }
      readouts={r.flatMap((c) => [
        { label: `${c.topology} of ${n}: t_mix(ε)`, value: fmt(c.time) },
        { label: 'bounds', value: `${fmt(c.lower)} … ${fmt(c.upper)}` },
        { label: '1 − λ⋆', value: fmt(c.absoluteGap) },
      ])}
      caption="d(t) = maxₓ ‖Pᵗ(x, ·) − π‖ for a lazy random walk on a cycle and on a path of n states, computed from matrix powers; it never increases. The dashed line is ε and the points mark each chain's mixing time. The bounds are (t_rel − 1) log(1/2ε) ≤ t_mix ≤ t_rel log(1/(ε π_min)). The path mixes more slowly than the cycle, because its ends are twice as far apart. Double n and the mixing times roughly quadruple; raise the hold probability and they grow as 1/(1 − hold)."
    >
      <div style={{ opacity: job.phase === 'running' ? 0.5 : 1, transition: 'opacity 150ms' }}>
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
      </div>
    </FigureFrame>
  )
}
