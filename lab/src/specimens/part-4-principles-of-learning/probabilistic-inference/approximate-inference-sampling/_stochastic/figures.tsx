/**
 * Markov chain Monte Carlo and particle filtering on omai-engine/sampling and omai-engine/dynamics: random-walk
 * Metropolis on a banana, Gibbs sampling (zig-zags, chains, blocks and Rao–Blackwellisation), HMC and NUTS trajectories,
 * dual-averaging warmup, MALA against unadjusted Langevin, ESS and R̂ of chains from dispersed starts, and a bootstrap
 * particle filter. The heavier studies run in ./stochastic.worker.ts (./stochastic-study.ts); the chain charts are
 * omai-render's chain views of an omai-engine/exposition `chainDiagnostics` record.
 */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import type { filtering } from 'omai-engine/dynamics'
import { foldIn, keyFromPath, normal } from 'omai-engine/random'
import {
  hmcKernel,
  metropolisHastings,
  nutsKernel,
  type HMCInfo,
  type HMCState,
  type MCMCKernel,
} from 'omai-engine/sampling'
import { toFlat } from 'omai-engine/tensor'
import { band, cartesian, heatmap, histogram, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  chainChartsOf,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { autocorrelationView, ecdfView, energyView, essView, pairView, rankView, traceView } from 'omai-render/views'
import { slot } from '@lab/kit/plot/data'
import {
  ACF_LAGS,
  BANANA,
  BANANA_BOX,
  BLOCK_SAMPLERS,
  bivariateGibbs,
  correlatedGaussian,
  densityBars,
  densityGrid,
  EDGES,
  H_GRID,
  iact,
  PF_T,
  RESAMPLING,
  runChain,
  SCALES,
  TARGET_NAMES,
  targetSpec,
  TRACE_SHOWN,
  type BananaSweep,
  type BlockGibbsResult,
  type Box,
  type ChainRecord,
  type LangevinCurve,
  type LangevinResult,
  type P2,
  type ParticleResult,
  type StochasticJob,
  type TargetName,
  type WarmupResult,
} from './stochastic-study'

const f3 = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const inBox = (p: readonly number[], box: Box): P2 => [
  clamp(p[0] ?? 0, box.x[0], box.x[1]),
  clamp(p[1] ?? 0, box.y[0], box.y[1]),
]
type Tokens = ReturnType<typeof useTokens>

const createWorker = () => new Worker(new URL('./stochastic.worker.ts', import.meta.url), { type: 'module' })

/** A study in the worker, rerun when its input changes; the last finished result stays while a new one runs. */
function useStudy<R>(input: StochasticJob) {
  const key = JSON.stringify(input)
  const job = useMemo(() => JSON.parse(key) as StochasticJob, [key])
  const stages = useMemo(() => [workerStage<undefined, R>({ name: job.kind, createWorker, input: () => job })], [job])
  const run = useJob<R>({ stages, inputs: [job] })
  const [held, setHeld] = useState<R | null>(null)
  if (run.phase === 'done' && run.result !== undefined && run.result !== held) setHeld(run.result)
  return { result: held, running: run.phase !== 'done' && run.phase !== 'error', error: run.phase === 'error' }
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end gap-3">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </div>
  )
}

const Controls = ({ children }: { children: ReactNode }) => <div className="flex w-full flex-col gap-3">{children}</div>

/** A target density behind a chart, faint. */
const surfaceLayer = (s: { x: number[]; y: number[]; z: number[][] }) =>
  heatmap(s.z, { x: s.x, y: s.y, ramp: 'blues', colourBar: false, opacity: 0.7, label: 'π' })

/** A start handle, kept inside the box. */
function StartHandle({ at, box, onChange, t }: { at: P2; box: Box; onChange: (p: P2) => void; t: Tokens }) {
  return (
    <DraggablePoints
      points={[at]}
      labels={['start']}
      colour={t.fg}
      onChange={(p) => {
        const q = p[0]
        if (q) onChange(inBox(q, box))
      }}
    />
  )
}

/** Positions [n][2] as x and y lists, a non-finite point dropped whole. */
function xy(rows: readonly (readonly number[])[]) {
  const ok = (r: readonly number[]) => Number.isFinite(r[0]) && Number.isFinite(r[1])
  return {
    x: rows.map((r) => (ok(r) ? (r[0] ?? 0) : Number.NaN)),
    y: rows.map((r) => (ok(r) ? (r[1] ?? 0) : Number.NaN)),
  }
}

// ── Random-walk Metropolis on a banana ──────────────────────────────────────────────────────────────────────────────

const BANANA_SURFACE = { target: BANANA, box: BANANA_BOX, fromPlot: (q: P2) => [q[0], q[1]] }

export function MetropolisBanana() {
  const t = useTokens()
  const { values: v, set } = useParams({ scale: 0.6, steps: 1500, sx: -2.5, sy: 6 })
  const surface = useMemo(() => densityGrid(BANANA_SURFACE), [])
  // Random-walk Metropolis as omai-engine's metropolisHastings with a Gaussian step, so each proposal can be redrawn
  // from its key and the rejected ones shown.
  const chain = useMemo(() => {
    const propose = (key: Parameters<typeof normal>[0], x: Float64Array) => {
      const z = normal(key, [2]).data
      return {
        proposal: [(x[0] ?? 0) + v.scale * (z[0] ?? 0), (x[1] ?? 0) + v.scale * (z[1] ?? 0)],
        logForward: 0,
        logBackward: 0,
      }
    }
    const kernel = metropolisHastings(BANANA, propose, { name: 'random-walk Metropolis' })
    const key = keyFromPath(0, 'lab/mh-banana')
    let state = kernel.init([v.sx, v.sy])
    const path: number[][] = [Array.from(state.position)]
    const rejected: number[][] = []
    let accepted = 0
    for (let i = 0; i < v.steps; i++) {
      const k = foldIn(key, i)
      const next = kernel.step(k, state)
      if (next.info.accepted) accepted++
      else if (rejected.length < 150) rejected.push(propose(foldIn(k, 0), state.position).proposal)
      state = next.state
      path.push(Array.from(state.position))
    }
    return {
      path: xy(path),
      rejected: xy(rejected),
      rate: accepted / v.steps,
      iact: iact(path.slice(1).map((p) => p[1] ?? 0)),
    }
  }, [v.scale, v.steps, v.sx, v.sy])
  const sweep = useStudy<BananaSweep>({ kind: 'banana-sweep' })
  const buildChain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surfaceLayer(surface),
          points([{ name: 'rejected proposals', ...chain.rejected, colour: slot(t, 3), size: 4, opacity: 0.6 }]),
          lines([{ name: 'chain', ...chain.path, colour: slot(t, 1), width: 1 }]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: BANANA_BOX.x },
          y: { label: 'y', limits: BANANA_BOX.y },
          legend: false,
        },
      ),
    [surface, chain, t],
  )
  const s = sweep.result
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(s
              ? [
                  { name: 'acceptance rate', x: SCALES, y: s.rate, colour: slot(t, 0), markers: true },
                  { name: 'ESS per step (y)', x: SCALES, y: s.ess, colour: slot(t, 1), markers: true },
                ]
              : []),
            {
              name: '0.234',
              x: [SCALES[0] ?? 0.03, SCALES.at(-1) ?? 10],
              y: [0.234, 0.234],
              colour: t.muted,
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          title: s ? undefined : 'sweeping scales…',
          x: { label: 'proposal scale σ', scale: 'log', limits: [0.03, 10] },
          y: { label: 'rate (log scale)', scale: 'log' },
          legend: true,
        },
      ),
    [s, t],
  )
  const readouts: ReadoutItem[] = [
    { label: 'acceptance rate', value: f3(chain.rate) },
    { label: 'integrated autocorrelation time of y', value: f3(chain.iact) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random-walk Metropolis on a banana"
      purpose="The proposal scale trades acceptance against step length: tiny steps are almost always accepted but crawl, large steps are almost always rejected; efficiency peaks in between."
      controls={
        <Controls>
          <Row label="1 · proposal">
            <NumberField
              label="proposal scale σ"
              value={v.scale}
              onChange={(scale) => set({ scale })}
              min={0.03}
              max={10}
              ladder={[0.1, 0.6, 2.4]}
            />
          </Row>
          <Row label="2 · run">
            <NumberField
              label="steps"
              value={v.steps}
              onChange={(steps) => set({ steps })}
              min={100}
              max={5000}
              step={100}
              integer
            />
          </Row>
        </Controls>
      }
      readouts={readouts}
      caption="Left: omai-engine's banana (Haario's, curvature 1, unit scale: log π = −x²/2 − (y − (x² − 1))²/2 + const) with the chain (line) and up to 150 rejected proposals (points); drag the start. Right: over proposal scales from 0.03 to 10, the acceptance rate and the effective sample size per step of y (randomWalkMetropolis, one 2000-step chain each, ESS of the mean); drag the vertical line to set σ. Both axes are logarithmic. The ESS per step peaks at σ between 1 and 3, where the acceptance rate is 0.2–0.4 (the dashed line marks 0.234); smaller steps are accepted more often but explore less."
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[6fr_5fr]">
        <ResponsiveChart
          aspect={1.1}
          build={buildChain}
          overlay={<StartHandle at={[v.sx, v.sy]} box={BANANA_BOX} onChange={([sx, sy]) => set({ sx, sy })} t={t} />}
        />
        <ResponsiveChart
          aspect={1.1}
          build={buildSweep}
          overlay={
            <DraggableLine
              axis="x"
              value={v.scale}
              min={0.03}
              max={10}
              onChange={(scale) => set({ scale: Number(scale.toPrecision(3)) })}
              label={`σ = ${f3(v.scale)}`}
              colour={t.fg}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Gibbs zig-zag ───────────────────────────────────────────────────────────────────────────────────────────────────

const GIBBS_BOX: Box = { x: [-3.5, 3.5], y: [-3.5, 3.5] }
const ZIGZAG_SWEEPS = 60

export function GibbsZigZag() {
  const t = useTokens()
  const { values: v, set } = useParams({ rho: 0.9, sx: -3, sy: 2.5 })
  const surface = useMemo(
    () => densityGrid({ target: correlatedGaussian(v.rho), box: GIBBS_BOX, fromPlot: (q: P2) => [q[0], q[1]] }),
    [v.rho],
  )
  const kernel = useMemo(() => bivariateGibbs(v.rho), [v.rho])
  // Sweep k updates x₀ then x₁: the path goes (a_k−1, b_k−1) → (a_k, b_k−1) → (a_k, b_k).
  const run = useMemo(() => {
    const ends = runChain(kernel, [v.sx, v.sy], ZIGZAG_SWEEPS, keyFromPath(0, 'lab/gibbs-zigzag')).positions
    const moves: number[][] = [ends[0] ?? [v.sx, v.sy]]
    for (let k = 1; k < ends.length; k++) moves.push([ends[k]?.[0] ?? 0, ends[k - 1]?.[1] ?? 0], ends[k] ?? [0, 0])
    return { ends, moves }
  }, [kernel, v.sx, v.sy])
  const long = useMemo(() => {
    const x = runChain(kernel, [0, 0], 4000, keyFromPath(0, 'lab/gibbs-long')).positions.slice(1)
    return iact(x.map((p) => p[0] ?? 0))
  }, [kernel])
  const pb = usePlayback(ZIGZAG_SWEEPS + 1, { fps: 60 })
  const sweep = Math.min(pb.frame, ZIGZAG_SWEEPS)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surfaceLayer(surface),
          lines([{ name: 'coordinate moves', ...xy(run.moves.slice(0, 1 + 2 * sweep)), colour: slot(t, 1) }]),
          points([{ name: 'end of each sweep', ...xy(run.ends.slice(0, sweep + 1)), colour: slot(t, 2), size: 6 }]),
        ],
        {
          figure: fig,
          x: { label: 'x₀', limits: GIBBS_BOX.x },
          y: { label: 'x₁', limits: GIBBS_BOX.y },
          aspect: 'equal',
          legend: false,
        },
      ),
    [surface, run, sweep, t],
  )
  const readouts: ReadoutItem[] = [
    { label: 'conditional sd √(1 − ρ²)', value: f3(Math.sqrt(1 - v.rho * v.rho)) },
    { label: 'integrated autocorrelation time of x₀ (4000 sweeps)', value: f3(long) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Gibbs sampling zig-zags along the axes"
      purpose="Each update moves one coordinate to a draw from its conditional N(ρ·other, 1 − ρ²), so a strong correlation makes every step short."
      controls={
        <Controls>
          <Row label="1 · target">
            <NumberField
              label="correlation ρ"
              value={v.rho}
              onChange={(rho) => set({ rho })}
              min={-0.99}
              max={0.99}
              step={0.01}
            />
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `2 · sweep ${f}`} />
          </div>
        </Controls>
      }
      readouts={readouts}
      caption="Play the sweeps. omai-engine's blockedGibbs updates x₀ then x₁, each from its Gaussian conditional: the path alternates horizontal (x₀ update) and vertical (x₁ update) moves; points mark the end of each sweep. Drag the start. As |ρ| → 1 the steps shrink and the autocorrelation time, (1 + ρ²)/(1 − ρ²) for this sampler, grows without bound."
    >
      <ResponsiveChart
        aspect={1}
        build={build}
        overlay={<StartHandle at={[v.sx, v.sy]} box={GIBBS_BOX} onChange={([sx, sy]) => set({ sx, sy })} t={t} />}
      />
    </FigureFrame>
  )
}

// ── Chains as omai-render chain views ───────────────────────────────────────────────────────────────────────────────

/** The chain charts of a record, one at a time under a choice, with R̂ and the bulk ESS of each quantity. */
function ChainCharts({ result, running }: { result: ChainRecord | null; running: boolean }) {
  const [chart, setChart] = useState('trace')
  const available = useMemo(
    () => (result ? chainChartsOf(result.record).filter((c) => c !== 'table') : ['trace']),
    [result],
  )
  const which = available.includes(chart) ? chart : 'trace'
  const build = useCallback(
    (fig: Figure) => {
      if (!result) return cartesian([], { figure: fig, title: 'sampling…' })
      const r = result.record
      switch (which) {
        case 'rank':
          return rankView(r, { figure: fig })
        case 'ecdf':
          return ecdfView(r, { figure: fig })
        case 'autocorrelation':
          return autocorrelationView(r, { figure: fig })
        case 'ess by quantile':
          return essView(r, { figure: fig, curve: 'quantile' })
        case 'ess growth':
          return essView(r, { figure: fig, curve: 'evolution' })
        case 'energy':
          return energyView(r, { figure: fig })
        case 'pairs':
          return pairView(r, { figure: fig })
        default:
          return traceView(r, { figure: fig })
      }
    },
    [result, which],
  )
  return (
    <div className="flex w-full flex-col gap-2" style={{ opacity: running && result ? 0.6 : 1 }}>
      <Choice label="chart" value={which} options={available} onChange={(c: string) => setChart(c)} />
      <ResponsiveChart aspect={1.7} narrowAspect={1.1} build={build} />
    </div>
  )
}

const chainReadouts = (result: ChainRecord | null): ReadoutItem[] =>
  result
    ? result.rows.flatMap((r) => [
        { label: `R̂ of ${r.name}`, value: f3(r.rhat) },
        { label: `bulk ESS of ${r.name}`, value: `${f3(r.ess)} of ${r.draws}` },
      ])
    : [{ label: 'chains', value: 'sampling…' }]

export function GibbsChains() {
  const { values: v, set } = useParams({ rho: 0.95, steps: 1000 })
  const study = useStudy<ChainRecord>({ kind: 'gibbs-chains', rho: v.rho, steps: v.steps })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gibbs chains on a correlated Gaussian"
      purpose="Slow mixing shows as long trends in the trace, a slowly decaying ACF and a small ESS: a strong correlation makes Gibbs chains crawl."
      controls={
        <Controls>
          <Row label="1 · target">
            <NumberField
              label="correlation ρ"
              value={v.rho}
              onChange={(rho) => set({ rho })}
              min={0}
              max={0.995}
              step={0.005}
            />
          </Row>
          <Row label="2 · run">
            <NumberField
              label="sweeps"
              value={v.steps}
              onChange={(steps) => set({ steps })}
              min={100}
              max={5000}
              step={100}
              integer
            />
          </Row>
        </Controls>
      }
      readouts={chainReadouts(study.result)}
      caption="Four chains of omai-engine's blockedGibbs (sampleChains) start on a circle of radius 3; the charts are omai-render's chain views of a chainDiagnostics record (trace, rank, ECDF difference, autocorrelation), with the rank-normalised R̂ and bulk ESS of omai-engine/sampling. With ρ = 0.95 the ACF decays slowly and the bulk ESS is a small fraction of the draws; lower ρ and the chains mix within a few sweeps."
    >
      <ChainCharts result={study.result} running={study.running} />
    </FigureFrame>
  )
}

// ── Block Gibbs and Rao–Blackwellisation ────────────────────────────────────────────────────────────────────────────

export function BlockGibbs() {
  const t = useTokens()
  const { values: v, set } = useParams({ rho: 0.98, c: 0.4, steps: 1000 })
  const study = useStudy<BlockGibbsResult>({ kind: 'block-gibbs', rho: v.rho, c: v.c, steps: v.steps })
  const r = study.result
  const iterations = useMemo(() => Array.from({ length: TRACE_SHOWN }, (_, i) => i + 1), [])
  const lags = useMemo(() => Array.from({ length: ACF_LAGS + 1 }, (_, k) => k), [])
  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r
              ? r.map((s, k) => ({
                  name: s.name,
                  x: iterations.slice(0, s.trace.length),
                  y: s.trace,
                  colour: slot(t, k),
                  width: 1,
                }))
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: 'sweep', limits: [1, TRACE_SHOWN] },
          y: { label: 'x₀ (chain 1)', limits: [-4, 4] },
          legend: true,
        },
      ),
    [r, iterations, t],
  )
  const buildAcf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r
              ? r.map((s, k) => ({
                  name: s.name,
                  x: lags.slice(0, s.acf.length),
                  y: s.acf,
                  colour: slot(t, k),
                  markers: true,
                }))
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: 'lag', limits: [0, ACF_LAGS] },
          y: { label: 'autocorrelation of x₀', limits: [-0.2, 1] },
          legend: true,
        },
      ),
    [r, lags, t],
  )
  const readouts: ReadoutItem[] = r
    ? r.flatMap((s) => [
        { label: `${s.name}: bulk ESS of x₀`, value: `${f3(s.ess)} of ${s.draws}` },
        { label: `${s.name}: MCSE of the mean of x₀, draws`, value: f3(s.mcse) },
        { label: `${s.name}: MCSE, Rao–Blackwellised`, value: f3(s.mcseRb) },
      ])
    : [{ label: 'chains', value: study.error ? 'the covariance is not positive definite' : 'sampling…' }]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Block Gibbs and Rao–Blackwellisation"
      purpose="Drawing the strongly correlated pair (x₀, x₁) as one block removes the zig-zag that slows single-site Gibbs; averaging the conditional mean E[x₀ | rest] in place of the draws lowers the Monte Carlo error further."
      controls={
        <Controls>
          <Row label="1 · target">
            <NumberField
              label="correlation of x₀ and x₁ ρ"
              value={v.rho}
              onChange={(rho) => set({ rho })}
              min={0}
              max={0.995}
              step={0.005}
            />
            <NumberField
              label="correlation of each with x₂"
              value={v.c}
              onChange={(c) => set({ c })}
              min={0}
              max={0.6}
              step={0.05}
            />
          </Row>
          <Row label="2 · run">
            <NumberField
              label="sweeps per chain"
              value={v.steps}
              onChange={(steps) => set({ steps })}
              min={200}
              max={4000}
              step={100}
              integer
            />
          </Row>
        </Controls>
      }
      readouts={readouts}
      caption={`A trivariate Gaussian target, zero mean and unit variances; four chains per sampler of omai-engine's blockedGibbs with Gaussian conditional blocks for two partitions (${BLOCK_SAMPLERS.map((b) => b.name).join('; ')}). Left: the first ${TRACE_SHOWN} sweeps of x₀ in chain 1 for each sampler. Right: the autocorrelation of x₀. With ρ near 1 the single-site chain wanders and its autocorrelation decays over tens of lags, while the block chain's falls almost at once. The Rao–Blackwellised estimate averages E[x₀ | the coordinates outside its block]: for the block sampler that is a multiple of x₂, which varies far less than x₀ itself. ESS and MCSE are omai-engine/sampling's ess and mcse.`}
    >
      <div
        className="grid w-full grid-cols-1 gap-3 md:grid-cols-[3fr_2fr]"
        style={{ opacity: study.running && r ? 0.6 : 1 }}
      >
        <ResponsiveChart aspect={1.5} build={buildTrace} />
        <ResponsiveChart aspect={1.1} build={buildAcf} />
      </div>
    </FigureFrame>
  )
}

// ── HMC trajectories ────────────────────────────────────────────────────────────────────────────────────────────────

type SamplerName = 'HMC' | 'NUTS'
const SAMPLERS: SamplerName[] = ['HMC', 'NUTS']
const ITERATIONS = 30

type Step = {
  /** The sampler's state after the iteration, in plot coordinates. */
  sample: P2
  /** The leapfrog points (HMC only), in plot coordinates, and H at each. */
  trajectory: P2[]
  energies: number[]
  energyError: number
  accepted: boolean
  divergent: boolean
  treeDepth: number
  acceptance: number
}

export function HmcTrajectories() {
  const t = useTokens()
  const { values: v, set } = useParams({
    target: 'banana' as TargetName,
    sampler: 'HMC' as SamplerName,
    eps: 0.25,
    L: 20,
  })
  const spec = targetSpec(v.target)
  const [starts, setStarts] = useState<Record<TargetName, P2>>(() => ({
    banana: targetSpec('banana').start,
    'correlated Gaussian': targetSpec('correlated Gaussian').start,
    funnel: targetSpec('funnel').start,
  }))
  const start = starts[v.target]
  const surface = useMemo(() => densityGrid(spec), [spec])
  const run = useMemo(() => {
    const kernel: MCMCKernel<HMCState> =
      v.sampler === 'HMC'
        ? hmcKernel(spec.target, { stepSize: v.eps, numIntegrationSteps: v.L, recordTrajectory: true })
        : nutsKernel(spec.target, { stepSize: v.eps })
    const key = keyFromPath(0, 'lab/hmc-trajectories')
    let state = kernel.init(spec.fromPlot(start))
    const steps: Step[] = [
      {
        sample: start,
        trajectory: [],
        energies: [],
        energyError: Number.NaN,
        accepted: true,
        divergent: false,
        treeDepth: 0,
        acceptance: Number.NaN,
      },
    ]
    for (let i = 0; i < ITERATIONS; i++) {
      const tr = kernel.step(foldIn(key, i), state)
      const info: HMCInfo = tr.info
      const traj = info.trajectory
      const pos = traj ? toFlat(traj.positions) : []
      const trajectory: P2[] = []
      for (let j = 0; j + 1 < pos.length; j += 2) trajectory.push(spec.toPlot([pos[j] ?? 0, pos[j + 1] ?? 0]))
      state = tr.state
      steps.push({
        sample: spec.toPlot(state.position),
        trajectory,
        energies: traj ? Array.from(toFlat(traj.energies), (h) => (Number.isFinite(h) ? h : Number.NaN)) : [],
        energyError: traj?.energyError ?? Number.NaN,
        accepted: info.accepted,
        divergent: info.divergent === true,
        treeDepth: info.treeDepth ?? 0,
        acceptance: info.acceptanceRate,
      })
    }
    return steps
  }, [spec, start, v.sampler, v.eps, v.L])
  const pb = usePlayback(ITERATIONS + 1, { fps: 60 })
  const i = Math.min(pb.frame, ITERATIONS)
  const st = run[i] ?? run[0]
  const layers = useMemo(() => {
    const past: P2[] = run.slice(1, i).flatMap((s) => [...s.trajectory, [Number.NaN, Number.NaN] as P2])
    return { past: xy(past), current: xy(st?.trajectory ?? []), samples: xy(run.slice(0, i + 1).map((s) => s.sample)) }
  }, [run, i, st])
  const whole = useMemo(() => {
    const moved = run.slice(1)
    let jump = 0
    for (let k = 1; k < run.length; k++) {
      const a = run[k - 1]?.sample ?? [0, 0]
      const b = run[k]?.sample ?? [0, 0]
      jump += Math.hypot(b[0] - a[0], b[1] - a[1])
    }
    return {
      rate: moved.reduce((a, s) => a + s.acceptance, 0) / Math.max(1, moved.length),
      divergent: moved.filter((s) => s.divergent).length,
      jump: jump / Math.max(1, moved.length),
    }
  }, [run])
  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surfaceLayer(surface),
          lines([
            { name: 'earlier trajectories', ...layers.past, colour: slot(t, 1), width: 1, opacity: 0.6 },
            { name: 'current trajectory', ...layers.current, colour: slot(t, 2), markers: true },
          ]),
          points([{ name: 'samples', ...layers.samples, colour: slot(t, 3), size: 6 }]),
        ],
        {
          figure: fig,
          x: { label: spec.axes[0], limits: spec.box.x },
          y: { label: spec.axes[1], limits: spec.box.y },
          legend: false,
        },
      ),
    [surface, layers, spec, t],
  )
  const energy = st?.energies ?? []
  const buildEnergy = useCallback(
    (fig: Figure) => {
      const steps = energy.map((_, k) => k)
      const h0 = energy[0] ?? Number.NaN
      const curves: Curve[] =
        energy.length > 1
          ? [
              { name: 'H along the trajectory', x: steps, y: energy, colour: slot(t, 2), markers: true },
              { name: 'H at the start', x: [0, steps.length - 1], y: [h0, h0], colour: t.muted, dash: 'dashed' },
            ]
          : []
      return cartesian([lines(curves)], {
        figure: fig,
        title:
          v.sampler === 'NUTS' ? 'NUTS keeps no trajectory (an engine gap)' : i === 0 ? 'no trajectory yet' : undefined,
        x: { label: 'leapfrog step', ...(curves.length ? {} : { limits: [0, 1] }) },
        y: { label: 'H', ...(curves.length ? {} : { limits: [0, 1] }) },
        legend: false,
      })
    },
    [energy, t, v.sampler, i],
  )
  const readouts: ReadoutItem[] = [
    { label: 'iteration', value: i },
    { label: 'energy error ΔH', value: i > 0 && st ? f3(st.energyError) : '—' },
    { label: 'accepted', value: i > 0 && st ? (st.accepted ? 'yes' : 'no') : '—' },
    ...(v.sampler === 'NUTS' ? [{ label: 'tree depth', value: i > 0 && st ? st.treeDepth : '—' }] : []),
    { label: 'acceptance rate (whole run)', value: f3(whole.rate) },
    { label: 'divergent trajectories', value: whole.divergent },
    { label: 'mean jump |θₜ − θₜ₋₁|', value: f3(whole.jump) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="HMC trajectories and their energy"
      purpose="Leapfrog integration follows the Hamiltonian flow, so H stays nearly constant and distant proposals are accepted; too large a step makes H drift and the proposal is rejected or diverges."
      controls={
        <Controls>
          <Row label="1 · target">
            <Choice
              label="target"
              value={v.target}
              onChange={(target: TargetName) => set({ target })}
              options={[...TARGET_NAMES]}
            />
          </Row>
          <Row label="2 · sampler">
            <Choice
              label="sampler"
              value={v.sampler}
              onChange={(sampler: SamplerName) => set({ sampler })}
              options={SAMPLERS}
            />
            <NumberField
              label="step size ε"
              value={v.eps}
              onChange={(eps) => set({ eps })}
              min={0.01}
              max={1.5}
              step={0.01}
            />
            {v.sampler === 'HMC' && (
              <NumberField label="leapfrog steps L" value={v.L} onChange={(L) => set({ L })} min={1} max={80} integer />
            )}
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `3 · iteration ${f}`} />
          </div>
        </Controls>
      }
      readouts={readouts}
      caption="Play the iterations from the start. Top: every trajectory up to the current iteration (thin), the current one with its leapfrog points (omai-engine's hmcKernel with recordTrajectory), and the samples. Drag the start. Bottom: the Hamiltonian H = −log π + ½|p|² at each leapfrog point of the current trajectory. The funnel is omai-engine's nealsFunnel (v ~ N(0, 3²), x | v ~ N(0, e^v)), drawn x across and v up; its neck needs a small ε, so a step that suits the mouth diverges there. NUTS (nutsKernel, multinomial sampling as in Stan) shows its samples, tree depth and acceptance; omai-engine's NUTS does not record the integrated trajectory or offer Hoffman and Gelman's slice variant."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart
          aspect={1.4}
          build={buildPath}
          overlay={
            <StartHandle
              at={start}
              box={spec.box}
              onChange={(p) => setStarts((s) => ({ ...s, [v.target]: p }))}
              t={t}
            />
          }
        />
        <ResponsiveChart aspect={2.6} narrowAspect={1.8} build={buildEnergy} />
      </div>
    </FigureFrame>
  )
}

// ── Warmup: dual-averaging step-size adaptation ─────────────────────────────────────────────────────────────────────

export function WarmupAdaptation() {
  const t = useTokens()
  const { values: v, set } = useParams({
    target: 'correlated Gaussian' as TargetName,
    sampler: 'NUTS' as SamplerName,
    L: 10,
    eps0: 1.5,
    delta: 0.8,
    warmup: 150,
  })
  const study = useStudy<WarmupResult>({
    kind: 'warmup',
    target: v.target,
    sampler: v.sampler,
    L: v.L,
    eps0: v.eps0,
    delta: v.delta,
    warmup: v.warmup,
  })
  const r = study.result
  const count = (r?.iteration.length ?? 0) + 1
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [r, pause, seek])
  const i = Math.min(pb.frame, count - 1)
  const N = r?.iteration.length ?? 2 * v.warmup
  const w = r ? Math.round(N / 2) : v.warmup
  const epsRange: [number, number] = r
    ? [Math.min(...r.stepSize, ...r.stepSizeBar) * 0.8, Math.max(...r.stepSize, ...r.stepSizeBar) * 1.25]
    : [0.01, 2]
  const buildEps = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = r
        ? [
            { name: 'ε (whole run)', x: r.iteration, y: r.stepSize, colour: t.muted, width: 1, opacity: 0.5 },
            { name: 'ε used', x: r.iteration.slice(0, i), y: r.stepSize.slice(0, i), colour: slot(t, 0) },
            { name: 'ε̄', x: r.iteration.slice(0, i), y: r.stepSizeBar.slice(0, i), colour: slot(t, 1) },
            { name: 'end of warmup', x: [w, w], y: epsRange, colour: t.muted, dash: 'dashed' },
            ...(i > 0 ? [{ name: 'this iteration', x: [i, i], y: epsRange, colour: t.fg, width: 1 }] : []),
          ]
        : []
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'iteration', limits: [0, N] },
        y: { label: 'step size ε', scale: 'log', limits: epsRange },
        legend: true,
      })
    },
    [r, i, t, N, w, epsRange],
  )
  const buildAccept = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              points([
                { name: 'acceptance (whole run)', x: r.iteration, y: r.accept, colour: t.muted, size: 3, opacity: 0.4 },
                {
                  name: 'acceptance statistic',
                  x: r.iteration.slice(0, i),
                  y: r.accept.slice(0, i),
                  colour: slot(t, 0),
                  size: 4,
                },
              ]),
              lines([
                {
                  name: 'running mean (whole run)',
                  x: r.iteration,
                  y: r.runningMean,
                  colour: t.muted,
                  width: 1,
                  opacity: 0.5,
                },
                {
                  name: 'running mean (warmup)',
                  x: r.iteration.slice(0, i),
                  y: r.runningMean.slice(0, i),
                  colour: slot(t, 1),
                },
                { name: 'δ', x: [0, N], y: [v.delta, v.delta], colour: t.muted, dash: 'dashed' },
                { name: 'end of warmup', x: [w, w], y: [0, 1], colour: t.muted, dash: 'dashed' },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'iteration', limits: [0, N] },
          y: { label: 'acceptance statistic', limits: [0, 1] },
          legend: true,
        },
      ),
    [r, i, t, N, w, v.delta],
  )
  const readouts: ReadoutItem[] = [
    { label: 'phase', value: i === 0 ? '—' : i <= w ? 'warmup' : 'sampling' },
    { label: 'ε used', value: r && i > 0 ? f3(r.stepSize[i - 1]) : '—' },
    { label: 'ε̄ so far', value: r && i > 0 ? f3(r.stepSizeBar[i - 1]) : '—' },
    { label: 'acceptance statistic', value: r && i > 0 ? f3(r.accept[i - 1]) : '—' },
    { label: 'final ε = ε̄', value: f3(r?.stepSizeBar.at(-1)) },
    { label: 'mean acceptance after warmup', value: f3(r?.postMean) },
    { label: 'divergent trajectories', value: r ? r.divergent : '—' },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Warmup: dual-averaging step-size adaptation"
      purpose="During warmup, dual averaging moves log ε against the error δ − a of each step's acceptance statistic a, so the running mean of a reaches δ; after warmup ε is frozen at the averaged ε̄."
      controls={
        <Controls>
          <Row label="1 · target">
            <Choice
              label="target"
              value={v.target}
              onChange={(target: TargetName) => set({ target })}
              options={[...TARGET_NAMES]}
            />
          </Row>
          <Row label="2 · sampler">
            <Choice
              label="sampler"
              value={v.sampler}
              onChange={(sampler: SamplerName) => set({ sampler })}
              options={['NUTS', 'HMC']}
            />
            {v.sampler === 'HMC' && (
              <NumberField label="leapfrog steps L" value={v.L} onChange={(L) => set({ L })} min={1} max={40} integer />
            )}
          </Row>
          <Row label="3 · adaptation">
            <NumberField
              label="initial step size ε₀"
              value={v.eps0}
              onChange={(eps0) => set({ eps0 })}
              min={0.01}
              max={2}
              step={0.01}
            />
            <NumberField
              label="target acceptance δ"
              value={v.delta}
              onChange={(delta) => set({ delta })}
              min={0.5}
              max={0.95}
              step={0.01}
            />
            <NumberField
              label="warmup steps"
              value={v.warmup}
              onChange={(warmup) => set({ warmup })}
              min={20}
              max={300}
              step={10}
              integer
            />
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `4 · iteration ${f}`} />
          </div>
        </Controls>
      }
      readouts={readouts}
      caption="Hoffman and Gelman (2014), §3.2: the same adaptation for HMC and NUTS, composed in the worker from omai-engine's dualAveragingInit, dualAveragingUpdate and dualAveragingFinal around hmcKernel or nutsKernel, one transition at a time from (0.5, 0.5), for the warmup and as many sampling steps again. Play the iterations. Faint lines show the whole run; the solid ones the iterations so far. Top: the step size each iteration used (log scale) and the average ε̄ it converges to. Bottom: each iteration's acceptance statistic (points), its running mean over warmup, and the target δ. A large ε₀ starts with low acceptance, so ε shrinks; a small ε₀ starts near 1, so ε grows."
    >
      <div className="flex w-full flex-col gap-2" style={{ opacity: study.running && r ? 0.6 : 1 }}>
        <ResponsiveChart aspect={2.4} narrowAspect={1.6} build={buildEps} />
        <ResponsiveChart aspect={2.4} narrowAspect={1.6} build={buildAccept} />
      </div>
    </FigureFrame>
  )
}

// ── MALA against ULA ────────────────────────────────────────────────────────────────────────────────────────────────

const DENSITY_X = Array.from({ length: 181 }, (_, i) => -4.5 + (9 * i) / 180)
const DENSITY_Y = DENSITY_X.map((x) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI))

export function LangevinBias() {
  const t = useTokens()
  const { values: v, set } = useParams({ h: 0.6 })
  const at = useStudy<LangevinResult>({ kind: 'langevin', h: v.h })
  const curve = useStudy<LangevinCurve>({ kind: 'langevin-curve' })
  const r = at.result
  const malaDensity = useMemo(() => (r ? densityBars(r.mala) : []), [r])
  const centres = useMemo(() => EDGES.slice(1).map((e, k) => (e + (EDGES[k] ?? 0)) / 2), [])
  const buildDraws = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(r
            ? [histogram(r.ula, { bins: EDGES, density: true, name: 'ULA draws', colour: slot(t, 0), opacity: 0.6 })]
            : []),
          lines([
            ...(r ? [{ name: 'MALA draws', x: centres, y: malaDensity, colour: slot(t, 1), markers: true }] : []),
            { name: 'target N(0, 1)', x: DENSITY_X, y: DENSITY_Y, colour: t.fg, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-4.5, 4.5] }, y: { label: 'density' }, legend: true },
      ),
    [r, centres, malaDensity, t],
  )
  const c = curve.result
  const buildVariance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(c
              ? [
                  { name: 'ULA variance', x: H_GRID, y: c.u, colour: slot(t, 0), markers: true },
                  { name: 'MALA variance', x: H_GRID, y: c.m, colour: slot(t, 1), markers: true },
                ]
              : []),
            {
              name: 'target variance 1',
              x: [H_GRID[0] ?? 0.05, H_GRID.at(-1) ?? 1.5],
              y: [1, 1],
              colour: t.muted,
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          title: c ? undefined : 'sweeping step sizes…',
          x: { label: 'step size h', limits: [0, 1.55] },
          y: { label: 'variance' },
          legend: true,
        },
      ),
    [c, t],
  )
  const readouts: ReadoutItem[] = [
    { label: 'ULA variance', value: f3(r?.ulaVar) },
    { label: 'MALA variance', value: f3(r?.malaVar) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="MALA corrects the bias of unadjusted Langevin"
      purpose="ULA keeps every Euler step and so samples a law wider than the target by O(h); MALA's Metropolis test removes the bias."
      controls={
        <Row label="1 · step">
          <NumberField label="step size h" value={v.h} onChange={(h) => set({ h })} min={0.05} max={1.5} step={0.05} />
        </Row>
      }
      readouts={readouts}
      caption="Target N(0, 1); omai-engine's ulaKernel and malaKernel, x′ = x + h ∇log π(x) + √(2h) z, two chains of 10 000 steps each after 100 discarded. Left: the histogram of ULA draws (bars) and of MALA draws (points) against the target. Right: the sample variance of each sampler over step sizes (4000 steps per point); drag the vertical line to set h. ULA's variance grows like 1/(1 − h/2); MALA stays at 1 while its acceptance rate falls."
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2" style={{ opacity: at.running && r ? 0.6 : 1 }}>
        <ResponsiveChart aspect={1.2} build={buildDraws} />
        <ResponsiveChart
          aspect={1.2}
          build={buildVariance}
          overlay={
            <DraggableLine
              axis="x"
              value={v.h}
              min={0.05}
              max={1.5}
              step={0.05}
              onChange={(h) => set({ h })}
              label={`h = ${f3(v.h)}`}
              colour={t.fg}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Diagnostics ─────────────────────────────────────────────────────────────────────────────────────────────────────

export function Diagnostics() {
  const { values: v, set } = useParams({ chains: 4, steps: 400, scale: 0.3 })
  const study = useStudy<ChainRecord>({ kind: 'diagnostics', chains: v.chains, steps: v.steps, scale: v.scale })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ESS and R̂ for random-walk Metropolis on the banana"
      purpose="Chains from dispersed starts disagree until they have forgotten their starts: R̂ stays well above 1 and the ESS is tiny until then."
      controls={
        <Controls>
          <Row label="1 · chains">
            <NumberField
              label="chains"
              value={v.chains}
              onChange={(chains) => set({ chains })}
              min={1}
              max={8}
              integer
            />
            <NumberField
              label="steps per chain"
              value={v.steps}
              onChange={(steps) => set({ steps })}
              min={50}
              max={5000}
              step={50}
              integer
            />
          </Row>
          <Row label="2 · proposal">
            <NumberField
              label="proposal scale σ"
              value={v.scale}
              onChange={(scale) => set({ scale })}
              min={0.05}
              max={3}
              step={0.05}
            />
          </Row>
        </Controls>
      }
      readouts={chainReadouts(study.result)}
      caption="omai-engine's randomWalkMetropolis on the banana (sampleChains), each chain from a dispersed start x ~ N(0, 2²), y ~ N(3, 3²); the charts are omai-render's chain views of a chainDiagnostics record, with the rank-normalised R̂ and bulk ESS (R̂ needs two chains). With 400 steps and σ = 0.3 the chains are still apart: R̂ is well above 1.01 and the ESS is tiny. Raise the steps (or tune σ near 1) and R̂ falls towards 1 while the ESS grows."
    >
      <ChainCharts result={study.result} running={study.running} />
    </FigureFrame>
  )
}

// ── Particle filter ─────────────────────────────────────────────────────────────────────────────────────────────────

const TIMES = Array.from({ length: PF_T }, (_, i) => i)

export function ParticleFilter() {
  const t = useTokens()
  const { values: v, set } = useParams({ N: 500, scheme: 'systematic' as filtering.Resampling, threshold: 0.5 })
  const study = useStudy<ParticleResult>({ kind: 'particle', N: v.N, scheme: v.scheme, threshold: v.threshold })
  const r = study.result
  const pb = usePlayback(PF_T, { fps: 60 })
  const at = Math.min(pb.frame, PF_T - 1)
  const buildState = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              band([
                {
                  x: TIMES,
                  lower: r.mean.map((m, k) => m - 2 * (r.sd[k] ?? 0)),
                  upper: r.mean.map((m, k) => m + 2 * (r.sd[k] ?? 0)),
                  colour: slot(t, 0),
                  opacity: 0.15,
                },
              ]),
              lines([
                { name: 'true state', x: TIMES, y: r.world.xs, colour: t.fg, width: 2 },
                { name: 'filter mean', x: TIMES, y: r.mean, colour: slot(t, 0) },
              ]),
              points([
                {
                  name: 'particles at t',
                  x: (r.clouds[at] ?? []).map(() => at),
                  y: r.clouds[at] ?? [],
                  colour: slot(t, 2),
                  size: 3,
                  opacity: 0.4,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: r ? undefined : 'filtering…',
          x: { label: 't', limits: [0, PF_T - 1] },
          y: { label: 'x' },
          legend: true,
        },
      ),
    [r, at, t],
  )
  const buildEss = useCallback(
    (fig: Figure) => {
      const rx = r ? TIMES.filter((k) => r.resampled[k]) : []
      return cartesian(
        r
          ? [
              lines([
                { name: 'ESS', x: TIMES, y: r.ess, colour: slot(t, 0) },
                {
                  name: 'threshold',
                  x: [0, PF_T - 1],
                  y: [v.threshold * v.N, v.threshold * v.N],
                  colour: t.muted,
                  dash: 'dashed',
                },
                { name: 't', x: [at, at], y: [0, v.N], colour: t.fg, width: 1 },
              ]),
              points([
                { name: 'resampled after', x: rx, y: rx.map((k) => r.ess[k] ?? 0), colour: slot(t, 1), size: 6 },
              ]),
            ]
          : [],
        { figure: fig, x: { label: 't', limits: [0, PF_T - 1] }, y: { label: 'ESS', limits: [0, v.N] }, legend: true },
      )
    },
    [r, at, t, v.threshold, v.N],
  )
  const readouts: ReadoutItem[] = [
    { label: 't', value: at },
    { label: 'ESS at t', value: f3(r?.ess[at]) },
    { label: 'resampling steps', value: r ? r.resampled.reduce((a, b) => a + b, 0) : '—' },
    { label: 'log p(y₀:T) estimate', value: f3(r?.logEvidence) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="A bootstrap particle filter on the nonlinear growth model"
      purpose="Particles move through the transition, are weighted by the observation and resampled when the ESS falls; y = x²/20 hides the sign of x, so the filtering distribution is often bimodal."
      controls={
        <Controls>
          <Row label="1 · filter">
            <NumberField
              label="particles N"
              value={v.N}
              onChange={(N) => set({ N })}
              min={20}
              max={3000}
              step={10}
              integer
            />
            <Choice
              label="resampling"
              value={v.scheme}
              onChange={(scheme: filtering.Resampling) => set({ scheme })}
              options={[...RESAMPLING]}
            />
            <NumberField
              label="resample when ESS / N <"
              value={v.threshold}
              onChange={(threshold) => set({ threshold })}
              min={0}
              max={1}
              step={0.05}
            />
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `2 · time t = ${f}`} />
          </div>
        </Controls>
      }
      readouts={readouts}
      caption="xₜ = xₜ₋₁/2 + 25xₜ₋₁/(1 + xₜ₋₁²) + 8 cos(1.2t) + N(0, 10), yₜ = xₜ²/20 + N(0, 1), x₀ ~ N(0, 5) (Kitagawa 1996; Gordon et al. 1993), filtered by omai-engine's bootstrapParticleAlgorithm (omai-engine/dynamics) in the worker. Top: the true state, the filter mean ± 2 sd (the band) and the particle cloud at the player's time (up to 300 particles). Bottom: the ESS after weighting, with points where the particles were resampled before the next move. With few particles or threshold 0 (never resample) the weights collapse and the filter loses the state."
    >
      <div className="flex w-full flex-col gap-2" style={{ opacity: study.running && r ? 0.6 : 1 }}>
        <ResponsiveChart aspect={2} narrowAspect={1.4} build={buildState} />
        <ResponsiveChart aspect={3.2} narrowAspect={2} build={buildEss} />
      </div>
    </FigureFrame>
  )
}
