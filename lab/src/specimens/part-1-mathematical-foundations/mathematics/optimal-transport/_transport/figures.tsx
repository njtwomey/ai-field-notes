import { makeBlobs } from 'omai-engine/datasets'
import { cdist } from 'omai-engine/numerics/geometry'
import { emd, sinkhornAlgorithm, wasserstein1d } from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import { item, toArray, toFlat, type Tensor } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { useCallback, useMemo } from 'react'
import { band, cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'

const SEED = 1
const SOURCE = makeBlobs(keyFromPath(SEED, 'ot-source'), { n: 12, centers: [[-2, 0]], sd: 0.8 }).data.x as Tensor
const TARGET = makeBlobs(keyFromPath(SEED, 'ot-target'), {
  n: 15,
  centers: [
    [2, 0.5],
    [1.5, -1.5],
  ],
  sd: 0.4,
}).data.x as Tensor
const N_SOURCE = 12
const N_TARGET = 15
/** Squared-distance cost [12, 15]. */
const C = cdist(SOURCE, TARGET, 'sqeuclidean') as Tensor
const COST = toArray(C) as number[][]
const A = Array.from({ length: N_SOURCE }, () => 1 / N_SOURCE)
const B = Array.from({ length: N_TARGET }, () => 1 / N_TARGET)
const EXACT = emd(A, B, C)
const SRC = toArray(SOURCE) as number[][]
const TGT = toArray(TARGET) as number[][]

/** The entropic plan of dual potentials f, g: P_ij = exp((f_i + g_j − C_ij)/ε). */
function planOf(f: readonly number[], g: readonly number[], eps: number): number[][] {
  return COST.map((row, i) => row.map((c, j) => Math.exp(((f[i] ?? 0) + (g[j] ?? 0) - c) / eps)))
}

/** The couplings carrying at least `threshold`, as one polyline broken by NaN between segments. */
function couplings(plan: number[][], threshold: number): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  plan.forEach((row, i) =>
    row.forEach((p, j) => {
      if (p < threshold) return
      x.push(SRC[i]?.[0] ?? NaN, TGT[j]?.[0] ?? NaN, NaN)
      y.push(SRC[i]?.[1] ?? NaN, TGT[j]?.[1] ?? NaN, NaN)
    }),
  )
  return { x, y }
}

export function SinkhornSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ logEps: -0.5 })
  const eps = 10 ** values.logEps
  const run = useMemo(() => {
    const states: { f: number[]; g: number[]; error: number }[] = []
    for (const { state } of iterate(sinkhornAlgorithm(A, B, C, eps, { tol: 1e-8 }), { maxSteps: 400 }))
      states.push({ f: Array.from(state.f), g: Array.from(state.g), error: Math.max(state.marginalError, 1e-16) })
    return states
  }, [eps])
  const count = run.length
  const playback = usePlayback(count, { fps: 30 })
  const at = Math.min(Math.max(playback.frame, 0), count - 1)
  const s = run[at]
  const plan = useMemo(() => (s === undefined ? COST.map((r) => r.map(() => 0)) : planOf(s.f, s.g, eps)), [s, eps])
  const largest = Math.max(...plan.flat())
  const segments = useMemo(() => couplings(plan, 0.2 * largest), [plan, largest])
  const transportCost = plan.reduce((acc, row, i) => row.reduce((a, p, j) => a + p * (COST[i]?.[j] ?? 0), acc), 0)
  const errors = useMemo(() => run.map((r) => r.error), [run])
  const index = useMemo(() => run.map((_, i) => i), [run])
  const buildPoints = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'couplings', x: segments.x, y: segments.y, colour: t.muted, width: 1 }]),
          points([
            { name: 'source a', x: SRC.map((p) => p[0] ?? NaN), y: SRC.map((p) => p[1] ?? NaN), colour: t.tab0 },
            { name: 'target b', x: TGT.map((p) => p[0] ?? NaN), y: TGT.map((p) => p[1] ?? NaN), colour: t.tab1 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁' }, y: { label: 'x₂' } },
      ),
    [segments, t],
  )
  const buildPlan = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap([...plan].reverse(), {
            x: [0, N_TARGET - 1],
            y: [0, N_SOURCE - 1],
            smooth: 'cells',
            ramp: 'blues',
            range: [0, Math.max(largest, 1e-12)],
            label: 'P_ij',
            cellText: (v, row, col) => `P[${N_SOURCE - 1 - row}, ${col}] = ${v.toPrecision(3)}`,
          }),
        ],
        {
          figure: fig,
          x: { label: 'target j', limits: [-0.5, N_TARGET - 0.5] },
          y: { label: 'source i', limits: [-0.5, N_SOURCE - 0.5], format: (v: number) => String(N_SOURCE - 1 - v) },
        },
      ),
    [plan, largest],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'column-marginal error', x: index, y: errors, colour: t.tab2 }])], {
        figure: fig,
        x: { label: 'iteration', limits: [0, Math.max(1, count - 1)] },
        y: { label: 'error', scale: 'log' },
        legend: false,
      }),
    [index, errors, count, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sinkhorn plans as ε changes"
      purpose="Entropic transport spreads each source point's mass over nearby targets; as ε shrinks the plan sharpens towards the exact (sparse) optimal plan and Sinkhorn needs more iterations to converge."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · regularisation">
            <NumberField
              label="log₁₀ ε"
              value={values.logEps}
              onChange={(v) => set({ logEps: v })}
              min={-2}
              max={1}
              step={0.1}
            />
          </ControlPanel>
          <ControlPanel title="2 · iteration">
            <Player controller={playback} stamp={(i) => `iteration ${i} of ${count - 1}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'ε', value: eps.toPrecision(3) },
        { label: '⟨C, P⟩', value: transportCost.toFixed(4) },
        { label: 'exact cost (emd)', value: EXACT.cost.toFixed(4) },
        { label: 'converged at', value: count <= 400 ? `iteration ${count - 1}` : '> 400' },
      ]}
      caption="omai-engine's sinkhornAlgorithm (log domain) on 12 and 15 equally weighted points from makeBlobs with squared-distance cost (cdist sqeuclidean); the exact cost is emd's. The plan is read from the dual potentials as P_ij = exp((f_i + g_j − C_ij)/ε). Lines join pairs carrying at least 20% of the largest entry of P. Left: the couplings; middle: the plan P (source rows × target columns); right: the column-marginal error |Pᵀ1 − b|₂ by iteration. Iteration 0 is the unscaled kernel exp(−C/ε); play from there, or drag the line on the error panel."
    >
      <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-[1.6fr_1fr_1fr]">
        <div className="min-w-0">
          <ResponsiveChart aspect={1.3} build={buildPoints} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={1.1} build={buildPlan} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart
            aspect={1.1}
            build={buildError}
            overlay={
              <DraggableLine
                axis="x"
                value={at}
                onChange={(v) => playback.seek(Math.min(count - 1, Math.max(0, Math.round(v))))}
                min={0}
                max={Math.max(0, count - 1)}
                step={1}
                label="iteration"
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}

const N = 200
const LEVELS = Array.from({ length: N }, (_, i) => (i + 0.5) / N)
const U = toFlat(normal(keyFromPath(SEED, 'w1-u'), [N])).sort((a, b) => a - b)
const Z = toFlat(normal(keyFromPath(SEED, 'w1-v'), [N])).sort((a, b) => a - b)

export function Wasserstein1dSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ shift: 1, scale: 1.5 })
  const { shift, scale } = values
  // Sorted standard draws scaled by a positive factor stay sorted: v is the target sample's quantile function.
  const v = useMemo(() => Z.map((z) => shift + scale * z), [shift, scale])
  const w1 = item(wasserstein1d(U, v))
  const w2 = item(wasserstein1d(U, v, { p: 2 }))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              x: LEVELS,
              lower: U.map((u, i) => Math.min(u, v[i] ?? u)),
              upper: U.map((u, i) => Math.max(u, v[i] ?? u)),
              name: '|F⁻¹ − G⁻¹|',
              colour: t.muted,
              opacity: 0.3,
            },
          ]),
          lines([
            { name: 'F⁻¹ of u', x: LEVELS, y: U, colour: t.tab0 },
            { name: 'G⁻¹ of v', x: LEVELS, y: v, colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'quantile level q', limits: [0, 1] }, y: { label: 'value' } },
      ),
    [v, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Wasserstein distance on the line"
      purpose="On the line the optimal plan matches quantiles, so W_p is the L^p distance between quantile functions: W₁ is the shaded area between them."
      controls={
        <ControlPanel title="target sample" columns={2}>
          <NumberField label="shift" value={shift} onChange={(x) => set({ shift: x })} min={-3} max={3} step={0.05} />
          <NumberField label="scale" value={scale} onChange={(x) => set({ scale: x })} min={0.2} max={3} step={0.05} />
        </ControlPanel>
      }
      readouts={[
        { label: 'W₁ (shaded area)', value: w1.toFixed(4) },
        { label: 'W₂', value: w2.toFixed(4) },
        { label: 'W₂ for Gaussians', value: Math.sqrt(shift ** 2 + (scale - 1) ** 2).toFixed(4) },
      ]}
      caption="omai-engine's wasserstein1d on two samples of 200 normal draws (random.normal, seeded); the Gaussian formula W₂² = (μ₁ − μ₂)² + (σ₁ − σ₂)² is the population value. The shaded band between the two quantile functions has area W₁."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
