import { useCallback, useEffect, useMemo, useState } from 'react'
import { curve } from 'omai-engine/datasets'
import { relevanceVectorMachine, type RvmState } from 'omai-engine/gp'
import { maternKernel, rbfKernel, type Kernel } from 'omai-engine/kernels'
import { keyFromPath } from 'omai-engine/random'
import { tensor, toFlat, type TensorLike } from 'omai-engine/tensor'
import { band as bandLayer, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  ControlPanel,
  DraggableLine,
  Equation,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { f3 } from './incremental'

const KERNELS = {
  rbf: { label: 'RBF', make: (l: number): Kernel => rbfKernel({ lengthScale: l }) },
  matern52: { label: 'Matérn 5/2', make: (l: number): Kernel => maternKernel({ nu: 2.5, lengthScale: l }) },
  matern32: { label: 'Matérn 3/2', make: (l: number): Kernel => maternKernel({ nu: 1.5, lengthScale: l }) },
  matern12: { label: 'Matérn 1/2 (Laplacian)', make: (l: number): Kernel => maternKernel({ nu: 0.5, lengthScale: l }) },
} as const
type KernelKey = keyof typeof KERNELS
const KERNEL_OPTIONS = (Object.keys(KERNELS) as KernelKey[]).map((k) => ({ value: k, label: KERNELS[k].label }))
const sinc = (x: number) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x))
const DATASETS = {
  sinc: { label: 'sinc', fn: sinc, range: [-3, 3] as [number, number], design: 'sorted' as const },
  gapped: { label: 'gapped sine', fn: Math.sin, range: [0, 6.5] as [number, number], design: 'gapped' as const },
}
type DatasetKey = keyof typeof DATASETS
const DATASET_OPTIONS = (Object.keys(DATASETS) as DatasetKey[]).map((k) => ({ value: k, label: DATASETS[k].label }))
const MAX_STEPS = 400
/** log₁₀ α is drawn on [LOG_LO, LOG_HI]; a pruned (infinite) α reaches the top. */
const LOG_LO = -3
const LOG_HI = 9
const GRID = 241

/** The last value that was not undefined (a finished run stays while a new one computes). */
function useLast<T>(value: T | undefined): T | undefined {
  const [last, setLast] = useState(value)
  if (value !== undefined && value !== last) setLast(value)
  return value ?? last
}

const clampLog = (a: number) => (a === Infinity ? LOG_HI : Math.max(LOG_LO, Math.min(LOG_HI, Math.log10(a))))
const kept = (st: RvmState) => Array.from(st.keep).flatMap((v, j) => (v === 1 ? [j] : []))
/** Each basis function's precision, infinite once pruned. */
const alphaOf = (st: RvmState) => Array.from(st.lambda, (v, j) => (st.keep[j] === 1 ? v : Infinity))

export function RvmShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams({
    dataset: 'sinc' as DatasetKey,
    n: 100,
    noise: 0.1,
    seed: 1,
    kernel: 'rbf' as KernelKey,
    width: 0.6,
    threshold: 1e3,
  })
  const { n, noise, seed, width, threshold } = v
  const datasetKey = v.dataset
  const kernelKey = v.kernel
  const spec = DATASETS[datasetKey]

  const data = useMemo(() => {
    const d = curve(keyFromPath(0, 'lab/rvm', seed), {
      fn: (x) => tensor(Array.from(toFlat(x), spec.fn)),
      range: spec.range,
      design: spec.design,
      n,
      noise,
    }).data
    return { x: d.x, y: d.y, xs: Array.from(toFlat(d.x)), ys: Array.from(toFlat(d.y)) }
  }, [n, noise, seed, spec])
  const { xs, ys } = data
  const gridX = useMemo(
    () => Array.from({ length: GRID }, (_, i) => spec.range[0] + ((spec.range[1] - spec.range[0]) * i) / (GRID - 1)),
    [spec],
  )
  const truth = useMemo(() => gridX.map(spec.fn), [gridX, spec])
  const kernel = useMemo(() => KERNELS[kernelKey].make(width), [kernelKey, width])
  // The centred basis (as the RVM centres it for its intercept) and centred targets, for the probe's s and q.
  const basis = useMemo(() => {
    const K = Array.from(toFlat(kernel.k(data.x)))
    const m = xs.length
    const colMean = Array.from({ length: m }, (_, j) => xs.reduce((s, _, i) => s + K[i * m + j], 0) / m)
    const yMean = ys.reduce((a, b) => a + b, 0) / m
    return { m, phi: K.map((k, idx) => k - colMean[idx % m]), target: ys.map((y) => y - yMean) }
  }, [kernel, data, xs, ys])

  // ── The fit: every state from step 0, advanced a few steps per frame ──
  const job = useJob<{ key: string; states: RvmState[]; session: ReturnType<typeof startSession> }>({
    stages: [
      {
        name: 'fit',
        run: function* () {
          const session = startSession(kernel, threshold, data)
          const states: RvmState[] = [session.stateAt(0)]
          while (true) {
            const slice = session.advance({ steps: 5 })
            for (let k = states.length; k <= slice.t; k++) states.push(session.stateAt(k))
            if (slice.status !== undefined || slice.t >= MAX_STEPS) break
            yield slice.t / MAX_STEPS
          }
          return { key: JSON.stringify([datasetKey, n, noise, seed, kernelKey, width, threshold]), states, session }
        },
      },
    ],
    inputs: [kernel, threshold, data],
  })
  const runKey = JSON.stringify([datasetKey, n, noise, seed, kernelKey, width, threshold])
  const last = useLast(job.result)
  // A run for other settings (still on its way) is not drawn over this problem's data.
  const run = last?.key === runKey ? last : undefined
  const states = run?.states ?? []
  const playback = usePlayback(Math.max(1, states.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const pos = Math.min(playback.frame, Math.max(0, states.length - 1))
  const s = states[pos] ?? null

  // ── The model at the shown step: predictive band (noise included) ──
  const view = useMemo(() => {
    if (!run || !s) return null
    const f = run.session.fittedAt(pos)
    const p = f.predictWithStd(gridX.map((x) => [x]))
    const mean = Array.from(toFlat(p.mean))
    const sd = Array.from(toFlat(p.std))
    return {
      mean,
      upper: mean.map((m, i) => m + 2 * sd[i]),
      lower: mean.map((m, i) => m - 2 * sd[i]),
      covariance: f.params.covariance,
      relevant: f.params.relevant,
      beta: f.params.noise,
    }
  }, [run, s, pos, gridX])

  // ── The probe: a draggable x that picks the nearest candidate basis function ──
  const [probeAt, setProbeAt] = useState<{ key: DatasetKey; x: number } | null>(null)
  const probeX = probeAt?.key === datasetKey ? probeAt.x : (spec.range[0] + spec.range[1]) / 2
  const onProbe = (x: number) => setProbeAt({ key: datasetKey, x })
  const probeRow = useMemo(
    () => xs.reduce((b, x, i) => (Math.abs(x - probeX) < Math.abs(xs[b] - probeX) ? i : b), 0),
    [xs, probeX],
  )
  const probe = useMemo(() => {
    if (!s || !view) return null
    // Sparsity and quality factors of basis i against the current model (Tipping and Faul 2003):
    // S = β φᵀφ − β² φᵀΦΣΦᵀφ, Q = β φᵀt − β² φᵀΦΣΦᵀt, and s, q with φ's own contribution taken out.
    const { m, phi, target } = basis
    const i = probeRow
    const col = (j: number) => Array.from({ length: m }, (_, r) => phi[r * m + j])
    const p = col(i)
    const dot = (a: readonly number[], b: readonly number[]) => a.reduce((acc, x, r) => acc + x * b[r], 0)
    const B = view.beta
    const pTk = view.relevant.map((j) => dot(col(j), p))
    const tTk = view.relevant.map((j) => dot(col(j), target))
    const quad = (a: number[], b: number[]) =>
      a.reduce((acc, x, u) => acc + x * b.reduce((bb, y, w) => bb + (view.covariance[u]?.[w] ?? 0) * y, 0), 0)
    const S = B * dot(p, p) - B * B * quad(pTk, pTk)
    const Q = B * dot(p, target) - B * B * quad(pTk, tTk)
    const a = alphaOf(s)[i]
    const sI = a === Infinity ? S : (a * S) / (a - S)
    const qI = a === Infinity ? Q : (a * Q) / (a - S)
    const theta = qI * qI - sI
    return { i, alpha: a, s: sI, q: qI, theta, best: theta > 0 ? (sI * sI) / theta : Infinity }
  }, [s, view, basis, probeRow])

  // ── Marks ──
  const marks = useMemo(() => {
    if (!s) return null
    const rv = kept(s)
    const prev = pos > 0 ? states[pos - 1] : null
    const pruned = prev ? kept(prev).filter((j) => s.keep[j] === 0) : []
    const alpha = alphaOf(s)
    const stems = (ids: number[], lo: (j: number) => number, hi: (j: number) => number) => {
      const x: number[] = []
      const y: number[] = []
      for (const j of ids) (x.push(xs[j], xs[j], Number.NaN), y.push(lo(j), hi(j), Number.NaN))
      return { x, y }
    }
    const all = xs.map((_, j) => j)
    return {
      rings: { x: rv.map((j) => xs[j]), y: rv.map((j) => ys[j]) },
      pruned: { x: pruned.map((j) => xs[j]), y: pruned.map((j) => ys[j]), count: pruned.length },
      active: stems(
        all.filter((j) => alpha[j] !== Infinity),
        () => LOG_LO,
        (j) => clampLog(alpha[j]),
      ),
      inactive: stems(
        all.filter((j) => alpha[j] === Infinity),
        () => LOG_HI - 0.8,
        () => LOG_HI,
      ),
    }
  }, [s, pos, states, xs, ys])
  const series = useMemo(
    () => ({
      x: states.map((_, k) => k),
      // Step 0 is the start, before any evidence is computed.
      logEvidence: states.map((st) => (Number.isFinite(st.logEvidence) ? st.logEvidence : Number.NaN)),
      count: states.map((st) => kept(st).length),
    }),
    [states],
  )
  const action = !s
    ? '…'
    : pos === 0
      ? 'start'
      : s.converged && pos === states.length - 1
        ? 'converged'
        : 'all re-estimated'
  const stepLimits = useMemo((): [number, number] => [0, Math.max(1, states.length - 1)], [states])

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(view
            ? [
                bandLayer([
                  {
                    name: 'predictive ± 2 sd',
                    x: gridX,
                    lower: view.lower,
                    upper: view.upper,
                    colour: slot(t, 0),
                    opacity: 0.2,
                  },
                ]),
              ]
            : []),
          points([{ name: 'data', x: xs, y: ys, colour: t.muted, size: 4, opacity: 0.6 }]),
          lines([
            { name: 'truth', x: gridX, y: truth, colour: t.fg, dash: 'dashed', width: 1.5 },
            ...(view ? [{ name: 'predictive mean', x: gridX, y: view.mean, colour: slot(t, 0) }] : []),
          ]),
          ...(marks && marks.rings.x.length
            ? [points([{ name: 'relevance vectors', ...marks.rings, colour: t.fg, symbol: 'emptyCircle', size: 13 }])]
            : []),
          ...(marks && marks.pruned.x.length
            ? [points([{ name: 'pruned this step', ...marks.pruned, colour: slot(t, 3), symbol: 'cross', size: 9 }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: spec.range },
          y: { label: 'y', limits: datasetKey === 'sinc' ? [-0.8, 1.6] : [-2, 2] },
        },
      ),
    [t, view, gridX, xs, ys, truth, marks, spec, datasetKey],
  )
  const buildEvidence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'log evidence', x: series.x, y: series.logEvidence, colour: slot(t, 0) }]),
          points([{ name: 'shown', x: [pos], y: [series.logEvidence[pos] ?? Number.NaN], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, legend: false, x: { label: 'step', limits: stepLimits }, y: { label: 'log p(y | α, β)' } },
      ),
    [t, series, pos, stepLimits],
  )
  const buildCount = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'relevance vectors', x: series.x, y: series.count, colour: slot(t, 2) }]),
          points([{ name: 'shown', x: [pos], y: [series.count[pos] ?? Number.NaN], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step', limits: stepLimits },
          y: { label: 'RVs', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [t, series, pos, stepLimits],
  )
  const buildAlpha = useCallback(
    (fig: Figure) =>
      cartesian(
        marks
          ? [
              lines([
                ...(marks.inactive.x.length
                  ? [{ name: 'out (α = ∞)', ...marks.inactive, colour: t.muted, width: 3 }]
                  : []),
                ...(marks.active.x.length
                  ? [{ name: 'in the model', ...marks.active, colour: slot(t, 0), width: 3 }]
                  : []),
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'x', limits: spec.range },
          y: { label: 'log₁₀ αᵢ (top: ∞)', limits: [LOG_LO, LOG_HI] },
        },
      ),
    [t, marks, spec],
  )
  const probeLine = (label?: string) => (
    <DraggableLine
      axis="x"
      value={probeX}
      min={spec.range[0]}
      max={spec.range[1]}
      onChange={onProbe}
      {...(label === undefined ? {} : { label })}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Relevance vector machine, basis by basis"
      purpose="The RVM puts a kernel basis function on every training input and gives each weight its own prior precision αᵢ; maximising the evidence sends most αᵢ to infinity, pruning their basis functions and leaving a sparse model."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <Select label="data" value={datasetKey} options={DATASET_OPTIONS} onChange={(x) => set({ dataset: x })} />
            <NumberField label="n" value={n} onChange={(x) => set({ n: x })} min={10} max={250} step={1} integer />
            <NumberField
              label="noise sd"
              value={noise}
              onChange={(x) => set({ noise: x })}
              min={0.01}
              max={0.5}
              step={0.01}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={1}
              max={999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · basis and fit" columns={3}>
            <Select label="kernel" value={kernelKey} options={KERNEL_OPTIONS} onChange={(x) => set({ kernel: x })} />
            <NumberField
              label="width ℓ"
              value={width}
              onChange={(x) => set({ width: x })}
              min={0.05}
              max={3}
              step={0.01}
            />
            <NumberField
              label="prune above α"
              value={threshold}
              onChange={(x) => set({ threshold: x })}
              min={10}
              max={1e12}
              log
              ladder={[1e3, 1e4, 1e9]}
            />
          </ControlPanel>
          <ControlPanel title="3 · play">
            <Player
              controller={playback}
              stamp={(p) => {
                const st = states[p]
                if (!st) return `step ${p}`
                return `step ${p}: ${kept(st).length} relevance vectors`
              }}
            />
          </ControlPanel>
        </div>
      }
      caption={`${n} noisy observations of ${datasetKey === 'sinc' ? 'sinc x = sin(πx)/(πx), the classic RVM test (Tipping, 2001)' : 'sin x with a gap in the inputs'} (omai-engine’s curve). The RVM (omai-engine’s relevanceVectorMachine, MacKay's re-estimation as in scikit-learn's ARDRegression, on centred basis columns with an intercept) has one ${KERNELS[kernelKey].label} basis function of width ℓ on each training input, a precision αᵢ per weight and a noise precision β. Every step updates all the αᵢ and β at once and prunes the basis functions whose αᵢ passes the threshold (Tipping used 10⁹; these updates slow down near 10⁴, so the default prunes at 10³). Top: the predictive mean ± 2 sd (blue; the band includes the noise 1/β), the truth (ink, dashed), the relevance vectors ringed, and the basis functions pruned at this step crossed. Bottom: the log evidence and the number of relevance vectors per step, and log₁₀ αᵢ for every candidate (the short marks along the top are infinite: pruned). Far from the relevance vectors the predictive sd shrinks to the noise level, the RVM's known overconfidence. Drag the probe (the vertical line) to pick a candidate: the equation shows its sparsity and quality factors sᵢ and qᵢ at this step, and it belongs in the model exactly when qᵢ² > sᵢ.`}
    >
      <div className="flex flex-col gap-3">
        <Equation>
          {tex`\mathcal L(\alpha_i) = \tfrac12\Big[\ln\alpha_i - \ln(\alpha_i + s_i) + \frac{q_i^2}{\alpha_i + s_i}\Big] + \text{const}, \quad s_i = ${live(probe?.s ?? Number.NaN, { digits: 3 })}, \; q_i = ${live(probe?.q ?? Number.NaN, { digits: 3 })}, \; q_i^2 - s_i = ${live(probe?.theta ?? Number.NaN, { digits: 3, strong: true })} \;\Rightarrow\; \alpha_i^\star = ${probe && probe.theta > 0 ? live(probe.best, { digits: 3 }) : '\\infty'}`}
        </Equation>
        <div className={job.phase === 'running' && !run ? 'opacity-50' : ''}>
          <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={buildFit} overlay={probeLine('probe')} />
        </div>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-[1.2fr_1fr]">
          <div className="flex flex-col gap-1">
            <ResponsiveChart aspect={380 / 120} narrowAspect={2} build={buildEvidence} />
            <ResponsiveChart aspect={380 / 120} narrowAspect={2} build={buildCount} />
          </div>
          <ResponsiveChart aspect={320 / 220} build={buildAlpha} overlay={probeLine()} />
        </div>
        <div className="flex flex-wrap gap-x-8 gap-y-2">
          <div className="flex flex-col gap-1">
            <div className="text-xs font-medium text-muted-foreground">at this step</div>
            <Readouts
              items={[
                { label: 'relevance vectors', value: s ? String(kept(s).length) : '…' },
                { label: 'log p(y | α, β)', value: f3(series.logEvidence[pos] ?? Number.NaN) },
                { label: 'β', value: f3(s?.noise ?? Number.NaN) },
                { label: 'σ = 1/√β', value: f3(s ? 1 / Math.sqrt(s.noise) : Number.NaN) },
                {
                  label: 'action',
                  value: action + (marks && marks.pruned.count ? `, ${marks.pruned.count} pruned` : ''),
                },
                ...(job.phase === 'running'
                  ? [{ label: 'fit', value: `computing… ${Math.round(100 * job.progress)}%` }]
                  : []),
                ...(job.phase === 'error' ? [{ label: 'fit', value: `failed: ${String(job.error)}` }] : []),
              ]}
            />
          </div>
          <div className="flex flex-col gap-1">
            <div className="text-xs font-medium text-muted-foreground">at the probe</div>
            <Readouts
              items={[
                { label: 'basis', value: probe ? `φ${probe.i} at x = ${f3(xs[probeRow])}` : '…' },
                { label: 'αᵢ', value: probe ? (probe.alpha === Infinity ? '∞ (out)' : f3(probe.alpha)) : '…' },
                {
                  label: 'q² − s',
                  value: probe ? `${f3(probe.theta)} (${probe.theta > 0 ? 'belongs' : 'pruned'})` : '…',
                },
              ]}
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}

/** A live session of the RVM on the data, threshold and kernel (up to MAX_STEPS re-estimation steps). */
function startSession(kernel: Kernel, threshold: number, data: { x: TensorLike; y: TensorLike }) {
  return relevanceVectorMachine
    .with({ kernel, threshold, maxIter: MAX_STEPS, tol: 0 })
    .session({ x: data.x, y: data.y }, { mode: 'live', steps: MAX_STEPS })
}
