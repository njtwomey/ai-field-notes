/**
 * "Quantisation: bits against error": omai-engine's quantisers (`quantParams`, `quantise`, `dequantise`,
 * `quantisationError`) on a weight matrix (the levels over the histogram, the error against bits for each scheme), a
 * small MLP trained in the worker and quantised by round-to-nearest, GPTQ and AWQ (`quantise-run.ts`), and the serving
 * memory and decoding speed that fewer bits buy (a roofline estimate, `roofline` below).
 */
import { useCallback, useMemo } from 'react'
import { bars, cartesian, histogram, lines, referenceLines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dequantise, quantisationError, quantise, quantParams } from 'omai-engine/nn'
import { foldIn, keyFromPath, normal, studentT, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import {
  QUANTISATION_METHODS,
  STUDY_DATA,
  type QuantisationMethod,
  type QuantStudyInput,
  type QuantStudyRun,
  type StudyData,
} from './quantise-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'
const BITS = [2, 3, 4, 5, 6, 7, 8]

type WeightKind = 'gaussian' | 'heavy' | 'rows'
const WEIGHT_KINDS: readonly { value: WeightKind; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'heavy', label: 'heavy-tailed (Student t₃)' },
  { value: 'rows', label: 'rows on different scales' },
]

/** A weight matrix of 16 output rows × 64 inputs: Gaussian or Student-t entries, rows scaled by log-uniform factors. */
function weightMatrix(kind: WeightKind, seed: number): number[][] {
  const key = keyFromPath(seed, 'lab-quantise-weights')
  const z = toFlat(kind === 'heavy' ? studentT(foldIn(key, 1), [16, 64], 3) : normal(foldIn(key, 0), [16, 64]))
  const scale = toFlat(uniform(foldIn(key, 2), [16], { low: -1.2, high: 1.2 })).map((v) => 10 ** v)
  return Array.from({ length: 16 }, (_, r) =>
    Array.from({ length: 64 }, (_, j) => 0.1 * (z[r * 64 + j] ?? 0) * (kind === 'rows' ? (scale[r] ?? 1) : 1)),
  )
}

const VARIANTS = [
  { key: 'tensor', label: 'per tensor, nearest', axis: undefined, rounding: 'nearest' },
  { key: 'channel', label: 'per channel, nearest', axis: 0, rounding: 'nearest' },
  { key: 'stochastic', label: 'per tensor, stochastic', axis: undefined, rounding: 'stochastic' },
] as const

export function BitsErrorSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    kind: 'rows' as WeightKind,
    seed: 0,
    bits: 4,
    scheme: 'symmetric' as 'symmetric' | 'affine',
    granularity: 'tensor' as 'tensor' | 'channel',
  })
  const { kind, seed, bits, scheme, granularity } = values
  const W = useMemo(() => weightMatrix(kind, seed), [kind, seed])
  const w = useMemo(() => W.flat(), [W])
  const symmetric = scheme === 'symmetric'
  const params = useMemo(
    () => quantParams(W, { bits, symmetric, ...(granularity === 'channel' ? { axis: 0 } : {}) }),
    [W, bits, symmetric, granularity],
  )
  const err = useMemo(() => quantisationError(W, dequantise(quantise(W, params), params), { qp: params }), [W, params])
  const curves = useMemo(
    () =>
      VARIANTS.map((v) =>
        BITS.map((b) => {
          const qp = quantParams(W, { bits: b, symmetric, ...(v.axis === undefined ? {} : { axis: v.axis }) })
          const codes =
            v.rounding === 'stochastic'
              ? quantise(W, qp, { rounding: 'stochastic', key: keyFromPath(0, 'lab-quantise-sr', b) })
              : quantise(W, qp)
          return quantisationError(W, dequantise(codes, qp)).sqnr
        }),
      ),
    [W, symmetric],
  )
  const span = Math.max(...w.map(Math.abs)) * 1.05
  // The levels s(q − z) of the first row's quantiser (all rows' when per tensor), drawn up to 64 of them.
  const levels = useMemo(() => {
    const s = params.scale[0] ?? 1
    const z = params.zeroPoint[0] ?? 0
    const n = params.qmax - params.qmin + 1
    if (n > 64) return []
    return Array.from({ length: n }, (_, k) => s * (params.qmin + k - z))
  }, [params])

  const buildWeights = useCallback(
    (fig: Figure) => {
      const range: [number, number] = [-span, span]
      const layers: Layer[] = [
        histogram(w, { bins: 80, range, name: 'all weights', colour: tab(t, 0), opacity: 0.6 }),
        histogram(W[0] ?? [], { bins: 80, range, name: 'row 0', colour: tab(t, 1), opacity: 0.8 }),
      ]
      if (levels.length > 0) layers.push(referenceLines({ x: levels }, { colour: t.muted, dash: 'dashed' }))
      return cartesian(layers, {
        figure: fig,
        title: 'weights and quantisation levels',
        x: { label: 'weight value', limits: range },
        y: { label: 'count' },
      })
    },
    [w, W, span, levels, t],
  )
  const buildBits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            VARIANTS.map((v, j) => ({ name: v.label, x: BITS, y: curves[j] ?? [], colour: tab(t, j), markers: true })),
          ),
          referenceLines({ x: [bits] }, { colour: t.fg, dash: 'solid' }),
        ],
        {
          figure: fig,
          title: 'error against bits',
          x: { label: 'bits b', limits: [1.5, 8.5] },
          y: { label: 'SQNR (dB)' },
        },
      ),
    [curves, bits, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quantisation: bits against error"
      purpose="A b-bit quantiser rounds each weight to one of 2ᵇ evenly spaced levels set by a scale and zero point. Every extra bit halves the step and adds about 6 dB of signal-to-noise; a scale per output row fits rows of different size far better than one scale for the tensor."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · weights" columns={2}>
            <Select
              label="weights W (16 × 64)"
              value={kind}
              options={WEIGHT_KINDS}
              onChange={(v) => set({ kind: v })}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · quantiser" columns={3}>
            <NumberField
              label="bits b"
              value={bits}
              onChange={(v) => set({ bits: v })}
              min={1}
              max={8}
              step={1}
              integer
            />
            <Select
              label="scheme"
              value={scheme}
              options={[
                { value: 'symmetric', label: 'symmetric' },
                { value: 'affine', label: 'affine' },
              ]}
              onChange={(v) => set({ scheme: v })}
            />
            <Select
              label="scale per"
              value={granularity}
              options={[
                { value: 'tensor', label: 'per tensor' },
                { value: 'channel', label: 'per output row' },
              ]}
              onChange={(v) => set({ granularity: v })}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'levels 2ᵇ', value: String(2 ** bits) },
        { label: 'scale s (row 0)', value: fmt(params.scale[0]) },
        { label: 'zero point z (row 0)', value: String(params.zeroPoint[0] ?? 0) },
        { label: 'MSE', value: fmt(err.mse) },
        { label: 'SQNR', value: `${fmt(err.sqnr)} dB` },
        { label: 'clipped', value: `${fmt(100 * (err.clipped ?? 0))}%` },
      ]}
      caption="Left: the histogram of all weights (first colour) and of the first output row (second colour), with the quantiser's levels for that row as dashed vertical lines (drawn up to 6 bits). With one scale for the tensor, a row of small weights falls between a few levels near zero; with a scale per row each row uses the whole grid. Affine quantisers shift the grid by a zero point so it covers [min, max]; symmetric ones centre it on zero. Right: the signal-to-quantisation-noise ratio against bits for round-to-nearest per tensor and per row and for stochastic rounding (unbiased, but noisier), the chosen b marked. Change the weight distribution: heavy tails stretch the range so most weights get few levels."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.4} build={buildWeights} />
        <ResponsiveChart aspect={1.4} build={buildBits} />
      </div>
    </FigureFrame>
  )
}

// ── A trained MLP ────────────────────────────────────────────────────────────────────────────────────────────────────

const LABELS: Record<QuantisationMethod, string> = {
  'per-tensor': 'round to nearest, per tensor',
  'per-channel': 'round to nearest, per channel',
  gptq: 'GPTQ (per channel)',
  awq: 'AWQ (per channel)',
}
const DATA_OPTIONS = (Object.keys(STUDY_DATA) as StudyData[]).map((value) => ({ value, label: STUDY_DATA[value] }))
const createWorker = () => new Worker(new URL('./quantise.worker.ts', import.meta.url), { type: 'module' })

export function TrainedMlpSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    data: 'spirals' as StudyData,
    width: 24,
    depth: 2,
    steps: 1500,
    stepSize: 0.01,
    seed: 0,
  })
  const settings: QuantStudyInput = { ...values, bits: BITS }
  const trained = useWorkerRun<QuantStudyInput, QuantStudyRun>(settings, (s) => s, createWorker)
  const r = trained.shown?.result ?? null
  const results = useMemo(() => r?.results ?? [], [r])
  const title = !r ? (trained.running ? 'training…' : 'press Train') : undefined

  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [lines([{ name: 'loss', x: r.step, y: r.loss.map((v) => Math.max(1e-6, v)), colour: tab(t, 0) }])]
          : [lines([{ x: [0, values.steps], y: [1, 1], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          title: title ?? 'training',
          legend: false,
          x: { label: 'Adam step' },
          y: { label: 'training loss', scale: 'log' },
        },
      ),
    [r, title, values.steps, t],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (r) {
        layers.push(
          lines(
            QUANTISATION_METHODS.map((m, j) => ({
              name: LABELS[m],
              x: results.map((x) => x.bits),
              y: results.map((x) => x.accuracy[m]),
              colour: tab(t, j),
              markers: true,
            })),
          ),
        )
        if (Number.isFinite(r.accuracy))
          layers.push(
            referenceLines({ y: [{ value: r.accuracy, label: 'float' }] }, { colour: t.muted, dash: 'dashed' }),
          )
      } else layers.push(lines([{ x: [2, 8], y: [0.5, 0.5], colour: t.grid, width: 0.5 }]))
      return cartesian(layers, {
        figure: fig,
        title: title ?? 'accuracy after quantisation',
        x: { label: 'bits b', limits: [1.5, 8.5] },
        y: { label: 'training accuracy', limits: [0.4, 1.02] },
      })
    },
    [r, results, title, t],
  )
  const total = values.steps + BITS.length
  const status = trained.running
    ? `${Math.round(trained.progress * total)} / ${total} (steps, then bit widths)`
    : r
      ? `trained and quantised at ${BITS.length} bit widths`
      : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quantising a trained network"
      purpose="The same trained MLP with its weights rounded to b bits: one scale for each weight matrix loses accuracy first, a scale per output unit holds out longer; GPTQ feeds each column's rounding error into the columns not yet rounded, and AWQ scales up the input channels that meet large activations before rounding."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={1}>
            <Select label="data" value={values.data} options={DATA_OPTIONS} onChange={(v) => set({ data: v })} />
          </ControlPanel>
          <ControlPanel title="2 · network and training" columns={5}>
            <NumberField
              label="hidden units"
              value={values.width}
              onChange={(v) => set({ width: v })}
              min={2}
              max={64}
              step={1}
              integer
              ladder={[8, 16, 24, 32]}
            />
            <NumberField
              label="hidden layers"
              value={values.depth}
              onChange={(v) => set({ depth: v })}
              min={1}
              max={4}
              step={1}
              integer
              ladder={[1, 2, 3]}
            />
            <NumberField
              label="Adam steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={10000}
              step={1}
              integer
              ladder={[500, 1500, 3000]}
            />
            <NumberField
              label="Adam η"
              value={values.stepSize}
              onChange={(v) => set({ stepSize: v })}
              min={1e-4}
              max={0.3}
              step={1e-4}
              log
              ladder={[0.003, 0.01, 0.03]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <TrainBar run={trained} status={status} />
        </div>
      }
      readouts={[
        { label: 'float accuracy', value: r && Number.isFinite(r.accuracy) ? `${Math.round(100 * r.accuracy)}%` : '—' },
        { label: 'weights', value: r ? String(r.weights) : '—' },
        ...results
          .filter((x) => x.bits === 4 || x.bits === 3)
          .flatMap((x) =>
            QUANTISATION_METHODS.map((m) => ({
              label: `${x.bits} bits: ${LABELS[m]}`,
              value: `${Math.round(100 * x.accuracy[m])}% (${fmt(x.sqnr[m])} dB)`,
            })),
          ),
      ]}
      caption="Press Train: the page's worker (quantise-run.ts, composed from omai-engine) trains a ReLU MLP on the chosen two-class set by full-batch Adam, then quantises every weight matrix (biases stay in floating point) at 2 to 8 bits with symmetric quantisers and reports the training accuracy of the quantised network. GPTQ (omai gptq) quantises each layer column by column using the Hessian 2XᵀX/n of that layer's inputs in the floating-point network. AWQ (omai awq) multiplies input channel j by s_j = (mean |X_j|)^α before rounding and divides it back out after, with α searched on a grid in [0, 1] for the smallest layer output error (α = 0 is round-to-nearest per channel). The dashed line is the floating-point accuracy. The weight SQNR of GPTQ and AWQ levels off near 25 dB: weights on inputs that are zero on every training point (ReLU units that never fire) do not change the outputs, so GPTQ moves rounding error into them and AWQ gives them a scale near zero. Harder sets (two spirals) need more of the network's precision; few bits break them first."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.4} build={buildLoss} />
        <ResponsiveChart aspect={1.4} build={buildAccuracy} />
      </div>
    </FigureFrame>
  )
}

// ── Serving cost ─────────────────────────────────────────────────────────────────────────────────────────────────────

const SERVE_BITS = [16, 8, 6, 4, 3, 2]

interface ModelShape {
  readonly parameters: number
  readonly layers: number
  readonly kvHeads: number
  readonly headDim: number
}
interface ServingSetup {
  readonly weightBits: number
  readonly kvBits: number
  readonly batch: number
  readonly context: number
}
interface Device {
  readonly memoryGb: number
  readonly bandwidthGbs: number
  readonly tflops: number
}

/**
 * A roofline estimate of decoding (figure-specific; omai-engine has no serving-cost model): the bytes of the weights
 * and of the key–value cache, whether they fit, and the tokens per second of one decoding step, the slower of reading
 * every byte once at the device's bandwidth and doing 2N FLOPs per token, with the batch where the two meet.
 */
function roofline(shape: ModelShape, setup: ServingSetup, device: Device) {
  const weights = (shape.parameters * setup.weightBits) / 8
  const kvPerSequence = (2 * shape.layers * shape.kvHeads * shape.headDim * setup.context * setup.kvBits) / 8
  const kvCache = kvPerSequence * setup.batch
  const bandwidth = device.bandwidthGbs * 1e9
  const flops = device.tflops * 1e12
  const memoryTime = (weights + kvCache) / bandwidth
  const computeTime = (2 * shape.parameters * setup.batch) / flops
  const perToken = (2 * shape.parameters) / flops - kvPerSequence / bandwidth
  return {
    weights,
    kvCache,
    fits: weights + kvCache <= device.memoryGb * 1e9,
    tokensPerSecond: setup.batch / Math.max(memoryTime, computeTime),
    bound: computeTime > memoryTime ? 'compute' : 'memory',
    ridgeBatch: perToken > 0 ? weights / bandwidth / perToken : Number.POSITIVE_INFINITY,
  }
}

export function ServingCostSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    billions: 7,
    layers: 32,
    kvHeads: 8,
    headDim: 128,
    context: 4096,
    batch: 1,
    kvBits: 16,
    memoryGb: 24,
    bandwidthGbs: 1000,
    tflops: 150,
  })
  const shape: ModelShape = {
    parameters: values.billions * 1e9,
    layers: values.layers,
    kvHeads: values.kvHeads,
    headDim: values.headDim,
  }
  const device: Device = { memoryGb: values.memoryGb, bandwidthGbs: values.bandwidthGbs, tflops: values.tflops }
  const rows = SERVE_BITS.map((b) => ({
    bits: b,
    cost: roofline(
      shape,
      { weightBits: b, kvBits: values.kvBits, batch: values.batch, context: values.context },
      device,
    ),
  }))
  const at4 = rows[3]?.cost
  const categories = SERVE_BITS.map(String)
  const buildMemory = (fig: Figure) => {
    const top = Math.max(device.memoryGb, ...rows.map((r) => Math.max(r.cost.weights, r.cost.kvCache) / 1e9)) * 1.1
    return cartesian(
      [
        bars(categories, [
          { name: 'weights', values: rows.map((r) => r.cost.weights / 1e9), colour: tab(t, 0) },
          { name: 'KV cache', values: rows.map((r) => r.cost.kvCache / 1e9), colour: tab(t, 1) },
        ]),
        referenceLines(
          { y: [{ value: device.memoryGb, label: 'device memory' }] },
          { colour: t.muted, dash: 'dashed' },
        ),
      ],
      { figure: fig, title: 'memory', x: { label: 'weight bits' }, y: { label: 'memory (GB)', limits: [0, top] } },
    )
  }
  const buildSpeed = (fig: Figure) =>
    cartesian(
      [
        bars(
          categories,
          [
            {
              name: 'memory-bound',
              values: rows.map((r) => (r.cost.bound === 'memory' ? r.cost.tokensPerSecond : 0)),
              colour: tab(t, 2),
            },
            {
              name: 'compute-bound',
              values: rows.map((r) => (r.cost.bound === 'compute' ? r.cost.tokensPerSecond : 0)),
              colour: t.fg,
            },
          ],
          { stacked: true },
        ),
      ],
      { figure: fig, title: 'decoding speed', x: { label: 'weight bits' }, y: { label: 'tokens / s (roofline)' } },
    )
  const field = (
    label: string,
    key: keyof typeof values,
    ladder: number[],
    integer: boolean,
    min: number,
    max: number,
  ) => (
    <NumberField
      label={label}
      value={values[key]}
      onChange={(v) => set({ [key]: v })}
      min={min}
      max={max}
      step={integer ? 1 : 0.1}
      integer={integer}
      ladder={ladder}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What fewer bits buy at serving time"
      purpose="Generating a token reads every weight once, so at small batch a decoder is limited by memory bandwidth: halving the bits per weight halves the bytes read and roughly doubles the tokens per second, until the arithmetic becomes the limit."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · model" columns={4}>
            {field('parameters (billions)', 'billions', [1, 7, 13, 70], false, 0.1, 1000)}
            {field('layers', 'layers', [24, 32, 80], true, 1, 200)}
            {field('KV heads', 'kvHeads', [8, 32], true, 1, 128)}
            {field('head size', 'headDim', [64, 128], true, 1, 512)}
          </ControlPanel>
          <ControlPanel title="2 · serving" columns={3}>
            {field('context (tokens)', 'context', [2048, 8192, 32768], true, 1, 1_000_000)}
            {field('batch', 'batch', [1, 8, 64], true, 1, 4096)}
            <Select
              label="KV-cache bits"
              value={values.kvBits}
              options={[16, 8, 4].map((v) => ({ value: v, label: String(v) }))}
              onChange={(v) => set({ kvBits: v })}
            />
          </ControlPanel>
          <ControlPanel title="3 · device" columns={3}>
            {field('memory (GB)', 'memoryGb', [16, 24, 80], false, 1, 10000)}
            {field('bandwidth (GB/s)', 'bandwidthGbs', [400, 1000, 3350], false, 1, 100000)}
            {field('TFLOP/s', 'tflops', [80, 150, 990], false, 1, 100000)}
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: '4 bits: weights', value: at4 ? `${fmt(at4.weights / 1e9)} GB` : '—' },
        { label: '4 bits: KV cache', value: at4 ? `${fmt(at4.kvCache / 1e9)} GB` : '—' },
        { label: '4 bits: fits', value: at4 ? (at4.fits ? 'yes' : 'no') : '—' },
        { label: '4 bits: bound', value: at4?.bound ?? '—' },
        { label: '4 bits: ridge batch', value: at4 ? fmt(at4.ridgeBatch) : '—' },
      ]}
      caption="Left: the memory of the weights and of the key–value cache (2 · layers · KV heads · head size · context · batch values) at each weight precision; the dashed line is the device's memory. Right: the roofline estimate of decoding speed, the slower of reading every byte once at the device's bandwidth and doing 2N FLOPs per token (ink bars are compute-bound). Raise the batch: the weights are read once per step for the whole batch, so throughput grows until the step becomes compute-bound (the ridge batch). Estimates, not measurements."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.4} build={buildMemory} />
        <ResponsiveChart aspect={1.4} build={buildSpeed} />
      </div>
    </FigureFrame>
  )
}
