/**
 * Grokking modular arithmetic: a network trained in the page's worker (`grokking-run.ts`, composed from omai-engine's
 * `modularArithmetic`, `Sequential` layers, `adamw` and `lbfgsAlgorithm`) fits its training pairs early and generalises
 * much later; a second figure looks inside the network at each checkpoint (the embedding's Fourier spectrum by `rfft`,
 * the residues in the plane of the strongest frequency, one hidden unit over the table).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, histogram, lines, points } from 'omai-render/charts'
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
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { ModularOperation } from 'omai-engine/datasets'
import type { Params } from 'omai-engine/nn'
import { rfft } from 'omai-engine/numerics/fourier'
import { qr } from 'omai-engine/numerics/linalg'
import {
  add,
  argmax,
  imag,
  item,
  matmul,
  neg,
  ravel,
  real,
  reshape,
  sliceAxis,
  square,
  stack,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import { grokkingModel, type GrokkingInput, type GrokkingMethod, type GrokkingRun } from './grokking-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'
const pct = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? `${Math.round(100 * v)}%` : '—')

const createWorker = () => new Worker(new URL('./grokking.worker.ts', import.meta.url), { type: 'module' })

const OPERATIONS: readonly { value: ModularOperation; label: string }[] = [
  { value: '+', label: 'a + b' },
  { value: '-', label: 'a − b' },
  { value: '*', label: 'a × b' },
  { value: '/', label: 'a ÷ b' },
]
const MODULI = [23, 31, 37, 43].map((v) => ({ value: v, label: String(v) }))
const METHODS: readonly { value: GrokkingMethod; label: string }[] = [
  { value: 'adamw', label: 'AdamW (decoupled decay)' },
  { value: 'lbfgs', label: 'L-BFGS' },
]

/** A layer's parameter by layer index and name, from a Sequential's parameter tree. */
const weightOf = (q: Params, layer: number, name: string) => (q[String(layer)] as Params)[name] as Value

/** The share of the embedding's power at each frequency k = 0 … ⌊p/2⌋ (folded over ±k), from `rfft` along the residues. */
function spectrumOf(embedding: Value, p: number): number[] {
  const F = rfft(embedding, undefined, 0)
  const power = toFlat(sum(add(square(real(F)), square(imag(F))), 1))
  // Parseval: the full spectrum's power is p times the embedding's sum of squares.
  const total = p * item(sum(square(embedding))) || 1
  return power.map((v, k) => ((k === 0 ? 1 : 2) * v) / total)
}

/** Every residue's embedding in the plane of frequency k's cosine and sine components (orthonormalised by `qr`). */
function circleOf(embedding: Value, k: number): { x: number[]; y: number[] } {
  const F = rfft(embedding, undefined, 0)
  // c_j = Σ_a cos(2πka/p) E[a, j] and s_j = Σ_a sin(2πka/p) E[a, j]: the real part and minus the imaginary part.
  const E = embedding.shape[1] ?? 1
  const row = (v: Value) => reshape(sliceAxis(v, 0, k, k + 1), [E])
  const { q } = qr(stack([row(real(F)), neg(row(imag(F)))], 1))
  const xy = toArray(matmul(embedding, q)) as number[][]
  return { x: xy.map((r) => r[0] ?? 0), y: xy.map((r) => r[1] ?? 0) }
}

export function GrokkingShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    op: '+' as ModularOperation,
    p: 31,
    fraction: 0.5,
    width: 128,
    weightDecay: 2,
    method: 'adamw' as GrokkingMethod,
    stepSize: 0.01,
    memory: 10,
    steps: 1500,
    seed: 0,
  })
  const settings: GrokkingInput = { ...values }
  const trained = useWorkerRun<GrokkingInput, GrokkingRun>(settings, (s) => s, createWorker)
  const result = trained.shown?.result ?? null
  const shown = result?.input ?? settings
  const p = shown.p
  const width = shown.width
  const shots = useMemo(() => result?.checkpoints ?? [], [result])
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const pickStep = (step: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs((shots[best]?.step ?? 0) - step)) best = i
    })
    pause()
    seek(best)
  }

  // The network of the shown run, rebuilt from each checkpoint's flat parameters.
  const nets = useMemo(() => grokkingModel(p, width), [p, width])
  const unravel = useMemo(() => ravel(nets.model.params).unravel, [nets])
  const treeAt = useCallback((flat: readonly number[]) => unravel([...flat]) as Params, [unravel])
  const params = useMemo(() => (shot ? treeAt(shot.params) : null), [shot, treeAt])

  // The embedding's spectrum at every checkpoint.
  const spectra = useMemo(
    () => shots.map((c) => spectrumOf(weightOf(treeAt(c.params), 0, 'weight'), p)),
    [shots, treeAt, p],
  )
  const spectrum = spectra[index]
  const half = Math.floor(p / 2)
  const frequencies = useMemo(() => Array.from({ length: half }, (_, k) => k + 1), [half])
  const top = useMemo(
    () =>
      spectrum
        ? frequencies
            .slice()
            .sort((a, b) => (spectrum[b] ?? 0) - (spectrum[a] ?? 0))
            .slice(0, 5)
        : [],
    [spectrum, frequencies],
  )
  const topShare = spectrum ? top.reduce((a, k) => a + (spectrum[k] ?? 0), 0) : 0
  const strongestK = top[0]
  const circle = useMemo(
    () => (params && strongestK !== undefined ? circleOf(weightOf(params, 0, 'weight'), strongestK) : null),
    [params, strongestK],
  )

  // One hidden unit over the whole table: the first four layers on every pair (a, b).
  const everyPair = useMemo(() => tensor(Array.from({ length: p * p }, (_, i) => [i % p, Math.floor(i / p)])), [p])
  const hidden = useMemo(
    () => (params ? (toArray(nets.hidden.apply(params, everyPair)) as number[][]) : null),
    [params, nets, everyPair],
  )
  // By default the unit with the largest outgoing weights at this checkpoint (columns of the output layer's weight).
  const strongest = useMemo(() => (params ? item(argmax(sum(square(weightOf(params, 4, 'weight')), 0))) : 0), [params])
  const [unitPick, setUnit] = useState<number | null>(null)
  const unit = Math.min(unitPick ?? strongest, width - 1)
  const unitGrid = useMemo(() => {
    if (!hidden) return null
    // Rows are b, columns a; division leaves b = 0 out of the table.
    return Array.from({ length: p }, (_, b) =>
      Array.from({ length: p }, (_, a) =>
        shown.op === '/' && b === 0 ? Number.NaN : (hidden[b * p + a]?.[unit] ?? Number.NaN),
      ),
    )
  }, [hidden, unit, p, shown.op])

  const c = result?.curves
  const recordIndex = c
    ? Math.max(
        0,
        c.steps.findIndex((s) => s >= (shot?.step ?? 0)),
      )
    : 0
  const steps = shown.steps
  const blank = useCallback(
    (fig: Figure, title: string, x: string, y: string, xMax: number) =>
      cartesian([lines([{ x: [0, xMax], y: [0, 0], colour: t.grid, width: 0.5 }])], {
        figure: fig,
        title,
        x: { label: x, limits: [0, xMax] },
        y: { label: y },
      }),
    [t],
  )
  const title = !result ? (trained.running ? 'training…' : 'press Train to start') : undefined
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      c
        ? cartesian(
            [
              lines([
                { name: 'train', x: c.steps, y: c.trainAccuracy, colour: tab(t, 0) },
                { name: 'test', x: c.steps, y: c.testAccuracy, colour: tab(t, 1) },
              ]),
            ],
            {
              figure: fig,
              title: 'accuracy',
              x: { label: 'step', limits: [0, steps] },
              y: { label: 'accuracy', limits: [0, 1] },
            },
          )
        : blank(fig, title ?? 'accuracy', 'step', 'accuracy', steps),
    [c, steps, title, blank, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      c
        ? cartesian(
            [
              lines([
                { name: 'train', x: c.steps, y: c.trainLoss.map((v) => Math.max(1e-6, v)), colour: tab(t, 0) },
                { name: 'test', x: c.steps, y: c.testLoss.map((v) => Math.max(1e-6, v)), colour: tab(t, 1) },
              ]),
            ],
            {
              figure: fig,
              title: 'loss',
              x: { label: 'step', limits: [0, steps] },
              y: { label: 'cross-entropy (nats)', scale: 'log' },
            },
          )
        : blank(fig, title ?? 'loss', 'step', 'cross-entropy (nats)', steps),
    [c, steps, title, blank, t],
  )
  const buildNorm = useCallback(
    (fig: Figure) =>
      c
        ? cartesian([lines([{ name: '‖θ‖₂', x: c.steps, y: c.weightNorm, colour: tab(t, 2) }])], {
            figure: fig,
            title: 'weight norm',
            legend: false,
            x: { label: 'step', limits: [0, steps] },
            y: { label: 'weight norm ‖θ‖₂' },
          })
        : blank(fig, title ?? 'weight norm', 'step', 'weight norm ‖θ‖₂', steps),
    [c, steps, title, blank, t],
  )

  // The spectrum by checkpoint: frequency rows k = 1 … ⌊p/2⌋ (the constant left out), one column per checkpoint.
  const buildSpectra = useCallback(
    (fig: Figure) => {
      if (spectra.length === 0)
        return blank(fig, title ?? 'embedding spectrum over training', 'step', 'frequency k', steps)
      const z = frequencies.map((k) => spectra.map((s) => s[k] ?? 0))
      const hi = Math.max(0.05, ...z.flat())
      const xs = shots.map((s) => s.step)
      const gap = (xs[1] ?? 1) - (xs[0] ?? 0)
      return cartesian(
        [heatmap(z, { x: xs, y: frequencies, smooth: 'cells', ramp: 'blues', range: [0, hi], label: 'share' })],
        {
          figure: fig,
          title: 'embedding spectrum over training',
          x: { label: 'step', limits: [(xs[0] ?? 0) - gap / 2, (xs.at(-1) ?? 1) + gap / 2] },
          y: { label: 'frequency k', limits: [0.5, half + 0.5] },
        },
      )
    },
    [spectra, frequencies, shots, half, steps, title, blank],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      spectrum
        ? cartesian(
            [
              histogram(frequencies, {
                bins: frequencies.flatMap((k) => [k - 0.4, k + 0.4]),
                weights: frequencies.map((k) => spectrum[k] ?? 0),
                name: 'share',
                colour: tab(t, 0),
                opacity: 1,
              }),
            ],
            {
              figure: fig,
              title: `spectrum at step ${shot?.step ?? 0}`,
              legend: false,
              x: { label: 'frequency k', limits: [0.5, half + 0.5] },
              y: { label: 'share of embedding power', limits: [0, 1] },
            },
          )
        : blank(fig, title ?? 'spectrum at the checkpoint', 'frequency k', 'share of embedding power', half),
    [spectrum, frequencies, half, shot, title, blank, t],
  )
  const buildCircle = useCallback(
    (fig: Figure) =>
      circle
        ? cartesian(
            [
              lines([
                {
                  name: '0 → p − 1',
                  x: [...circle.x, circle.x[0] ?? 0],
                  y: [...circle.y, circle.y[0] ?? 0],
                  colour: t.muted,
                  width: 1,
                },
              ]),
              points([{ name: 'residue', x: circle.x, y: circle.y, colour: tab(t, 0), size: 5 }]),
            ],
            {
              figure: fig,
              aspect: 'equal',
              legend: false,
              title: "residues in the top frequency's plane",
              x: { label: `cos component (k = ${strongestK ?? '—'})` },
              y: { label: 'sin component' },
            },
          )
        : blank(fig, title ?? "residues in the top frequency's plane", 'cos component', 'sin component', 1),
    [circle, strongestK, title, blank, t],
  )
  const residues = useMemo(() => Array.from({ length: p }, (_, a) => a), [p])
  const buildUnit = useCallback(
    (fig: Figure) =>
      unitGrid
        ? cartesian(
            [heatmap(unitGrid, { x: residues, y: residues, smooth: 'cells', ramp: 'blues', label: 'activation' })],
            {
              figure: fig,
              aspect: 'equal',
              title: `hidden unit ${unit} over the table`,
              x: { label: 'a', limits: [-0.5, p - 0.5] },
              y: { label: 'b', limits: [-0.5, p - 0.5] },
            },
          )
        : blank(fig, title ?? 'hidden unit over the table', 'a', 'b', p),
    [unitGrid, residues, unit, p, title, blank],
  )

  const marker =
    shot && result ? (
      <DraggableLine
        axis="x"
        value={shot.step}
        onChange={pickStep}
        min={0}
        max={result.input.steps}
        label={`step ${shot.step}`}
      />
    ) : undefined
  const status = trained.running
    ? `${Math.round(trained.progress * values.steps)} / ${values.steps} steps`
    : result
      ? `${result.steps} steps trained${result.steps < result.input.steps ? ' (L-BFGS stopped: converged)' : ''}`
      : ''
  const player = (
    <Player
      controller={playback}
      stamp={(i) => `checkpoint: step ${shots[Math.min(i, shots.length - 1)]?.step ?? 0}`}
    />
  )
  const opLabel =
    OPERATIONS.find((o) => o.value === shown.op)
      ?.label.replace(/a |b/g, '')
      .trim() ?? shown.op

  return (
    <div className="flex w-full flex-col gap-4">
      <FigureFrame
        width="fill"
        height="auto"
        title="Grokking modular arithmetic"
        purpose="A network fits its training pairs of a ∘ b mod p within a few hundred steps, but only generalises to the held-out pairs much later: weight decay keeps pushing it from memorising towards a solution built from a few Fourier frequencies."
        playback={playback}
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · task" columns={3}>
              <Select label="operation" value={values.op} options={OPERATIONS} onChange={(v) => set({ op: v })} />
              <Select label="modulus p" value={values.p} options={MODULI} onChange={(v) => set({ p: v })} />
              <NumberField
                label="training fraction"
                value={values.fraction}
                onChange={(v) => set({ fraction: v })}
                min={0.3}
                max={0.8}
                step={0.05}
              />
            </ControlPanel>
            <ControlPanel title="2 · model" columns={2}>
              <NumberField
                label="hidden units"
                value={values.width}
                onChange={(v) => set({ width: v })}
                min={8}
                max={512}
                step={1}
                integer
                ladder={[64, 128, 256]}
              />
              <NumberField
                label="weight decay λ"
                value={values.weightDecay}
                onChange={(v) => set({ weightDecay: v })}
                min={0}
                max={10}
                step={0.001}
                ladder={[0, 0.001, 0.01, 0.5, 1, 2, 4]}
              />
            </ControlPanel>
            <ControlPanel title="3 · optimiser (full batch)" columns={2}>
              <Select label="method" value={values.method} options={METHODS} onChange={(v) => set({ method: v })} />
              {values.method === 'adamw' ? (
                <NumberField
                  label="step size"
                  value={values.stepSize}
                  onChange={(v) => set({ stepSize: v })}
                  min={1e-4}
                  max={0.1}
                  step={1e-4}
                  log
                  ladder={[0.003, 0.01, 0.02]}
                />
              ) : (
                <NumberField
                  label="memory"
                  value={values.memory}
                  onChange={(v) => set({ memory: v })}
                  min={1}
                  max={50}
                  step={1}
                  integer
                  ladder={[5, 10, 20]}
                />
              )}
            </ControlPanel>
            <ControlPanel title="4 · training run" columns={2}>
              <NumberField
                label="full-batch steps"
                value={values.steps}
                onChange={(v) => set({ steps: v })}
                min={1}
                max={10000}
                step={1}
                integer
                ladder={[300, 1000, 1500, 2000, 3000]}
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
            {player}
          </div>
        }
        readouts={[
          { label: 'step', value: shot ? String(shot.step) : '—' },
          { label: 'train accuracy', value: c ? pct(c.trainAccuracy[recordIndex]) : '—' },
          { label: 'test accuracy', value: c ? pct(c.testAccuracy[recordIndex]) : '—' },
          { label: 'weight norm', value: c ? f3(c.weightNorm[recordIndex]) : '—' },
          { label: 'train / test pairs', value: result ? `${result.train} / ${result.test}` : '—' },
        ]}
        caption={`omai-engine's modularArithmetic gives the whole table of a ${opLabel} b mod ${p}, shuffled; a share of ${shown.fraction} trains and the rest tests. The network (a shared ${32}-dimensional embedding of the residues, [E_a, E_b] → ${width} ReLU units → ${p} logits) trains in the page's worker by full-batch AdamW (β₂ = 0.98) with decoupled weight decay λ, or by full-batch L-BFGS on the cross-entropy plus (λ/2)‖θ‖². The published runs (Power et al., 2022; Nanda et al., 2023) use a 1-layer transformer, p = 97 or 113 and 10⁴–10⁵ steps; this MLP on p = 31 with AdamW at 0.01 and λ = 2 groks in a browser: with seed 0, train accuracy reaches 100% by step 50, test accuracy stays near 0 until about step 300, reaches 38% by step 600 and 96% by step 1500 (about 45 s). With λ = 0 the test accuracy stays low; a smaller training fraction delays it or prevents it. For L-BFGS λ is the L2 coefficient itself: λ = 2 collapses the weights to 0 within a few iterations, while λ = 0.001 reaches 98% test accuracy in 300 iterations (about 10 s). Drag the step marker or play the checkpoints; the figure below follows.`}
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
          <ResponsiveChart aspect={1.2} build={buildAccuracy} overlay={marker} />
          <ResponsiveChart aspect={1.2} build={buildLoss} overlay={marker} />
          <ResponsiveChart aspect={1.2} build={buildNorm} overlay={marker} />
        </div>
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="Inside the network: Fourier features and neurons"
        purpose="Generalisation arrives with structure: the embedding's power concentrates on a few frequencies of ℤ_p, the residues line up on circles in those frequencies' planes, and hidden units become periodic in a and b."
        controls={
          <div className="flex w-full flex-col gap-3">
            {player}
            <ControlPanel title="5 · hidden unit" columns={2}>
              <NumberField
                label="unit"
                value={unit}
                onChange={(v) => setUnit(v)}
                min={0}
                max={Math.max(0, width - 1)}
                step={1}
                integer
              />
              {unitPick !== null && (
                <button
                  type="button"
                  className="self-end rounded-md border border-input px-2 py-1 text-sm hover:bg-muted"
                  onClick={() => setUnit(null)}
                >
                  strongest unit
                </button>
              )}
            </ControlPanel>
          </div>
        }
        readouts={[
          { label: 'step', value: shot ? String(shot.step) : '—' },
          { label: 'top frequencies', value: spectrum ? top.slice(0, 3).join(', ') : '—' },
          { label: 'power in the top 5', value: spectrum ? pct(topShare) : '—' },
          { label: 'hidden unit', value: unitPick === null ? `${unit} (strongest)` : String(unit) },
        ]}
        caption={`Top left: the share of the embedding's power at each frequency k = 1 … ${half} (the constant left out), by checkpoint: |DFT|² of each embedding column along the residues (omai rfft), folded over ±k, summed over columns and divided by the total power. Top middle: that spectrum at the checkpoint. Top right: every residue's embedding projected on the orthonormalised (qr) cosine and sine components of the strongest frequency k, joined in the order 0, 1, …, p − 1; when the frequency is used the points lie on an ellipse at angles 2πka/p. Bottom: one hidden unit's activation over every pair (a, b), from the first four layers of the network (by default the unit with the largest outgoing weights at this checkpoint). For addition a generalising unit depends on a + b through periodic stripes.`}
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
          <ResponsiveChart aspect={1.1} build={buildSpectra} overlay={marker} />
          <ResponsiveChart aspect={1.1} build={buildSpectrum} />
          <ResponsiveChart aspect={1.1} build={buildCircle} />
        </div>
        <div className="mx-auto w-full max-w-md">
          <ResponsiveChart aspect={1} build={buildUnit} />
        </div>
      </FigureFrame>
    </div>
  )
}
