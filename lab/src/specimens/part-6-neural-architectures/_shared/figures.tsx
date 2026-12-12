/**
 * Specimens shared by the part-6 pages: an MLP learning a decision surface (trained in the page's worker by
 * `mlp-run.ts`, composed from omai-engine's `mlp`, its losses and optimisers) with its parameters at the chosen
 * step, convolution on a small image with its receptive field, the attention weights of one draggable query, and the
 * weights of a multi-head self-attention layer.
 */
import { generate } from 'omai-engine/data'
import { shapes } from 'omai-engine/datasets'
import { accuracyScore } from 'omai-engine/metrics'
import { attention, conv2d, maxPool, MultiheadAttention, relu, type Params } from 'omai-engine/nn'
import { convOutputSize } from 'omai-engine/numerics/convolution'
import { keyFromPath } from 'omai-engine/random'
import { item, norm, reshape, sigmoid, tensor, toArray, toFlat, treePaths, type Value } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import { annotations, bars, cartesian, contours, heatmap, lines, matrix, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { MLP_DATA, mlpData, mlpNetwork, type MlpDataName, type MlpRun, type MlpRunInput } from './mlp-run'
import { TrainBar, useWorkerRun } from './worker-run'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v) : '—')
const axis = (n: number) => Array.from({ length: n }, (_, i) => i)

// ---------------------------------------------------------------------------------------------------------------------
// 1. An MLP learning a decision surface.

const createMlpWorker = () => new Worker(new URL('./mlp.worker.ts', import.meta.url), { type: 'module' })
const DATA_OPTIONS = (Object.keys(MLP_DATA) as MlpDataName[]).map((value) => ({ value, label: MLP_DATA[value].label }))
type Optimiser = 'adam' | 'lbfgs'
const OPTIMISERS: { value: Optimiser; label: string }[] = [
  { value: 'adam', label: 'Adam (full batch)' },
  { value: 'lbfgs', label: 'L-BFGS' },
]
const GRID = 45

/** Evenly spaced grid coordinates spanning the data with a margin. */
function gridAxes(x: readonly (readonly number[])[]) {
  const span = (a: number) => {
    const v = x.map((r) => r[a] ?? 0)
    const lo = Math.min(...v)
    const hi = Math.max(...v)
    const pad = 0.15 * (hi - lo)
    return Array.from({ length: GRID }, (_, i) => lo - pad + ((hi - lo + 2 * pad) * i) / (GRID - 1))
  }
  return { gx: span(0), gy: span(1) }
}

/** One row per parameter tensor (path, shape, norm) and the chosen tensor's values as a matrix. */
function ParamsTable({ params }: { params: Params }) {
  const leaves = useMemo(
    () =>
      Object.entries(treePaths(params)).map(([path, v]: [string, Value]) => ({
        path,
        shape: [...v.shape],
        norm: item(norm(v)),
        values: v.shape.length === 2 ? (toArray(v) as number[][]) : [Array.from(toFlat(v))],
      })),
    [params],
  )
  const [chosen, setChosen] = useState(leaves[0]?.path ?? '')
  const leaf = leaves.find((l) => l.path === chosen) ?? leaves[0]
  const total = leaves.reduce((a, l) => a + l.shape.reduce((p, s) => p * s, 1), 0)
  const build = useCallback(
    (fig: Figure) => {
      const z = leaf?.values ?? [[0]]
      const cells = z.length * (z[0]?.length ?? 0)
      return cartesian(
        [matrix(z, { centre: 0, annotate: cells <= 64, format: (v) => v.toFixed(2), label: leaf?.path })],
        {
          figure: fig,
          title: leaf ? `${leaf.path} [${leaf.shape.join(', ')}]` : '',
        },
      )
    },
    [leaf],
  )
  return (
    <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
      <div className="overflow-auto">
        <p className="mb-2 text-xs text-muted-foreground">
          {total} parameters in {leaves.length} tensors; pick a row to draw it.
        </p>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b text-left">
              <th className="py-1 pr-2 font-medium">path</th>
              <th className="py-1 pr-2 font-medium">shape</th>
              <th className="py-1 text-right font-medium">‖θ‖</th>
            </tr>
          </thead>
          <tbody>
            {leaves.map((l) => (
              <tr
                key={l.path}
                className={`cursor-pointer border-b ${l.path === leaf?.path ? 'bg-muted' : 'hover:bg-muted/50'}`}
                onClick={() => setChosen(l.path)}
              >
                <td className="py-1 pr-2 font-mono">{l.path}</td>
                <td className="py-1 pr-2">[{l.shape.join(', ')}]</td>
                <td className="py-1 text-right tabular-nums">{fmt(l.norm)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ResponsiveChart aspect={1.2} build={build} />
    </div>
  )
}

export function MlpTrainingSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    data: 'spirals' as MlpDataName,
    n: MLP_DATA.spirals.n,
    noise: MLP_DATA.spirals.noise,
    width: 16,
    steps: 600,
    seed: 0,
    optimiser: 'adam' as Optimiser,
    stepSize: 0.03,
    memory: 10,
    boundary: true as boolean,
  })
  const settings: MlpRunInput = {
    data: { name: v.data, n: v.n, noise: v.noise },
    width: v.width,
    method: v.optimiser === 'adam' ? { method: 'adam', stepSize: v.stepSize } : { method: 'lbfgs', memory: v.memory },
    steps: v.steps,
    seed: v.seed,
  }
  const trained = useWorkerRun<MlpRunInput, MlpRun>(settings, (s) => s, createMlpWorker)
  const run = trained.shown?.result ?? null
  const shown = trained.shown?.settings ?? settings
  const shots = run?.checkpoints ?? []
  // A new run opens at step 0.
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const pos = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[pos]
  const pickStep = (step: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs((shots[best]?.step ?? 0) - step)) best = i
    })
    pause()
    seek(best)
  }

  const dataKey = JSON.stringify(shown.data)
  const data = useMemo(() => mlpData(JSON.parse(dataKey) as MlpRunInput['data']), [dataKey])
  const network = useMemo(() => mlpNetwork(shown.width), [shown.width])
  const params = useMemo(() => (shot ? network.unravel(shot.theta) : null), [network, shot])
  const { gx, gy } = useMemo(() => gridAxes(data.x), [data])
  const gridPoints = useMemo(() => tensor(gy.flatMap((y) => gx.map((x) => [x, y]))), [gx, gy])
  const surface = useMemo(() => {
    if (!params) return null
    const p = toFlat(sigmoid(network.net.apply(params, gridPoints)))
    return gy.map((_, i) => Array.from(p.slice(i * GRID, (i + 1) * GRID)))
  }, [network, params, gridPoints, gy])
  const trainAccuracy = useMemo(() => {
    if (!params) return Number.NaN
    const z = toFlat(network.net.apply(params, tensor(data.x)))
    return accuracyScore(
      data.y,
      Array.from(z, (s) => (s > 0 ? 1 : 0)),
    ).estimate.value
  }, [network, params, data])
  const at = shot && run ? run.step.indexOf(shot.step) : -1

  const buildSurface = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (surface) {
        layers.push(
          heatmap(surface, {
            x: gx,
            y: gy,
            ramp: 'rdbu',
            range: [0, 1],
            centre: 0.5,
            label: 'P(class 1)',
            opacity: trained.stale ? 0.45 : 0.85,
          }),
        )
        if (v.boundary)
          layers.push(contours(surface, { x: gx, y: gy, levels: [0.5], colour: t.fg, width: 1.5, labels: false }))
      }
      layers.push(
        points([
          {
            name: 'data',
            x: data.x.map((r) => r[0] ?? 0),
            y: data.x.map((r) => r[1] ?? 0),
            groups: data.y,
            groupNames: { 0: 'class 0', 1: 'class 1' },
            shapes: true,
            size: 6,
          },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        title: run ? undefined : trained.running ? 'training…' : 'press Train to start',
        x: { label: 'x₁', limits: [gx[0] ?? -1, gx[GRID - 1] ?? 1] },
        y: { label: 'x₂', limits: [gy[0] ?? -1, gy[GRID - 1] ?? 1] },
      })
    },
    [surface, gx, gy, data, v.boundary, trained.stale, trained.running, run, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [lines([{ name: 'training loss', x: run.step, y: run.loss, colour: slot(t, 0), width: 2 }])]
          : [lines([{ x: [0, shown.steps], y: [1, 1], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          legend: false,
          x: { label: 'step', limits: [0, shown.steps] },
          y: { label: 'loss', scale: 'log' },
        },
      ),
    [run, shown.steps, t],
  )
  const marker =
    shot && run ? (
      <DraggableLine
        axis="x"
        value={shot.step}
        onChange={pickStep}
        min={0}
        max={shown.steps}
        label={`step ${shot.step}`}
      />
    ) : undefined
  const lbfgs = shown.method.method === 'lbfgs'
  const status = trained.running
    ? `${Math.round(trained.progress * shown.steps)} / ${shown.steps} steps`
    : run
      ? `${run.step[run.step.length - 1] ?? 0} steps trained (${run.stop})`
      : ''
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="An MLP learning a decision surface"
        purpose="Gradient descent bends a tanh network's decision surface around the data: early steps give a nearly linear boundary, later ones wrap it around each class."
        playback={playback}
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · data" columns={3}>
              <Select
                label="dataset"
                value={v.data}
                options={DATA_OPTIONS}
                onChange={(d) => set({ data: d, n: MLP_DATA[d].n, noise: MLP_DATA[d].noise })}
              />
              <NumberField
                label="points n"
                value={v.n}
                onChange={(n) => set({ n })}
                min={20}
                max={1000}
                step={1}
                integer
                ladder={[50, 100, 200, 400]}
              />
              <NumberField
                label="noise"
                value={v.noise}
                onChange={(noise) => set({ noise })}
                min={0.01}
                max={MLP_DATA[v.data].maxNoise}
                step={0.01}
              />
            </ControlPanel>
            <ControlPanel title="2 · network and training" columns={3}>
              <NumberField
                label="hidden units per layer"
                value={v.width}
                onChange={(width) => set({ width })}
                min={2}
                max={64}
                step={1}
                integer
                ladder={[4, 8, 16, 32]}
              />
              <NumberField
                label="steps"
                value={v.steps}
                onChange={(steps) => set({ steps })}
                min={1}
                max={20000}
                step={1}
                integer
                ladder={[200, 600, 1500]}
              />
              <NumberField
                label="initialisation seed"
                value={v.seed}
                onChange={(seed) => set({ seed })}
                min={0}
                max={9999}
                step={1}
                integer
              />
            </ControlPanel>
            <ControlPanel title="3 · optimiser" columns={2}>
              <Select
                label="optimiser"
                value={v.optimiser}
                options={OPTIMISERS}
                onChange={(o) => set({ optimiser: o })}
              />
              {v.optimiser === 'adam' ? (
                <NumberField
                  label="step size"
                  value={v.stepSize}
                  onChange={(stepSize) => set({ stepSize })}
                  min={1e-4}
                  max={1}
                  step={1e-4}
                  log
                  ladder={[0.01, 0.03, 0.1]}
                />
              ) : (
                <NumberField
                  label="memory (curvature pairs)"
                  value={v.memory}
                  onChange={(memory) => set({ memory })}
                  min={1}
                  max={50}
                  step={1}
                  integer
                  ladder={[5, 10, 20]}
                />
              )}
            </ControlPanel>
            <ControlPanel title="4 · show">
              <Toggle label="decision boundary (P = 0.5)" value={v.boundary} onChange={(b) => set({ boundary: b })} />
            </ControlPanel>
            <TrainBar run={trained} status={status} />
            {shots.length > 0 && (
              <Player
                controller={playback}
                stamp={(k) => `5 · training step ${shots[Math.min(k, shots.length - 1)]?.step ?? 0}`}
              />
            )}
          </div>
        }
        readouts={[
          { label: 'step', value: shot ? String(shot.step) : '—' },
          { label: 'loss', value: run && at >= 0 ? fmt(run.loss[at]) : '—' },
          { label: 'training accuracy', value: fmt(trainAccuracy) },
          { label: 'gradient norm', value: run && at >= 0 ? fmt(run.gradNorm[at]) : '—' },
          { label: 'stopped', value: run?.stop ?? '—' },
        ]}
        caption={`An mlp(2 → ${shown.width} → ${shown.width} → 1) with tanh units on binaryCrossEntropyWithLogits, trained in the page's worker (composed from omai-engine): ${lbfgs ? 'L-BFGS on the whole set (lbfgsAlgorithm; each step a line-searched quasi-Newton step)' : 'Adam with every point in each step (minimizer)'}. Press Train; the player opens at the initial network. Colour: P(class 1) over the plane at the chosen step, pale at 0.5; with the decision boundary on, the ink line is its 0.5 contour. Right: the loss against the step; play, or drag the vertical line. Markers: circles class 0, squares class 1.`}
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-[1.2fr_1fr]">
          <ResponsiveChart aspect={1.1} build={buildSurface} />
          <ResponsiveChart aspect={1.3} build={buildLoss} overlay={marker} />
        </div>
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="The network's parameters at the chosen step"
        purpose="Every parameter tensor of the MLP with its shape and norm at the step chosen above; pick one to see its values."
      >
        {params ? (
          <ParamsTable params={params} />
        ) : (
          <p className="text-sm text-muted-foreground">Train the network above.</p>
        )}
      </FigureFrame>
    </>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Convolution: kernels, feature maps and the receptive field.

const SIZE = 24
const KERNELS: { name: string; k: number[][] }[] = [
  {
    name: 'vertical edges',
    k: [
      [-1, 0, 1],
      [-2, 0, 2],
      [-1, 0, 1],
    ],
  },
  {
    name: 'horizontal edges',
    k: [
      [-1, -2, -1],
      [0, 0, 0],
      [1, 2, 1],
    ],
  },
  {
    name: 'blur',
    k: [
      [1, 2, 1],
      [2, 4, 2],
      [1, 2, 1],
    ].map((r) => r.map((x) => x / 16)),
  },
  {
    name: 'sharpen',
    k: [
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ],
  },
]
const OFFSETS = ['−1', '0', '+1']
const KERNEL_CHOICES = KERNELS.map((kk, i) => ({ value: i, label: kk.name }))

/** The test image: three shapes from omai-engine's `shapes` generator, [SIZE, SIZE] with row 0 at the top. */
function testImage(): number[][] {
  const s = generate(shapes, {
    knobs: { n: 1, size: SIZE, perImage: 3, noise: 0 },
    key: keyFromPath(7, 'lab/conv/shapes'),
  }).data
  return toArray(reshape(s.images, [SIZE, SIZE])) as number[][]
}

/** Rows flipped so row 0 (the top of the image) is drawn at the top of a heatmap (whose row 0 is at the bottom). */
const upright = (rows: readonly (readonly number[])[]) => [...rows].reverse().map((r) => [...r])

export function ConvolutionSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    k: 0,
    stride: 1,
    padding: 1,
    dilation: 1,
    pool: false as boolean,
    // The chosen output position (column, row from the bottom of the drawn map): moved by its handle.
    pi: 3,
    pj: 8,
  })
  const { k, stride, padding, dilation, pool } = v
  const image = useMemo(testImage, [])
  const kernels = useMemo(() => tensor(KERNELS.map((kk) => [kk.k])), [])
  const maps = useMemo(() => {
    const y = conv2d(tensor([[image]]), kernels, { stride, padding, dilation })
    return toArray(pool ? maxPool(relu(y), 2) : y) as number[][][][]
  }, [image, kernels, stride, padding, dilation, pool])
  const map = maps[0]?.[k] ?? [[0]]
  const H = map.length
  const W = map[0]?.length ?? 0
  const mapUp = useMemo(() => upright(map), [map])
  const imageUp = useMemo(() => upright(image), [image])
  const pi = Math.min(Math.max(0, Math.round(v.pi)), W - 1)
  const pj = Math.min(Math.max(0, Math.round(v.pj)), H - 1)
  // The receptive field of output (row, col) in input pixels (before pooling), as a rectangle.
  const outRow = H - 1 - pj
  const scale = pool ? 2 : 1
  const r0 = outRow * scale * stride - padding
  const c0 = pi * scale * stride - padding
  const extent = (scale - 1) * stride + dilation * 2 + 1
  const box = [
    [c0 - 0.5, r0 - 0.5],
    [c0 + extent - 0.5, r0 - 0.5],
    [c0 + extent - 0.5, r0 + extent - 0.5],
    [c0 - 0.5, r0 + extent - 0.5],
    [c0 - 0.5, r0 - 0.5],
  ].map(([c = 0, r = 0]) => [c, SIZE - 1 - r] as const)
  const outSize = convOutputSize(SIZE, 3, stride, padding, dilation)
  const cellLimits = (n: number): [number, number] => [-0.5, n - 0.5]
  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(imageUp, { x: axis(SIZE), y: axis(SIZE), smooth: 'cells', ramp: 'greys', colourBar: false }),
          lines([
            { name: 'receptive field', x: box.map((q) => q[0]), y: box.map((q) => q[1]), colour: slot(t, 1), width: 2 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: 'input',
          x: { label: 'column', limits: cellLimits(SIZE) },
          y: { label: 'row', limits: cellLimits(SIZE), show: false },
        },
      ),
    [imageUp, box, t],
  )
  const buildKernel = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          matrix(KERNELS[k]?.k ?? [[0]], {
            rowLabels: OFFSETS,
            colLabels: OFFSETS,
            centre: 0,
            format: (x) => (Number.isInteger(x) ? String(x) : x.toFixed(3)),
            colourBar: false,
          }),
        ],
        { figure: fig, title: 'kernel', x: { label: 'kernel column' }, y: { label: 'kernel row' } },
      ),
    [k],
  )
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian([heatmap(mapUp, { x: axis(W), y: axis(H), smooth: 'cells', centre: 0, label: 'output' })], {
        figure: fig,
        aspect: 'equal',
        title: pool ? 'feature map after ReLU and max pooling' : 'feature map',
        x: { label: 'output column', limits: cellLimits(W) },
        y: { label: 'output row', limits: cellLimits(H), show: false },
      }),
    [mapUp, W, H, pool],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Convolution on a small image"
      purpose="Each output of a convolution is a weighted sum over a small window of the input; stride, padding and dilation set where the windows sit, and so the output size and the receptive field."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · kernel">
            <Select label="kernel" value={k} options={KERNEL_CHOICES} onChange={(x) => set({ k: x })} />
          </ControlPanel>
          <ControlPanel title="2 · geometry" columns={3}>
            <NumberField
              label="stride"
              value={stride}
              onChange={(x) => set({ stride: x })}
              min={1}
              max={3}
              step={1}
              integer
            />
            <NumberField
              label="padding"
              value={padding}
              onChange={(x) => set({ padding: x })}
              min={0}
              max={3}
              step={1}
              integer
            />
            <NumberField
              label="dilation"
              value={dilation}
              onChange={(x) => set({ dilation: x })}
              min={1}
              max={3}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="3 · reveal">
            <Toggle label="ReLU and 2 × 2 max pooling" value={pool} onChange={(x) => set({ pool: x })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'input', value: `${SIZE} × ${SIZE}` },
        { label: 'conv output', value: `${outSize} × ${outSize}` },
        { label: 'shown map', value: `${H} × ${W}` },
        { label: `output at (${outRow}, ${pi})`, value: fmt(mapUp[pj]?.[pi]) },
        { label: 'receptive field', value: `${extent} × ${extent} pixels` },
      ]}
      caption="omai-engine conv2d (cross-correlation, as in every deep-learning library) of a 24 × 24 image of three shapes from omai's shapes generator with four fixed 3 × 3 kernels. Left: the input with the receptive field of the chosen output; middle: the kernel; right: its feature map (diverging colour: sign, pale at zero). Drag the point on the feature map to move the output; the box follows on the input. Raise the dilation: the box grows while the kernel keeps 9 weights."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[1.3fr_0.7fr_1.3fr]">
        <ResponsiveChart aspect={1} build={buildInput} />
        <ResponsiveChart aspect={1} build={buildKernel} />
        <ResponsiveChart
          aspect={1}
          build={buildMap}
          overlay={
            <DraggablePoints
              points={[[pi, pj]]}
              onChange={(p) => set({ pi: p[0]?.[0] ?? pi, pj: p[0]?.[1] ?? pj })}
              constrain={chain(onGrid(1), inBox([0, W - 1], [0, H - 1]))}
              colour={slot(t, 1)}
              labels={['output']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Attention weights with a draggable query.

const KEYS = [
  [1.2, 0.3],
  [0.8, 1.1],
  [-0.4, 1.3],
  [-1.3, 0.2],
  [-0.6, -1.1],
  [0.9, -0.9],
]
const TOKENS = ['the', 'cat', 'sat', 'on', 'a', 'mat']
const KEY_X = KEYS.map((q) => q[0] ?? 0)
const KEY_Y = KEYS.map((q) => q[1] ?? 0)

export function AttentionQuerySpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ temperature: 1, qx: 1.4, qy: 0.6 })
  const { temperature, qx, qy } = v
  const w = useMemo(
    () => Array.from(toFlat(attention([[qx, qy]], KEYS, KEYS, { scale: 1 / (Math.SQRT2 * temperature) }).weights)),
    [qx, qy, temperature],
  )
  const top = w.indexOf(Math.max(...w))
  const buildKeys = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'keys', x: KEY_X, y: KEY_Y, colour: slot(t, 0), labels: TOKENS, labelPosition: 'top' }]),
          annotations(
            { arrows: [{ from: [0, 0], to: [qx, qy] }], labels: [{ at: [qx, qy], text: 'q' }] },
            { colour: slot(t, 1) },
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'dimension 1', limits: [-2, 2] },
          y: { label: 'dimension 2', limits: [-2, 2] },
        },
      ),
    [qx, qy, t],
  )
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian([bars(TOKENS, [{ name: 'weight', values: w, colour: slot(t, 0) }])], {
        figure: fig,
        legend: false,
        x: { label: 'key (token)' },
        y: { label: 'attention weight', limits: [0, 1] },
      }),
    [w, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Attention weights of one query"
      purpose="A query attends to each key in proportion to exp(q·k/√d): keys pointing the same way as the query get most of the weight, and a lower temperature sharpens the choice."
      controls={
        <ControlPanel title="1 · sharpness">
          <NumberField
            label="temperature (× √d)"
            value={temperature}
            onChange={(x) => set({ temperature: x })}
            min={0.1}
            max={3}
            step={0.05}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'q', value: `(${fmt(qx)}, ${fmt(qy)})` },
        { label: 'largest weight', value: `${TOKENS[top] ?? ''}: ${fmt(w[top])}` },
      ]}
      caption={`omai-engine attention with d = 2 and scale 1/(T√d). Left: six keys (tokens ${TOKENS.join(', ')}) and the query arrow; drag its tip. Right: the softmax weights, which sum to one.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart
          aspect={1}
          build={buildKeys}
          overlay={
            <DraggablePoints
              points={[[qx, qy]]}
              onChange={(p) => set({ qx: p[0]?.[0] ?? qx, qy: p[0]?.[1] ?? qy })}
              constrain={inBox([-2, 2], [-2, 2])}
              colour={slot(t, 1)}
              labels={['query q']}
            />
          }
        />
        <ResponsiveChart aspect={1} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Multi-head self-attention weights.

const HEADS = [
  { value: 0, label: 'head 1' },
  { value: 1, label: 'head 2' },
]
/** A fixed six-token input of width 8. */
const X = TOKENS.map((_, s) => Array.from({ length: 8 }, (_, j) => Math.sin(0.9 * s * (j + 1)) + 0.3 * Math.cos(j - s)))

export function MultiHeadSpecimen() {
  const { values: v, set } = useParams({ head: 0, causal: true as boolean })
  const { head, causal } = v
  const layer = useMemo(() => new MultiheadAttention(8, 2, { key: keyFromPath(0, 'mha') }), [])
  const weights = useMemo(() => {
    const r = layer.apply(layer.params, { query: tensor(X), isCausal: causal, averageAttnWeights: false })
    return r.weights ? (toArray(r.weights) as number[][][]) : []
  }, [layer, causal])
  const z = weights[head] ?? [[0]]
  const build = useCallback(
    (fig: Figure) =>
      cartesian([matrix(z, { rowLabels: TOKENS, colLabels: TOKENS, range: [0, 1], ramp: 'blues', label: 'weight' })], {
        figure: fig,
        x: { label: 'key' },
        y: { label: 'query' },
      }),
    [z],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Multi-head self-attention weights"
      purpose="Each head of a multi-head attention layer has its own weight matrix over the sequence; a causal mask zeroes the upper triangle, so each token sees only itself and earlier tokens."
      controls={
        <ControlPanel title="1 · layer" columns={2}>
          <Select label="head" value={head} options={HEADS} onChange={(h) => set({ head: h })} />
          <Toggle label="causal mask" value={causal} onChange={(c) => set({ causal: c })} />
        </ControlPanel>
      }
      caption="omai-engine MultiheadAttention(8, 2 heads) with its seeded initial weights on a fixed six-token input; the per-head weights come from the layer's output with averageAttnWeights off. Rows are queries (top: the first token), columns keys; each row sums to one."
    >
      <ResponsiveChart aspect={1.1} build={build} />
    </FigureFrame>
  )
}
