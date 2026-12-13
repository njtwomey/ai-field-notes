/**
 * Energy-based networks of binary units, composed from omai-engine's Boltzmann and Hopfield blocks
 * (`omai-engine/nn/blocks`): an RBM learning bars and stripes by contrastive divergence, with its exact
 * log-likelihood, receptive fields and Gibbs samples; a deep belief network stacked greedily from RBMs on noisy digits,
 * sampled top-down and fine-tuned from a few labels (both in the page's worker, `boltzmann-run.ts`); and Hopfield
 * networks recalling 5 × 7 digits, classical (Hebbian weights, asynchronous sweeps) against modern (one attention
 * step), with their capacity curves.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, histogram, lines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { digitFont } from 'omai-engine/datasets'
import { attention } from 'omai-engine/nn'
import {
  classicalMemory,
  hopfieldRecallAlgorithm,
  hopfieldWeights,
  modernHopfieldEnergy,
  modernHopfieldUpdate,
  type AssociativeMemory,
} from 'omai-engine/nn/blocks'
import { Generator, keyFromPath } from 'omai-engine/random'
import { div, fromStorage, item, matmul, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import { capacityCurve, type DbnInput, type DbnRun, type RbmInput, type RbmRun } from './boltzmann-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const fmt = (v: number | undefined, digits = 3) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—'

const createWorker = () => new Worker(new URL('./boltzmann.worker.ts', import.meta.url), { type: 'module' })

/** Images of h × w pixels (rows of h·w) laid out in `cols` columns with a 1-pixel gap, as heatmap rows (row 0 at the bottom). */
function tiles(images: ArrayLike<number>, count: number, h: number, w: number, cols: number, map = (v: number) => v) {
  const r = Math.ceil(count / cols)
  const H = r * (h + 1) - 1
  const W = cols * (w + 1) - 1
  const out = Array.from({ length: H }, () => new Array<number>(W).fill(Number.NaN))
  for (let k = 0; k < count; k++) {
    const R = Math.floor(k / cols)
    const C = k % cols
    for (let i = 0; i < h; i++)
      for (let j = 0; j < w; j++) {
        const row = out[H - 1 - (R * (h + 1) + i)]
        if (row) row[C * (w + 1) + j] = map(images[k * h * w + i * w + j] ?? Number.NaN)
      }
  }
  return { z: out, x: Array.from({ length: W }, (_, j) => j), y: Array.from({ length: H }, (_, i) => i) }
}
type Tiles = ReturnType<typeof tiles>

/** A tiled picture as an equal-aspect chart without axes: a diverging (weights) or sequential (pixels) scale. */
function picture(fig: Figure, title: string, p: Tiles | null, scale: { diverging: number } | null) {
  const layers: Layer[] = p
    ? [
        heatmap(p.z, {
          x: p.x,
          y: p.y,
          smooth: 'cells',
          ...(scale
            ? {
                ramp: 'rdbu' as const,
                centre: 0,
                range: [-scale.diverging, scale.diverging] as [number, number],
                label: 'weight',
              }
            : { ramp: 'blues' as const, range: [0, 1] as [number, number], label: 'pixel' }),
          colourBar: false,
        }),
      ]
    : [lines([{ x: [0, 1], y: [0, 0], opacity: 0 }])]
  return cartesian(layers, {
    figure: fig,
    aspect: 'equal',
    legend: false,
    title,
    x: { limits: [-0.5, (p?.x.length ?? 1) - 0.5], show: false, splitLine: false },
    y: { limits: [-0.5, (p?.y.length ?? 1) - 0.5], show: false, splitLine: false },
  })
}

/** Checkpoints played by a Player: a new run opens at the first. */
function useShots<C>(shots: readonly C[], run: unknown) {
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  return { playback, index, shot: shots[index] }
}

// ── 1 · RBM ──────────────────────────────────────────────────────────────────────────────────────────────────────────

const SIZES: readonly { value: number; label: string }[] = [3, 4].map((s) => ({ value: s, label: `${s} × ${s}` }))

export function RbmSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    size: 3,
    hidden: 8,
    k: 1,
    persistent: false as boolean,
    epochs: 1000,
    rate: 0.1,
    seed: 1,
  })
  const settings: RbmInput = { kind: 'rbm', ...values, batch: 4 }
  const trained = useWorkerRun<RbmInput, RbmRun>(settings, (s) => s, createWorker)
  const run = trained.shown?.result ?? null
  const shots = run?.checkpoints ?? []
  const { playback, shot } = useShots(shots, run)
  const s = run?.input.size ?? values.size
  const D = s * s
  const H = run?.hidden ?? values.hidden
  const fields = useMemo(() => {
    if (!shot) return null
    // Hidden unit j's receptive field: column j of W, as an s × s image.
    const img = new Float64Array(H * D)
    for (let j = 0; j < H; j++) for (let i = 0; i < D; i++) img[j * D + i] = shot.weights[i * H + j] ?? 0
    return tiles(img, H, s, s, Math.min(4, H))
  }, [shot, H, D, s])
  const samples = useMemo(() => (shot ? tiles(shot.samples, shot.samples.length / D, s, s, 4) : null), [shot, D, s])
  const wMax = useMemo(() => (shot ? Math.max(...shot.weights.map(Math.abs)) || 1 : 1), [shot])
  const ll = run?.logLikelihood ?? []
  const epochs = run?.input.epochs ?? values.epochs

  const buildLl = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                {
                  name: 'best (uniform on the patterns)',
                  x: [0, epochs],
                  y: [run.bestLogLikelihood, run.bestLogLikelihood],
                  colour: t.fg,
                  width: 1,
                  dash: 'dashed',
                },
                { name: 'RBM', x: ll.map((_, e) => e), y: ll, colour: tab(t, 0) },
              ]),
            ]
          : [lines([{ x: [0, epochs], y: [-3, -3], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          legend: false,
          title: run ? 'exact log-likelihood' : trained.running ? 'training…' : 'press Train to start',
          x: { label: 'epoch', limits: [0, epochs] },
          y: { label: 'mean log-likelihood (nats)' },
        },
      ),
    [run, ll, epochs, trained.running, t],
  )
  const buildFields = useCallback(
    (fig: Figure) => picture(fig, 'receptive fields', fields, { diverging: wMax }),
    [fields, wMax],
  )
  const buildSamples = useCallback((fig: Figure) => picture(fig, 'Gibbs samples', samples, null), [samples])
  const status = trained.running
    ? `${Math.round(trained.progress * epochs)} / ${epochs} epochs`
    : run
      ? `${ll.length - 1} epochs trained`
      : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A restricted Boltzmann machine learns bars and stripes"
      purpose="An RBM is trained by the gap between correlations in the data and in its own samples; contrastive divergence approximates the second by k Gibbs steps from the data, and with few hidden units the exact log-likelihood shows how close it gets to the uniform distribution over the patterns."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data and machine" columns={4}>
            <Select
              label="bars and stripes size"
              value={values.size}
              options={SIZES}
              onChange={(v) => set({ size: v })}
            />
            <NumberField
              label="hidden units"
              value={values.hidden}
              onChange={(v) => set({ hidden: v })}
              min={1}
              max={16}
              step={1}
              integer
              ladder={[4, 8, 12, 16]}
            />
            <NumberField
              label="Gibbs steps k"
              value={values.k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={50}
              step={1}
              integer
              ladder={[1, 5, 10]}
            />
            <Toggle
              label="persistent chains (PCD)"
              value={values.persistent}
              onChange={(v) => set({ persistent: v })}
            />
          </ControlPanel>
          <ControlPanel title="2 · training run" columns={3}>
            <NumberField
              label="epochs"
              value={values.epochs}
              onChange={(v) => set({ epochs: v })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[200, 500, 1000, 2000]}
            />
            <NumberField
              label="learning rate"
              value={values.rate}
              onChange={(v) => set({ rate: v })}
              min={1e-4}
              max={1}
              step={1e-4}
              log
              ladder={[0.01, 0.05, 0.1, 0.3]}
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
          <Player
            controller={playback}
            stamp={(i) => `checkpoint: epoch ${shots[Math.min(i, shots.length - 1)]?.epoch ?? 0}`}
          />
        </div>
      }
      readouts={[
        { label: 'epoch', value: shot ? String(shot.epoch) : '—' },
        { label: 'log-likelihood', value: shot ? fmt(ll[shot.epoch]) : '—' },
        { label: 'best possible', value: run ? fmt(run.bestLogLikelihood) : '—' },
      ]}
      caption="omai-engine's barsAndStripes (every pattern of whole rows or whole columns on, 14 for 3 × 3) and contrastiveDivergenceAlgorithm (CD-k or PCD-k, minibatches of 4, weights N(0, 0.1²)), in the page's worker. Left: the exact mean log-likelihood per epoch (rbmLogLikelihood, log Z summed over the 2ᴴ hidden states), against −log(number of patterns), the best any model can do. Middle: each hidden unit's weights to the pixels (diverging scale). Right: 16 samples after 200 Gibbs steps (rbmGibbs) from random images. Press Train; play the checkpoints."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1.1} build={buildLl} />
        <ResponsiveChart aspect={1.1} build={buildFields} />
        <ResponsiveChart aspect={1.1} build={buildSamples} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · Deep belief network ──────────────────────────────────────────────────────────────────────────────────────────

const DBN_SHAPES = {
  '32 → 16': [32, 16],
  '32 → 12': [32, 12],
  '64 → 16': [64, 16],
  '32': [32],
  '32 → 16 → 12': [32, 16, 12],
} as const
type DbnShape = keyof typeof DBN_SHAPES
const SHAPES: readonly { value: DbnShape; label: string }[] = (Object.keys(DBN_SHAPES) as DbnShape[]).map((k) => ({
  value: k,
  label: k,
}))

export function DbnSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    flip: 0.1,
    perClass: 30,
    shape: '32 → 16' as DbnShape,
    epochs: 150,
    rate: 0.1,
    k: 1,
    labels: 1,
    fineTune: 200,
    seed: 1,
  })
  const settings: DbnInput = {
    kind: 'dbn',
    layers: [...DBN_SHAPES[values.shape]],
    epochs: values.epochs,
    rate: values.rate,
    k: values.k,
    flip: values.flip,
    perClass: values.perClass,
    labelsPerClass: values.labels,
    fineTuneEpochs: values.fineTune,
    seed: values.seed,
  }
  const trained = useWorkerRun<DbnInput, DbnRun>(settings, (s) => s, createWorker)
  const run = trained.shown?.result ?? null
  const shots = run?.checkpoints ?? []
  const { playback, shot } = useShots(shots, run)
  const sizes = run?.sizes ?? [...DBN_SHAPES[values.shape]]
  const H1 = sizes[0] ?? 1
  const epochs = run?.input.epochs ?? values.epochs
  const fields = useMemo(() => {
    if (!shot) return null
    const img = new Float64Array(H1 * 35)
    for (let j = 0; j < H1; j++) for (let i = 0; i < 35; i++) img[j * 35 + i] = shot.weights[i * H1 + j] ?? 0
    return tiles(img, H1, 7, 5, 8)
  }, [shot, H1])
  const wMax = useMemo(() => (shot ? Math.max(...shot.weights.map(Math.abs)) || 1 : 1), [shot])
  const samples = useMemo(() => (shot ? tiles(shot.samples, shot.samples.length / 35, 7, 5, 8) : null), [shot])
  const tuneEpochs = run?.input.fineTuneEpochs ?? values.fineTune
  const ft = run?.fineTune ?? null

  const buildErr = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines(
                run.reconstructionError.map((e, l) => ({
                  name: `layer ${l + 1}`,
                  x: e.map((_, i) => i).slice(1),
                  y: e.slice(1),
                  colour: tab(t, l),
                })),
              ),
            ]
          : [lines([{ x: [0, epochs], y: [1, 1], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          title: run ? 'reconstruction error' : trained.running ? 'training…' : 'press Train to start',
          x: { label: 'epoch of the layer', limits: [0, epochs] },
          y: { label: 'reconstruction error (squared, per image)' },
        },
      ),
    [run, epochs, trained.running, t],
  )
  const buildFields = useCallback(
    (fig: Figure) => picture(fig, 'layer 1 receptive fields', fields, { diverging: wMax }),
    [fields, wMax],
  )
  const buildSamples = useCallback((fig: Figure) => picture(fig, 'samples (top-down)', samples, null), [samples])
  const buildTune = useCallback(
    (fig: Figure) =>
      cartesian(
        ft
          ? [
              lines([
                { name: 'DBN weights', x: ft.pretrained.map((_, i) => i), y: ft.pretrained, colour: tab(t, 0) },
                { name: 'random weights', x: ft.random.map((_, i) => i), y: ft.random, colour: tab(t, 1) },
              ]),
            ]
          : [lines([{ x: [0, Math.max(1, tuneEpochs)], y: [0, 0], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          title: 'fine-tune from few labels',
          x: { label: 'fine-tune epoch', limits: [0, Math.max(1, tuneEpochs)] },
          y: { label: 'test accuracy', limits: [0, 1] },
        },
      ),
    [ft, tuneEpochs, t],
  )
  const status = trained.running
    ? `${Math.round(100 * trained.progress)}% (${sizes.length} layers, then the fine-tune)`
    : run
      ? 'trained'
      : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A deep belief network, stacked one RBM at a time"
      purpose="Greedy layer-wise training fits an RBM to the data, then another RBM to the first one's hidden probabilities, and so on; the stack generates by Gibbs sampling in the top RBM and one directed pass down, and its weights are a starting point that lets a classifier learn digits from one label each."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · noisy digits" columns={2}>
            <NumberField
              label="pixel flip probability"
              value={values.flip}
              onChange={(v) => set({ flip: v })}
              min={0}
              max={0.3}
              step={0.01}
            />
            <NumberField
              label="images per digit"
              value={values.perClass}
              onChange={(v) => set({ perClass: v })}
              min={2}
              max={200}
              step={1}
              integer
              ladder={[10, 30, 100]}
            />
          </ControlPanel>
          <ControlPanel title="2 · stack" columns={4}>
            <Select label="hidden layers" value={values.shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
            <NumberField
              label="CD epochs per layer"
              value={values.epochs}
              onChange={(v) => set({ epochs: v })}
              min={1}
              max={5000}
              step={1}
              integer
              ladder={[50, 150, 400]}
            />
            <NumberField
              label="learning rate"
              value={values.rate}
              onChange={(v) => set({ rate: v })}
              min={1e-4}
              max={1}
              step={1e-4}
              log
              ladder={[0.03, 0.1, 0.3]}
            />
            <NumberField
              label="Gibbs steps k"
              value={values.k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={50}
              step={1}
              integer
              ladder={[1, 5]}
            />
          </ControlPanel>
          <ControlPanel title="3 · fine-tune" columns={3}>
            <NumberField
              label="labels per digit"
              value={values.labels}
              onChange={(v) => set({ labels: v })}
              min={1}
              max={20}
              step={1}
              integer
              ladder={[1, 2, 5]}
            />
            <NumberField
              label="Adam epochs"
              value={values.fineTune}
              onChange={(v) => set({ fineTune: v })}
              min={0}
              max={5000}
              step={1}
              integer
              ladder={[0, 100, 200, 500]}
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
          <Player
            controller={playback}
            stamp={(i) => {
              const c = shots[Math.min(i, shots.length - 1)]
              return c ? `layer ${c.layer + 1}, epoch ${c.epoch}` : 'layer 1, epoch 0'
            }}
          />
        </div>
      }
      readouts={[
        { label: 'checkpoint', value: shot ? `layer ${shot.layer + 1} of ${sizes.length}, epoch ${shot.epoch}` : '—' },
        {
          label: 'test accuracy (DBN init · random init)',
          value: ft ? `${fmt(ft.pretrained.at(-1))} · ${fmt(ft.random.at(-1))}` : '—',
        },
        { label: 'labelled · test images', value: ft ? `${ft.labelled} · ${ft.test}` : '—' },
      ]}
      caption="omai-engine's digitFont (5 × 7 glyphs, each pixel flipped with the chosen probability by keyed draws), in the page's worker: half the images, without labels, train each layer by contrastiveDivergenceAlgorithm (CD-k, minibatches of 10, weights N(0, 0.1²)) for the chosen epochs on the hidden probabilities of the layer below. Top left: each layer's reconstruction error over its own epochs (colour = layer). Top right: layer 1's receptive fields. Bottom left: 16 samples from the stack trained so far (200 Gibbs steps in the top RBM, then one pass down; pixel probabilities). Bottom right: the fine-tune, a sigmoid MLP with a softmax head trained by fit (Adam, step 0.01) on the chosen number of labels per digit, scored on the other half, from the DBN's weights (blue) and from random weights of the same scale (orange). Press Train; play the checkpoints."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.6} build={buildErr} />
        <ResponsiveChart aspect={1.6} build={buildFields} />
        <ResponsiveChart aspect={1.6} build={buildSamples} />
        <ResponsiveChart aspect={1.6} build={buildTune} />
      </div>
    </FigureFrame>
  )
}

// ── 3 · Hopfield ─────────────────────────────────────────────────────────────────────────────────────────────────────

/** The ten 5 × 7 digit glyphs as ±1, digit by digit, rows top to bottom. */
const GLYPHS = Float64Array.from(toFlat(digitFont()), (v) => 2 * v - 1)

/**
 * Asynchronous recall in sweeps over the units, one unit at a time in a random order: the state after each sweep (from
 * the cue) and its energy, until the network is stable or `sweeps` sweeps have run.
 */
function classicalRecall(memory: AssociativeMemory, cue: readonly number[], seed: number, sweeps = 20) {
  const states: number[][] = []
  const energies: number[] = []
  let converged = false
  const run = iterate(hopfieldRecallAlgorithm(memory, cue, { order: 'random' }), {
    seed,
    maxSteps: sweeps * memory.size,
  })
  for (const { t, state, status } of run) {
    if (t % memory.size === 0 || status !== undefined) {
      states.push([...state.state])
      energies.push(state.energy)
    }
    converged = status === 'converged'
  }
  return { states, energies, converged }
}

export function HopfieldSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ stored: 4, cue: 1, flip: 0.15, seed: 1, beta: 0.5 })
  const { stored, cue: cueDigit, flip, seed, beta } = values
  const n = Math.max(stored, Math.min(cueDigit + 1, 10))
  const X = useMemo(() => fromStorage(GLYPHS.slice(0, n * 35), [n, 35], 'float64'), [n])
  const recall = useMemo(() => {
    const memory = classicalMemory(hopfieldWeights(X))
    // The cue: the glyph with each pixel flipped with probability `flip`.
    const u = toFlat(new Generator(keyFromPath(seed, 'lab-hopfield-cue')).uniform([35]))
    const cue = Array.from(GLYPHS.subarray(cueDigit * 35, (cueDigit + 1) * 35), (v, i) => ((u[i] ?? 1) < flip ? -v : v))
    const classical = classicalRecall(memory, cue, seed)
    // One modern update, and its softmax weights over the stored patterns (the attention weights of the same update).
    const modern = {
      state: toFlat(modernHopfieldUpdate(X, cue, beta)),
      weights: toFlat(attention([cue], X, X, { scale: beta }).weights),
    }
    // The energy without its constant log(p)/β + M²/2 (M² = 35 for ±1 glyphs), as the readout has always shown it.
    const offset = Math.log(n) / beta + 35 / 2
    const energy = (s: readonly number[]) => item(modernHopfieldEnergy(X, s, beta)) - offset
    return { cue, classical, modern, modernEnergy: [energy(cue), energy(modern.state)] }
  }, [X, cueDigit, flip, seed, beta, n])

  const playback = usePlayback(recall.classical.states.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [recall, pause, seek])
  const sweep = Math.min(playback.frame, recall.classical.states.length - 1)
  const state0 = recall.classical.states[sweep] ?? recall.cue
  const ov = useMemo(() => toFlat(div(matmul(X, state0), 35)), [X, state0])
  const curve = useMemo(
    () => capacityCurve({ units: 35 * 2, maxPatterns: 20, trials: 6, flip, beta, seed }),
    [seed, flip, beta],
  )
  const pictures = useMemo(
    () => tiles(Float64Array.from([...recall.cue, ...state0, ...recall.modern.state]), 3, 7, 5, 3, (v) => (v + 1) / 2),
    [recall, state0],
  )

  const buildPictures = useCallback(
    (fig: Figure) => picture(fig, 'cue · classical recall · modern recall', pictures, null),
    [pictures],
  )
  const buildBars = useCallback(
    (fig: Figure) => {
      const left = Array.from({ length: n }, (_, i) => i - 0.2)
      const right = Array.from({ length: n }, (_, i) => i + 0.2)
      return cartesian(
        [
          histogram(left, {
            bins: left.flatMap((x) => [x - 0.175, x + 0.175]),
            weights: Array.from(ov),
            name: 'classical overlap',
            colour: tab(t, 0),
            opacity: 1,
          }),
          histogram(right, {
            bins: right.flatMap((x) => [x - 0.175, x + 0.175]),
            weights: Array.from(recall.modern.weights),
            name: 'modern weight',
            colour: tab(t, 1),
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          title: 'which memory',
          x: { label: 'stored digit', limits: [-0.5, n - 0.5], ticks: { interval: 1 } },
          y: { label: 'overlap / softmax weight', limits: [-1, 1] },
        },
      )
    },
    [n, ov, recall, t],
  )
  const buildCapacity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'classical',
              x: curve.patterns,
              y: curve.classical.map((v) => Math.max(0, v)),
              colour: tab(t, 0),
              markers: true,
            },
            {
              name: 'modern',
              x: curve.patterns,
              y: curve.modern.map((v) => Math.max(0, v)),
              colour: tab(t, 1),
              markers: true,
            },
            { name: '0.14 N', x: [0.138 * 70, 0.138 * 70], y: [0, 1], colour: t.fg, width: 1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'capacity',
          x: { label: 'random patterns stored (70 units)', limits: [1, 20] },
          y: { label: 'final overlap with the cued pattern', limits: [0, 1] },
        },
      ),
    [curve, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hopfield networks: classical and modern"
      purpose="A classical Hopfield network stores patterns in Hebbian weights and recalls by sign updates that never raise its energy, but only up to about 0.14 patterns per unit; the modern network's update, one softmax-weighted average of the stored patterns, is attention, and recalls far past that."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · memory" columns={4}>
            <NumberField
              label="digits stored (0 …)"
              value={stored}
              onChange={(v) => set({ stored: v })}
              min={1}
              max={10}
              step={1}
              integer
              ladder={[2, 4, 7, 10]}
            />
            <NumberField
              label="cued digit"
              value={cueDigit}
              onChange={(v) => set({ cue: v })}
              min={0}
              max={9}
              step={1}
              integer
            />
            <NumberField
              label="cue noise (flip probability)"
              value={flip}
              onChange={(v) => set({ flip: v })}
              min={0}
              max={0.5}
              step={0.01}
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
          <ControlPanel title="2 · modern network" columns={1}>
            <NumberField
              label="inverse temperature β"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0.01}
              max={10}
              step={0.01}
              log
              ladder={[0.05, 0.1, 0.5, 2]}
            />
          </ControlPanel>
          <Player controller={playback} stamp={(i) => `classical sweep ${i}`} />
        </div>
      }
      readouts={[
        { label: 'classical: energy', value: fmt(recall.classical.energies[sweep]) },
        { label: 'classical: overlap with the cued digit', value: fmt(ov[cueDigit]) },
        { label: 'classical: converged', value: recall.classical.converged ? 'yes' : 'no' },
        { label: 'modern: weight on the cued digit', value: fmt(recall.modern.weights[cueDigit]) },
        {
          label: 'modern: energy before → after',
          value: `${fmt(recall.modernEnergy[0])} → ${fmt(recall.modernEnergy[1])}`,
        },
      ]}
      caption="omai-engine's digitFont as ±1 patterns of 35 pixels; the first digits are stored (the cued digit is always among them). Left: the noisy cue, the classical network's state at the chosen sweep (hopfieldWeights, hopfieldRecallAlgorithm: asynchronous updates in random order) and the modern network's one-step result (modernHopfieldUpdate). Middle: overlaps of the classical state with each stored digit (blue) and the modern softmax weights (orange, the attention weights of the same update). Right: the capacity curve on random patterns of 70 units (6 trials per load): classical recall breaks down near 0.14 × 70 ≈ 10 patterns, the modern update holds. Digit glyphs overlap strongly (they are not random), so the classical network fails much earlier on them."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={17 / 7} build={buildPictures} />
        <ResponsiveChart aspect={1.2} build={buildBars} />
        <ResponsiveChart aspect={1.2} build={buildCapacity} />
      </div>
    </FigureFrame>
  )
}
