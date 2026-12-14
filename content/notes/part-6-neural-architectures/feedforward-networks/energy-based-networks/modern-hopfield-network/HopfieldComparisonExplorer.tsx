import { type ReactNode, useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { digitFont } from 'omai-engine/datasets'
import { attention } from 'omai-engine/nn'
import {
  type AssociativeMemory,
  classicalMemory,
  hopfieldRecallAlgorithm,
  hopfieldWeights,
  modernHopfieldEnergy,
  modernHopfieldUpdate,
} from 'omai-engine/nn/blocks'
import { Generator, keyFromPath } from 'omai-engine/random'
import { div, fromStorage, item, matmul, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { capacityCurve } from './capacity'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

/** The ten 5 × 7 digit glyphs as ±1, digit by digit, rows top to bottom. */
const GLYPHS = Float64Array.from(toFlat(digitFont()), (v) => 2 * v - 1)

/** Images of h × w pixels laid out horizontally with a 1-pixel gap. */
function tiles(images: ArrayLike<number>, count: number, h: number, w: number, cols: number, map = (v: number) => v) {
  const r = Math.ceil(count / cols)
  const H = r * (h + 1) - 1
  const W = cols * (w + 1) - 1
  const out = Array.from({ length: H }, () => new Array<number>(W).fill(NaN))
  for (let k = 0; k < count; k++) {
    const R = Math.floor(k / cols)
    const C = k % cols
    for (let i = 0; i < h; i++) {
      for (let j = 0; j < w; j++) {
        out[H - 1 - (R * (h + 1) + i)][C * (w + 1) + j] = map(images[k * h * w + i * w + j])
      }
    }
  }
  return { z: out, x: Array.from({ length: W }, (_, j) => j), y: Array.from({ length: H }, (_, i) => i) }
}

/**
 * Asynchronous recall in sweeps over the units, one unit at a time in order: the state after each sweep (from the
 * cue) and its energy, until the network is stable or `sweeps` sweeps have run.
 */
function classicalRecall(memory: AssociativeMemory, cue: readonly number[], sweeps = 20) {
  const states: number[][] = []
  const energies: number[] = []
  let converged = false
  const run = iterate(hopfieldRecallAlgorithm(memory, cue), { seed: 0, maxSteps: sweeps * memory.size })
  for (const { t, state, status } of run) {
    if (t % memory.size === 0 || status !== undefined) {
      states.push([...state.state])
      energies.push(state.energy)
    }
    converged = status === 'converged'
  }
  return { states, energies, converged }
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <span className="text-xs text-muted-foreground">{title}</span>
      {children}
    </div>
  )
}

export function HopfieldComparisonExplorer() {
  const tk = useTokens()
  const { values: p, set } = useParams({ stored: 4, cueDigit: 1, flip: 0.15, beta: 0.5 })
  const { stored, cueDigit, flip, beta } = p

  const seed = 1
  const n = Math.max(stored, Math.min(cueDigit + 1, 10))
  const X = useMemo(() => fromStorage(GLYPHS.slice(0, n * 35), [n, 35], 'float64'), [n])

  const recall = useMemo(() => {
    const memory = classicalMemory(hopfieldWeights(X))
    // The cue: the glyph with each pixel flipped with probability `flip`.
    const u = toFlat(new Generator(keyFromPath(0, 'cue', seed)).uniform([35]))
    const cue = Array.from(GLYPHS.subarray(cueDigit * 35, (cueDigit + 1) * 35), (v, i) => (u[i] < flip ? -v : v))
    const classical = classicalRecall(memory, cue)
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

  const pb = usePlayback(recall.classical.states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [recall, pause, seek])
  const currentSweep = Math.min(pb.frame, recall.classical.states.length - 1)
  const state0 = recall.classical.states[currentSweep]
  const ov = useMemo(() => toFlat(div(matmul(X, state0), 35)), [X, state0])

  const curve = useMemo(
    () => capacityCurve(seed, { units: 70, maxPatterns: 20, trials: 5, flip, beta }),
    [seed, flip, beta],
  )

  const pictures = useMemo(
    () => tiles(Float64Array.from([...recall.cue, ...state0, ...recall.modern.state]), 3, 7, 5, 3, (v) => (v + 1) / 2),
    [recall, state0],
  )
  const surface = useMemo(
    () =>
      heatmap(pictures.z, {
        x: pictures.x,
        y: pictures.y,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [0, 1],
        label: 'pixel',
        colourBar: false,
      }),
    [pictures],
  )
  const buildPictures = useCallback(
    (fig: Figure) =>
      cartesian([surface], {
        // No axes are drawn, so the figure keeps no padding for them: the pictures fill the chart.
        figure: { ...fig, padding: { top: 0, right: 0, bottom: 0, left: 0 } },
        aspect: 'equal',
        legend: false,
        x: {
          label: 'cue · classical · modern',
          limits: [-0.5, pictures.x.length - 0.5],
          show: false,
          splitLine: false,
        },
        y: { limits: [-0.5, pictures.y.length - 0.5], show: false, splitLine: false },
      }),
    [surface, pictures],
  )

  const digits = useMemo(() => Array.from({ length: n }, (_, i) => i), [n])
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            {
              x: digits.map((i) => i - 0.2),
              height: Array.from(ov),
              width: 0.35,
              name: 'classical overlap',
              colour: tk.tab0,
              opacity: 1,
            },
          ]),
          columns([
            {
              x: digits.map((i) => i + 0.2),
              height: Array.from(recall.modern.weights),
              width: 0.35,
              name: 'modern attention weight',
              colour: tk.tab1,
              opacity: 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'stored digit', limits: [-0.5, n - 0.5], ticks: { interval: 1 } },
          y: { label: 'overlap / softmax weight', limits: [-1, 1] },
        },
      ),
    [digits, ov, recall, n, tk],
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
              colour: tk.tab0,
              markers: true,
            },
            {
              name: 'modern',
              x: curve.patterns,
              y: curve.modern.map((v) => Math.max(0, v)),
              colour: tk.tab1,
              markers: true,
            },
            {
              name: '$0.138N$',
              x: [0.138 * 70, 0.138 * 70],
              y: [0, 1],
              colour: tk.fg,
              width: 1,
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'random patterns stored (70 units)', limits: [1, 20] },
          y: { label: 'final overlap with cue', limits: [0, 1] },
        },
      ),
    [curve, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Classical vs modern Hopfield network recall and capacity"
      purpose="A classical Hopfield network stores patterns in Hebbian weights and recalls through asynchronous sign updates, but fails past ~0.138N patterns per unit. Modern continuous Hopfield networks update via softmax-weighted attention, recalling far past that threshold in a single step."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={4} collapsible={false}>
            <NumberField
              label="Stored digits"
              value={stored}
              onChange={(v) => set({ stored: v })}
              min={2}
              max={10}
              step={1}
              integer
              ladder={[2, 4, 7, 10]}
            />
            <NumberField
              label="Cued digit"
              value={cueDigit}
              onChange={(d) => set({ cueDigit: Math.max(0, Math.min(9, d)) })}
              min={0}
              max={9}
              step={1}
              integer
              ladder={[0, 1, 4, 7]}
            />
            <NumberField
              label="Noise flip prob"
              value={flip}
              onChange={(v) => set({ flip: v })}
              min={0}
              max={0.5}
              step={0.05}
              ladder={[0.05, 0.15, 0.3]}
            />
            <NumberField
              label="Inverse temp $\beta$"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0.05}
              max={5}
              step={0.1}
              ladder={[0.1, 0.5, 1.0, 2.0]}
            />
          </ControlPanel>
          <Player controller={pb} stamp={(k) => 'Classical sweeps ' + k} />
        </div>
      }
      readouts={[
        { label: 'Classical energy', value: fmt(recall.classical.energies[currentSweep]) },
        { label: 'Classical overlap', value: fmt(ov[cueDigit] ?? NaN) },
        { label: 'Classical converged', value: recall.classical.converged ? 'yes' : 'no' },
        { label: 'Modern attention weight', value: fmt(recall.modern.weights[cueDigit] ?? NaN) },
        {
          label: 'Modern energy before → after',
          value: fmt(recall.modernEnergy[0]) + ' → ' + fmt(recall.modernEnergy[1]),
        },
      ]}
      caption="Left: corrupted cue, classical network state after asynchronous sweeps, and modern network result after one softmax attention update. Middle: overlap with stored digits vs modern attention weights. Right: capacity on random patterns of 70 units showing the classical 0.138N limit vs modern robust recall."
    >
      <div className="grid gap-4 md:grid-cols-3">
        <Panel title="cue · classical recall · modern recall">
          <div role="img" aria-label="The cue, the classical recall and the modern recall as 5 by 7 images">
            <ResponsiveChart className="min-w-0" aspect={17 / 7} build={buildPictures} />
          </div>
        </Panel>
        <Panel title="memory overlap & attention">
          <ResponsiveChart className="min-w-0" aspect={1.2} build={buildBars} />
        </Panel>
        <Panel title="capacity breakdown">
          <ResponsiveChart className="min-w-0" aspect={1.2} build={buildCapacity} />
        </Panel>
      </div>
    </FigureFrame>
  )
}
