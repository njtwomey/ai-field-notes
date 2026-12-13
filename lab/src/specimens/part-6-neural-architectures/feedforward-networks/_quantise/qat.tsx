/**
 * "Quantisation-aware training": a run in the page's worker (`qat-run.ts`, composed from omai-engine's `mlp`,
 * `quantParams` and `fakeQuantise`). A small MLP is trained in floating point, then at each bit width its weights are
 * either rounded once (post-training quantisation) or fine-tuned with fake-quantised weights and the straight-through
 * estimator before rounding. The player walks one bit width's fine-tuning: its quantised loss, and the weights in units
 * of their layer's step against the integer levels.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram, lines, points, referenceLines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import { MLP_DATA, type MlpDataName } from '../../_shared/mlp-run'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import { BITS, type QatRun, type QatRunInput } from './qat-run'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v) : '—')
const pct = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? `${Math.round(100 * v)}%` : '—')
const createWorker = () => new Worker(new URL('./qat.worker.ts', import.meta.url), { type: 'module' })
const DATA_OPTIONS = (Object.keys(MLP_DATA) as MlpDataName[]).map((value) => ({ value, label: MLP_DATA[value].label }))
const BIT_OPTIONS = BITS.map((b) => ({ value: b as number, label: String(b) }))
const BINS_PER_STEP = 8

export function QatSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    data: 'spirals' as MlpDataName,
    n: MLP_DATA.spirals.n,
    noise: MLP_DATA.spirals.noise,
    width: 24,
    depth: 2,
    steps: 1500,
    stepSize: 0.01,
    qatSteps: 300,
    qatStepSize: 0.003,
    seed: 0,
    bits: 4,
  })
  const settings: QatRunInput = {
    data: { name: v.data, n: v.n, noise: v.noise },
    width: v.width,
    depth: v.depth,
    steps: v.steps,
    stepSize: v.stepSize,
    qatSteps: v.qatSteps,
    qatStepSize: v.qatStepSize,
    seed: v.seed,
  }
  const trained = useWorkerRun<QatRunInput, QatRun>(settings, (s) => s, createWorker)
  const r = trained.shown?.result ?? null
  const results = r?.results ?? []
  const shown = results.find((b) => b.bits === v.bits) ?? null
  const shots = shown?.shots ?? []
  // A new run or bit width opens its fine-tuning at step 0.
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [shown, pause, seek])
  const shot = shots[Math.min(playback.frame, Math.max(0, shots.length - 1))]
  const at = shown && shot ? shown.step.indexOf(shot.step) : -1
  const hist = useMemo(() => {
    if (!shot) return null
    const lo = Math.floor(Math.min(...shot.units)) - 0.5
    const hi = Math.ceil(Math.max(...shot.units)) + 0.5
    return {
      units: shot.units,
      range: [lo, hi] as [number, number],
      bins: Math.max(1, Math.round((hi - lo) * BINS_PER_STEP)),
    }
  }, [shot])
  const qmin = shown?.qmin ?? -(2 ** (v.bits - 1))
  const qmax = shown?.qmax ?? 2 ** (v.bits - 1) - 1
  const finished = results.filter((b) => Number.isFinite(b.qat))
  const total = v.steps + BITS.length * v.qatSteps

  const buildFloat = useCallback(
    (fig: Figure) =>
      cartesian(r ? [lines([{ name: 'loss', x: r.step, y: r.loss, colour: slot(t, 0), width: 2 }])] : [], {
        figure: fig,
        legend: false,
        title: 'floating-point training',
        x: { label: 'float Adam step' },
        y: { label: 'training loss', scale: 'log' },
      }),
    [r, t],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (r && Number.isFinite(r.accuracy))
        layers.push(referenceLines({ y: [{ value: r.accuracy, label: 'floating point' }] }, { dash: 'dashed' }))
      layers.push(
        lines([
          {
            name: 'PTQ (round once)',
            x: finished.map((b) => b.bits),
            y: finished.map((b) => b.ptq),
            colour: slot(t, 0),
            width: 2,
            markers: true,
          },
          {
            name: 'QAT (fine-tune, then round)',
            x: finished.map((b) => b.bits),
            y: finished.map((b) => b.qat),
            colour: slot(t, 1),
            width: 2,
            markers: true,
          },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        title: 'accuracy after quantisation',
        x: { label: 'bits b', limits: [1.5, 6.5], ticks: { interval: 1 } },
        y: { label: 'training accuracy', limits: [0.4, 1.02] },
      })
    },
    [r, finished, t],
  )
  const buildQat = useCallback(
    (fig: Figure) => {
      const others = results
        .filter((b) => b.bits !== v.bits)
        .map((b) => ({
          name: 'other bit widths',
          x: b.step,
          y: b.loss,
          colour: t.muted,
          width: 1,
        }))
      const layers: Layer[] = [
        lines([
          ...others,
          ...(shown ? [{ name: `${v.bits} bits`, x: shown.step, y: shown.loss, colour: slot(t, 1), width: 2 }] : []),
        ]),
      ]
      if (shown && at >= 0)
        layers.push(
          points([{ name: 'now', x: [shown.step[at] ?? 0], y: [shown.loss[at] ?? 0], colour: slot(t, 1), size: 9 }]),
        )
      return cartesian(layers, {
        figure: fig,
        title: 'QAT fine-tuning',
        x: { label: 'QAT step' },
        y: { label: 'loss of the quantised network', scale: 'log' },
      })
    },
    [results, shown, at, v.bits, t],
  )
  const buildWeights = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (hist) {
        layers.push(
          referenceLines(
            { x: Array.from({ length: qmax - qmin + 1 }, (_, k) => qmin + k) },
            { colour: t.fgSecondary, dash: 'dashed' },
          ),
        )
        layers.push(
          histogram(hist.units, {
            bins: hist.bins,
            range: hist.range,
            colour: slot(t, 1),
            opacity: 0.7,
            name: 'weights',
          }),
        )
      }
      return cartesian(layers, {
        figure: fig,
        legend: false,
        title: `weights against the ${v.bits}-bit levels`,
        x: { label: 'weight / layer step s', ...(hist ? { limits: hist.range } : {}) },
        y: { label: 'weights' },
      })
    },
    [hist, qmin, qmax, v.bits, t],
  )
  const status = trained.running
    ? `${Math.round(trained.progress * total)} / ${total} steps`
    : r
      ? `${r.input.steps} float steps and ${r.input.qatSteps} QAT steps at each of ${BITS.length} bit widths`
      : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quantisation-aware training"
      purpose="Rounding a trained network's weights to a few bits (post-training quantisation) moves them off the minimum the network was trained to. Quantisation-aware training fine-tunes through the rounding: the forward pass uses quantised weights, and the straight-through estimator passes the gradient to the floating-point weights underneath as if rounding were the identity."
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
          <ControlPanel title="2 · network and training" columns={4}>
            <NumberField
              label="hidden units"
              value={v.width}
              onChange={(width) => set({ width })}
              min={2}
              max={64}
              step={1}
              integer
              ladder={[8, 16, 24, 32]}
            />
            <NumberField
              label="hidden layers"
              value={v.depth}
              onChange={(depth) => set({ depth })}
              min={1}
              max={4}
              step={1}
              integer
              ladder={[1, 2, 3]}
            />
            <NumberField
              label="float Adam steps"
              value={v.steps}
              onChange={(steps) => set({ steps })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[500, 1500, 3000]}
            />
            <NumberField
              label="float Adam η"
              value={v.stepSize}
              onChange={(stepSize) => set({ stepSize })}
              min={1e-4}
              max={1}
              step={1e-4}
              log
              ladder={[0.003, 0.01, 0.03]}
            />
            <NumberField
              label="QAT steps per bit width"
              value={v.qatSteps}
              onChange={(qatSteps) => set({ qatSteps })}
              min={1}
              max={5000}
              step={1}
              integer
              ladder={[100, 300, 1000]}
            />
            <NumberField
              label="QAT Adam η"
              value={v.qatStepSize}
              onChange={(qatStepSize) => set({ qatStepSize })}
              min={1e-4}
              max={1}
              step={1e-4}
              log
              ladder={[0.001, 0.003, 0.01]}
            />
            <NumberField
              label="seed"
              value={v.seed}
              onChange={(seed) => set({ seed })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="3 · bit width shown">
            <Choice label="bits" value={v.bits} options={BIT_OPTIONS} onChange={(bits) => set({ bits })} />
          </ControlPanel>
          <TrainBar run={trained} status={status} />
          {shots.length > 0 && (
            <Player
              controller={playback}
              stamp={(k) => `4 · QAT step ${shots[Math.min(k, shots.length - 1)]?.step ?? 0}`}
            />
          )}
        </div>
      }
      readouts={[
        { label: 'float accuracy', value: pct(r?.accuracy) },
        { label: `PTQ accuracy (${v.bits} bits)`, value: pct(shown?.ptq) },
        { label: `QAT accuracy (${v.bits} bits)`, value: pct(shown?.qat) },
        { label: 'integer levels', value: `${qmin} … ${qmax}` },
        { label: 'quantised loss at this step', value: shown && at >= 0 ? fmt(shown.loss[at]) : '—' },
      ]}
      caption="Press Train: the worker trains a ReLU MLP in floating point by full-batch Adam (top left), then, for each bit width b from 2 to 6, rounds every weight matrix once to b-bit signed integers with one symmetric scale per matrix (PTQ, omai-engine quantParams), and separately fine-tunes the trained network with fake-quantised weights (QAT, fakeQuantise, whose gradient is the straight-through estimator) before rounding it the same way. Top right: training accuracy against bits; the dashed line is floating point. Bottom left: the loss of the quantised network during QAT fine-tuning at every bit width (the chosen one in colour); step 0 is the PTQ network. Bottom right: every weight divided by its layer's step s at the player's step; the dashed lines are the integer levels the weights round to. Choose the bit width shown, then play or step through its fine-tuning. Biases stay in floating point, and activations are not quantised."
    >
      {r ? (
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1.6} build={buildFloat} />
          <ResponsiveChart aspect={1.6} build={buildAccuracy} />
          <ResponsiveChart aspect={1.6} build={buildQat} />
          <ResponsiveChart aspect={1.6} build={buildWeights} />
        </div>
      ) : (
        <div className="py-6 text-center text-sm text-muted-foreground">
          {trained.running
            ? 'Training: the floating-point network first, then PTQ and QAT at each bit width.'
            : 'Press Train: the floating-point network is trained first, then PTQ and QAT at each bit width.'}
        </div>
      )}
    </FigureFrame>
  )
}
