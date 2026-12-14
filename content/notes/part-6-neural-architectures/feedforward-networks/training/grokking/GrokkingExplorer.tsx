import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useColourMode,
  useJob,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { ModularOperation } from 'omai-engine/datasets'
import { contentStage } from '@/workers/stage'
import type { GrokkingInput, GrokkingRun } from '../_shared/grokking-run'

const OPERATIONS: { value: ModularOperation; label: string }[] = [
  { value: '+', label: 'Addition ($a + b \\bmod p$)' },
  { value: '-', label: 'Subtraction ($a - b \\bmod p$)' },
  { value: '*', label: 'Multiplication ($a \\times b \\bmod p$)' },
  { value: '/', label: 'Division ($a \\div b \\bmod p$)' },
]

/**
 * Coordinates of every residue's embedding in the plane of frequency k's cosine and sine components: the directions in
 * embedding space that the residues' cos(2πka/p) and sin(2πka/p) pick out, made orthonormal.
 */
function circleOf(embedding: readonly number[], p: number, d: number, k: number): { x: number[]; y: number[] } {
  const coef = (f: (a: number) => number) => {
    const v = new Float64Array(d)
    for (let a = 0; a < p; a++) for (let j = 0; j < d; j++) v[j] = (v[j] ?? 0) + f(a) * (embedding[a * d + j] ?? 0)
    return v
  }
  const c = coef((a) => Math.cos((2 * Math.PI * k * a) / p))
  const s = coef((a) => Math.sin((2 * Math.PI * k * a) / p))
  const dot = (u: ArrayLike<number>, v: ArrayLike<number>) => {
    let acc = 0
    for (let j = 0; j < d; j++) acc += (u[j] ?? 0) * (v[j] ?? 0)
    return acc
  }
  const nc = Math.sqrt(dot(c, c)) || 1
  const u1 = c.map((x) => x / nc)
  const r = s.map((x, j) => x - dot(s, u1) * (u1[j] ?? 0))
  const nr = Math.sqrt(dot(r, r)) || 1
  const u2 = r.map((x) => x / nr)
  const x: number[] = []
  const y: number[] = []
  for (let a = 0; a < p; a++) {
    const row = embedding.slice(a * d, (a + 1) * d)
    x.push(dot(row, u1))
    y.push(dot(row, u2))
  }
  return { x, y }
}

const STEPS = 1200

export function GrokkingExplorer() {
  const tokens = useTokens()
  const mode = useColourMode()
  const [op, setOp] = useState<ModularOperation>('+')
  const [p, setP] = useState(31)
  const [fraction, setFraction] = useState(0.5)
  const [weightDecay, setWeightDecay] = useState(2)

  // The run trains in the stage worker; the figure keeps the last finished run while a new one trains.
  const input = useMemo(
    (): GrokkingInput => ({
      p,
      op,
      fraction,
      weightDecay,
      width: 128,
      embed: 32,
      steps: STEPS,
      stepSize: 0.01,
      recordEvery: 10,
      checkpointEvery: 40,
      seed: 42,
    }),
    [p, op, fraction, weightDecay],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, GrokkingRun>({
        name: 'training',
        module: 'training/_shared/grokking-run',
        fn: 'train',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<GrokkingRun>({ stages, inputs: [input] })
  const [last, setLast] = useState<GrokkingRun | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : ''

  // One walk-through over the checkpoints, back at the start for every new run.
  const count = Math.max(1, run?.checkpoints.length ?? 0)
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const cp = run?.checkpoints[Math.min(playback.frame, count - 1)]
  const P = run?.p ?? p

  // The curves up to the checkpoint played.
  const curves = useMemo(() => {
    const c = run?.curves
    if (!c || !cp) return null
    const n = c.steps.findIndex((s) => s > cp.step)
    const upTo = n < 0 ? c.steps.length : n
    const cut = (v: number[]) => v.slice(0, upTo)
    return {
      steps: cut(c.steps),
      trainAccuracy: cut(c.trainAccuracy),
      testAccuracy: cut(c.testAccuracy),
      trainLoss: cut(c.trainLoss),
      testLoss: cut(c.testLoss),
      weightNorm: cut(c.weightNorm),
    }
  }, [run, cp])
  const circle = useMemo(() => (run && cp ? circleOf(cp.embedding, run.p, run.embed, 1) : { x: [], y: [] }), [run, cp])
  const table = useMemo(
    () => (cp ? Array.from({ length: P }, (_, r) => cp.table.slice(r * P, (r + 1) * P)) : []),
    [cp, P],
  )
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )

  const lastOf = (v: number[] | undefined) => v?.[v.length - 1] ?? 0
  const trainAcc = lastOf(curves?.trainAccuracy)
  const testAcc = lastOf(curves?.testAccuracy)
  const trainLoss = lastOf(curves?.trainLoss)
  const testLoss = lastOf(curves?.testLoss)
  const normVal = lastOf(curves?.weightNorm)

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        curves
          ? [
              lines([
                { name: 'train accuracy', x: curves.steps, y: curves.trainAccuracy, colour: tokens.tab0 },
                {
                  name: 'test accuracy (generalization)',
                  x: curves.steps,
                  y: curves.testAccuracy,
                  colour: tokens.tab1,
                  width: 2.5,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'optimization step', limits: [0, run?.steps ?? STEPS] },
          y: { label: 'accuracy', limits: [0, 1.05] },
        },
      ),
    [curves, run, tokens],
  )
  const buildCircle = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'residue embeddings', ...circle, colour: tokens.tab2, size: 8 }])], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'Fourier cosine component' },
        y: { label: 'Fourier sine component' },
      }),
    [circle, tokens],
  )
  const buildTable = useCallback(
    (fig: Figure) => {
      const coords = Array.from({ length: P }, (_, i) => i)
      return cartesian(
        table.length > 0
          ? [
              heatmap(table, {
                x: coords,
                y: coords,
                smooth: 'cells',
                ramp,
                range: [0, P - 1],
                label: 'predicted answer',
              }),
            ]
          : [],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'operand $a$', limits: [-0.5, P - 0.5] },
          y: { label: 'operand $b$', limits: [-0.5, P - 0.5] },
        },
      )
    },
    [table, ramp, P],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Grokking: Generalization Beyond Overfitting on Modular Arithmetic"
      purpose="Under weight decay, neural networks fitting modular arithmetic first memorize the training set (training accuracy hits 100%), before suddenly discovering the periodic Fourier solution thousands of steps later."
      playback={playback}
      caption={`Top: train accuracy (blue) and test accuracy (orange) over the optimisation steps. Train accuracy reaches 100% within the first 100 steps while test accuracy stays near chance, $1/p$. Under AdamW weight decay the weight norm (readout) shrinks slowly, and test accuracy then jumps to 100%. Bottom left: the residue embeddings projected onto the plane of the frequency-1 Fourier cosine and sine components. Bottom right: the network's answer for every pair of operands $a$ and $b$. Press play to step through the checkpoints from step 0.${status ? ` (${status})` : ''}`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Task Parameters" columns={4} collapsible={false}>
            <Select label="Modular Operation" value={op} onChange={setOp} options={OPERATIONS} />
            <NumberField
              label="Modulus $p$ (prime)"
              value={p}
              onChange={setP}
              min={17}
              max={43}
              step={2}
              integer
              ladder={[23, 31, 37, 43]}
            />
            <NumberField
              label="Training Fraction"
              value={fraction}
              onChange={setFraction}
              min={0.3}
              max={0.8}
              step={0.05}
            />
            <NumberField
              label="Weight Decay $\lambda$"
              value={weightDecay}
              onChange={setWeightDecay}
              min={0}
              max={5}
              step={0.5}
              ladder={[0, 0.5, 1, 2, 4]}
            />
          </ControlPanel>
          <Player
            controller={playback}
            stamp={(f) => (run ? `step ${run.checkpoints[f]?.step ?? 0}` : status || 'training…')}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: cp && run ? `${cp.step} / ${run.steps}` : '…' },
        { label: 'train accuracy', value: formatNumber(trainAcc) },
        { label: 'test accuracy', value: formatNumber(testAcc) },
        { label: 'train loss', value: formatNumber(trainLoss) },
        { label: 'test loss', value: formatNumber(testLoss) },
        { label: 'weight norm $\\lVert \\theta \\rVert_2$', value: formatNumber(normVal) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 240} narrowAspect={350 / 240} build={buildCurves} />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={360 / 220} narrowAspect={350 / 220} build={buildCircle} />
          <ResponsiveChart className="min-w-0" aspect={360 / 220} narrowAspect={350 / 220} build={buildTable} />
        </div>
      </div>
    </FigureFrame>
  )
}
