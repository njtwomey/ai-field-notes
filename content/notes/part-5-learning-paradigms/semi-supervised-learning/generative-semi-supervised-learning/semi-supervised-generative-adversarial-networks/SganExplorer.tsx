import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, contours, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cellShapes, grid, gridRows, labelPerClass, percent, pointsOf } from '../_shared/figure-helpers'
import type { SganCheckpoint, SganInput } from './sgan.stage'

const BOX = { x: [-1.5, 2.5] as const, y: [-1, 1.5] as const }
const GRID = grid(BOX.x, BOX.y, 51, 33)
const SHOWN = 150
const EVERY = 10

const SOURCES = [
  { value: 'feature-matching', label: 'generator trained by feature matching' },
  { value: 'non-saturating', label: 'generator trained by the non-saturating GAN loss' },
  { value: 'complement', label: 'complement generator: uniform, away from the data' },
  { value: 'none', label: 'no generated points: labels only' },
] as const
type Source = (typeof SOURCES)[number]['value']

const NONE: SganCheckpoint[] = []

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A training run of the semi-supervised GAN in the site's stage worker. */
function useSganRun(input: SganInput) {
  const stages = useMemo(
    () => [
      contentStage<undefined, SganCheckpoint[]>({
        name: 'training',
        module: 'semi-supervised-generative-adversarial-networks/sgan',
        fn: 'trainSgan',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SganCheckpoint[]>({ stages, inputs: [stages] })
  const checkpoints = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  return { job, checkpoints }
}

/** A circle of radius r around a centre, as a closed polyline. */
function circle(c: readonly [number, number], r: number) {
  const t = Array.from({ length: 49 }, (_, k) => (2 * Math.PI * k) / 48)
  return { x: t.map((a) => c[0] + r * Math.cos(a)), y: t.map((a) => c[1] + r * Math.sin(a)) }
}

/**
 * A semi-supervised GAN on two moons with a few labels: the K + 1 regions of the discriminator, the generated points,
 * and the accuracy against the same classifier trained on the labels alone, for three sources of generated points.
 */
export function SganExplorer() {
  const { values: state, set } = useParams({
    source: 'feature-matching' as Source,
    perClass: 4,
    radius: 0.25,
    steps: 500,
    rate: 0.003,
    seed: 1,
  })
  const { source, perClass, radius, steps, rate, seed } = state
  const t = useTokens()

  const problem = useMemo(() => {
    const d = generate(moons, { knobs: { n: 200, noise: 0.1 }, key: keyFromPath(0, seed, 'gssl-sgan', 'moons') }).data
    const rows = toArray(d.x) as number[][]
    const y = toFlat(d.y)
    const sp = labelPerClass(y, perClass, keyFromPath(0, seed, 'gssl-sgan', 'split'))
    // Labelled points keep their class; unlabelled point i of class c is marked −1 − c.
    const cls = y.map((c, i) => (sp.labels[i] >= 0 ? c : -1 - c))
    return { rows, y, sp, cls }
  }, [seed, perClass])

  // The radius matters only to the complement generator, so other runs do not restart when it moves.
  const r = source === 'complement' ? radius : 0
  const base = useMemo(
    () => ({
      labelledX: problem.sp.labelled.map((i) => problem.rows[i]),
      labelledY: problem.sp.labelled.map((i) => problem.y[i]),
      unlabelledX: problem.sp.unlabelled.map((i) => problem.rows[i]),
      truth: problem.sp.unlabelled.map((i) => problem.y[i]),
      avoid: problem.rows,
      box: BOX,
      steps,
      rate,
      seed,
      grid: GRID.points,
      shown: SHOWN,
      every: EVERY,
    }),
    [problem, steps, rate, seed],
  )
  const input = useMemo<SganInput>(() => ({ ...base, source, radius: r }), [base, source, r])
  const baseInput = useMemo<SganInput>(() => ({ ...base, source: 'none', radius: 0 }), [base])
  const run = useSganRun(input)
  const baseline = useSganRun(baseInput)
  const training = run.job.phase === 'running'

  const count = Math.max(1, run.checkpoints.length)
  const walk = usePlayback(count, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [run.checkpoints, pause, seek])
  const at = Math.min(walk.frame, count - 1)
  const cp = run.checkpoints[at]
  const baseCp = baseline.checkpoints[Math.min(at, baseline.checkpoints.length - 1)]

  const centre: [number, number] = [problem.rows[0][0], problem.rows[0][1]]
  const rim = circle(centre, radius)
  const regions = useMemo(() => {
    if (!cp) return []
    const styles = {
      0: { name: 'class 0', colour: t.tab0, opacity: training ? 0.15 : 0.35 },
      1: { name: 'class 1', colour: t.tab1, opacity: training ? 0.15 : 0.35 },
      2: { name: 'generated', colour: t.tab2, opacity: training ? 0.15 : 0.35 },
    }
    // Region boundaries: the half level of each region's indicator.
    const edges = [0, 1, 2].map((k) =>
      contours(
        gridRows(cp.regions, GRID, (v) => (v === k ? 1 : 0)),
        {
          x: GRID.xs,
          y: GRID.ys,
          levels: [0.5],
          colour: t.fg,
          labels: false,
          width: 1,
        },
      ),
    )
    return [polygons(cellShapes(cp.regions, GRID, styles)), ...edges]
  }, [cp, training, t])
  const build = useCallback(
    (f: Figure) => {
      const slot = (c: number) => (c === 0 ? t.tab0 : t.tab1)
      return cartesian(
        [
          ...regions,
          points(
            [
              ...[0, 1].flatMap((c) => [
                {
                  name: `class ${c}, unlabelled`,
                  ...pointsOf(problem.rows, problem.cls, -1 - c),
                  colour: slot(c),
                  size: 4,
                  opacity: 0.6,
                },
                {
                  name: `class ${c}, labelled`,
                  ...pointsOf(problem.rows, problem.cls, c),
                  colour: slot(c),
                  size: 11,
                  outline: true,
                },
              ]),
              ...(cp && cp.fakes.length > 0
                ? [
                    {
                      name: 'generated',
                      x: cp.fakes.map((p) => p[0]),
                      y: cp.fakes.map((p) => p[1]),
                      colour: t.tab2,
                      size: 5,
                      opacity: 0.6,
                      symbol: 'triangle',
                    },
                  ]
                : []),
            ].filter((p) => p.x.length > 0),
          ),
          lines(
            source === 'complement' ? [{ x: rim.x, y: rim.y, colour: t.fg, width: 1.5, dash: 'dashed' as const }] : [],
          ),
        ],
        {
          figure: f,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [...BOX.x] },
          y: { label: '$x_2$', limits: [...BOX.y] },
        },
      )
    },
    [regions, problem, cp, source, rim, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A K + 1 discriminator on two moons"
      caption={`Two moons, 200 points with noise of sd 0.1, of which ${perClass} per class are labelled (large marks); small marks are unlabelled points coloured by their true class. The discriminator is a classifier with two hidden layers of 32 leaky-ReLU units and two logits; a third logit, fixed at 0, stands for "generated". It is trained on the cross-entropy of the labelled points plus the GAN loss: unlabelled points should look real, generated points (green triangles) generated. The colours show which of the three classes the discriminator picks at each point of the plane. A generator trained by feature matching matches the mean of the discriminator's last hidden layer on real and generated points; the non-saturating generator tries to make its points look real; the complement generator does not learn and draws uniformly from the box, keeping points farther than $r$ from every data point. Drag the handle on the dashed circle to set $r$. The baseline is the same classifier trained on the labels alone.`}
      controls={
        <>
          <Select label="generated points" value={source} options={SOURCES} onChange={(v) => set({ source: v })} />
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 2, 4, 10]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            step={1}
            integer
            ladder={[200, 500, 1000]}
          />
          <NumberField
            label="Adam step size"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-5}
            max={0.05}
            log
            ladder={[0.001, 0.003, 0.01]}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(a) => `step ${run.checkpoints[a]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        {
          label: 'step',
          value: training ? `training… ${Math.round(100 * run.job.progress)}%` : cp ? String(cp.step) : '…',
        },
        { label: 'accuracy on unlabelled points', value: percent(cp?.accuracy) },
        { label: 'labels only, same network', value: percent(baseCp?.accuracy) },
        { label: 'generated points called generated', value: percent(cp?.fakeShare) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 470}
        narrowAspect={1.3}
        build={build}
        overlay={
          source === 'complement' ? (
            <DraggablePoints
              points={[[centre[0] + radius, centre[1]]]}
              labels={['r']}
              colour={t.tab3}
              onChange={(pts) => {
                const p = pts[0]
                if (!p) return
                const d = Math.hypot(p[0] - centre[0], p[1] - centre[1])
                set({ radius: Math.round(Math.max(0.05, Math.min(0.8, d)) * 100) / 100 })
              }}
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
