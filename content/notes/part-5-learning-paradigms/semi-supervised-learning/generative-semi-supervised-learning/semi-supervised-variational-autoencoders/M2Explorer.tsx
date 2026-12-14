import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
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
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { keyFromPath } from 'omai-engine/random'
import { grid, gridRows, labelPerClass, parallelWaves, percent, pointsOf } from '../_shared/figure-helpers'
import type { M2Checkpoint, M2Input } from './m2.stage'

const X_RANGE: [number, number] = [-2.6, 2.6]
const Y_RANGE: [number, number] = [-1.7, 1.7]
const GRID = grid(X_RANGE, Y_RANGE, 53, 35)
/** Codes z from −2.5 to 2.5 in steps of 0.01, decoded for both classes at every checkpoint. */
const CODES = Array.from({ length: 501 }, (_, i) => Math.round((-2.5 + i / 100) * 100) / 100)
const EVERY = 10
const NONE: M2Checkpoint[] = []

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A training run of M2 (or the classifier alone) in the site's stage worker. */
function useM2Run(input: M2Input) {
  const stages = useMemo(
    () => [
      contentStage<undefined, M2Checkpoint[]>({
        name: 'training',
        module: 'semi-supervised-variational-autoencoders/m2',
        fn: 'trainM2',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<M2Checkpoint[]>({ stages, inputs: [stages] })
  const checkpoints = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  return { job, checkpoints }
}

/**
 * Kingma et al.'s M2 on two parallel waves with a few labels: the classifier q(y | x) against the same classifier
 * trained on the labels alone, and the decoder's curve x(z, y) for each class.
 */
export function M2Explorer() {
  const { values: state, set } = useParams({ perClass: 4, classWeight: 5, z: 0.8, steps: 400, rate: 0.003, seed: 1 })
  const { perClass, classWeight, z, steps, rate, seed } = state
  const t = useTokens()

  const problem = useMemo(() => {
    const d = parallelWaves(keyFromPath(0, seed, 'gssl-m2', 'waves'))
    const sp = labelPerClass(d.y, perClass, keyFromPath(0, seed, 'gssl-m2', 'split'))
    // Labelled points keep their class; unlabelled point i of class c is marked −1 − c.
    const cls = d.y.map((c, i) => (sp.labels[i] >= 0 ? c : -1 - c))
    return { d, sp, cls }
  }, [seed, perClass])

  const base = useMemo(
    () => ({
      labelledX: problem.sp.labelled.map((i) => problem.d.rows[i]),
      labelledY: problem.sp.labelled.map((i) => problem.d.y[i]),
      unlabelledX: problem.sp.unlabelled.map((i) => problem.d.rows[i]),
      truth: problem.sp.unlabelled.map((i) => problem.d.y[i]),
      steps,
      rate,
      seed,
      grid: GRID.points,
      every: EVERY,
    }),
    [problem, steps, rate, seed],
  )
  const m2Input = useMemo<M2Input>(() => ({ ...base, mode: 'm2', classWeight, codes: CODES }), [base, classWeight])
  const classifierInput = useMemo<M2Input>(() => ({ ...base, mode: 'classifier', classWeight: 0, codes: [] }), [base])
  const run = useM2Run(m2Input)
  const baseline = useM2Run(classifierInput)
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

  const field = useMemo(() => (cp ? gridRows(cp.grid, GRID, (v) => v - 0.5) : null), [cp])
  const curves = useMemo(
    () => (cp ? cp.decoded.map((rows) => ({ x: rows.map((r) => r[0]), y: rows.map((r) => r[1]) })) : null),
    [cp],
  )
  const zi = Math.max(0, Math.min(CODES.length - 1, Math.round((z + 2.5) * 100)))
  const pair = useMemo(() => {
    if (!cp) return null
    const a = cp.decoded[0][zi]
    const b = cp.decoded[1][zi]
    return { x0: a[0], y0: a[1], x1: b[0], y1: b[1] }
  }, [cp, zi])

  const surface = useMemo(
    () =>
      field
        ? [
            heatmap(field, {
              x: GRID.xs,
              y: GRID.ys,
              ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
              centre: 0,
              range: [-0.5, 0.5],
              label: '$q(\\text{class } 1 \\mid x) - \\tfrac{1}{2}$',
              opacity: training ? 0.25 : 0.45,
            }),
            contours(field, { x: GRID.xs, y: GRID.ys, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
          ]
        : [],
    [field, training, t.mode, t.fg],
  )
  const build = useCallback(
    (f: Figure) => {
      const slot = (c: number) => (c === 0 ? t.tab0 : t.tab1)
      return cartesian(
        [
          ...surface,
          points(
            [0, 1]
              .flatMap((c) => [
                {
                  name: `class ${c}, unlabelled`,
                  ...pointsOf(problem.d.rows, problem.cls, -1 - c),
                  colour: slot(c),
                  size: 4,
                  opacity: 0.6,
                },
                {
                  name: `class ${c}, labelled`,
                  ...pointsOf(problem.d.rows, problem.cls, c),
                  colour: slot(c),
                  size: 11,
                  outline: true,
                },
              ])
              .filter((p) => p.x.length > 0),
          ),
          lines([
            ...(curves ?? []).map((c, k) => ({
              name: `decoder, $y$ = ${k}`,
              x: c.x,
              y: c.y,
              colour: slot(k),
              width: 2,
            })),
            ...(pair
              ? [
                  {
                    name: `same $z$ = ${z.toFixed(1)}, both labels`,
                    x: [pair.x0, pair.x1],
                    y: [pair.y0, pair.y1],
                    colour: t.fg,
                    width: 2,
                  },
                ]
              : []),
          ]),
          points(
            pair ? [{ name: 'decoded pair', x: [pair.x0, pair.x1], y: [pair.y0, pair.y1], colour: t.fg, size: 9 }] : [],
          ),
        ],
        { figure: f, aspect: 'equal', x: { label: '$x_1$', limits: X_RANGE }, y: { label: '$x_2$', limits: Y_RANGE } },
      )
    },
    [surface, problem, curves, pair, z, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="M2 on two waves"
      caption={`Two hundred points on two parallel sine waves (the class sets the offset, a shared style variable $t$ the position along the wave), with ${perClass} labelled point${perClass === 1 ? '' : 's'} per class (large marks); small marks are unlabelled points coloured by their true class. M2 has a classifier $q(y \\mid x)$, an encoder $q(z \\mid x, y)$ and a decoder $p(x \\mid y, z)$ with a one-dimensional code $z$, all with two hidden layers of 32 units, trained with Adam on the labelled bound, the unlabelled bound (summed over both classes, weighted by $q$) and $\\alpha$ times the labelled cross-entropy. The shading is the classifier's $q(\\text{class } 1 \\mid x) - \\tfrac{1}{2}$ with its boundary in ink. The two coloured curves are the decoder's means for $z$ from −2.5 to 2.5, one per class: the model has learned one wave per label, and $z$ moves along it. The two ink points joined by a segment decode the same $z$ with each label, Kingma et al.'s analogy: the same style, either class. Drag the point on the class-0 curve to move $z$; its partner on the class-1 curve follows. The baseline is the same classifier network trained on the labelled points alone. With $\\alpha / N = 0.1$, Kingma et al.'s setting, the labelled term is too weak on this small problem and the run can attach the classes the wrong way round (try seed 5).`}
      controls={
        <>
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
            label="classification weight $\alpha / N$"
            value={classWeight}
            onChange={(v) => set({ classWeight: v })}
            min={0}
            max={50}
            ladder={[0.1, 1, 5, 20]}
          />
          <NumberField
            label="code z of the analogy pair"
            value={z}
            onChange={(v) => set({ z: v })}
            min={-2.5}
            max={2.5}
            step={0.01}
            ladder={[-2, -1, 0, 1, 2]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            step={1}
            integer
            ladder={[200, 400, 800]}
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
        { label: 'M2 accuracy on unlabelled points', value: percent(cp?.accuracy) },
        { label: 'classifier on labels alone', value: percent(baseCp?.accuracy) },
        { label: 'mean labelled bound', value: cp && Number.isFinite(cp.labelled) ? cp.labelled.toFixed(2) : '…' },
        {
          label: 'mean unlabelled bound',
          value: cp && Number.isFinite(cp.unlabelled) ? cp.unlabelled.toFixed(2) : '…',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 470}
        narrowAspect={1.3}
        build={build}
        overlay={
          pair && curves ? (
            <DraggablePoints
              points={[[pair.x0, pair.y0]]}
              labels={['z']}
              colour={t.tab0}
              onChange={(pts) => {
                const q = pts[0]
                if (!q) return
                // Snap to the nearest decoded point of the class-0 curve and take its code.
                const c = curves[0]
                let best = 0
                for (let i = 1; i < c.x.length; i++)
                  if ((c.x[i] - q[0]) ** 2 + (c.y[i] - q[1]) ** 2 < (c.x[best] - q[0]) ** 2 + (c.y[best] - q[1]) ** 2)
                    best = i
                set({ z: CODES[best] })
              }}
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
