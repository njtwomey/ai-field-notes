import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { multivariateNormal } from 'omai-engine/dists'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { centredField, grid, labelPerClass, percent, pointsOf } from '../_shared/figure-helpers'
import { classPosterior, semiSupervisedEm, type EmState } from '../_shared/semi-supervised-em'

const X_RANGE: [number, number] = [-3.5, 8.5]
const Y_RANGE: [number, number] = [-3, 3.5]
const GRID = grid(X_RANGE, Y_RANGE, 73, 40)
const SHARED = [
  [1, 0.4],
  [0.4, 0.6],
]
const MAX_STEPS = 60
const DRAG = chain(onGrid(0.1), inBox([0.5, 4.5], [-2, 2.5]))

const DATA = [
  { value: 'right', label: 'model right: two Gaussians, one covariance' },
  { value: 'wrong', label: 'model wrong: class 1 has a second, far cluster' },
] as const
type DataKey = (typeof DATA)[number]['value']

/**
 * The two data sets: class 0 is 150 points from N((0, 0), Σ). In the first, class 1 is 150 points from N(c, Σ) with
 * the same Σ, so the tied-covariance model is correct. In the second, class 1 is 100 tight points around c and 50
 * around c + (3.5, 0), a skewed class that one Gaussian describes badly.
 */
function makeData(key: DataKey, centre: readonly [number, number], seed: number) {
  const draw = (tag: string, mean: readonly number[], cov: number[][], n: number) =>
    toArray(
      multivariateNormal([...mean], { covariance: cov }).sample(keyFromPath(0, seed, 'gssl-em', tag), [n]),
    ) as number[][]
  const parts =
    key === 'right'
      ? [
          { c: 0, x: draw('a', [0, 0], SHARED, 150) },
          { c: 1, x: draw('b', centre, SHARED, 150) },
        ]
      : [
          { c: 0, x: draw('a', [0, 0], SHARED, 150) },
          {
            c: 1,
            x: draw(
              'b',
              centre,
              [
                [0.15, 0],
                [0, 0.15],
              ],
              100,
            ),
          },
          {
            c: 1,
            x: draw(
              'c',
              [centre[0] + 3.5, centre[1]],
              [
                [0.3, 0],
                [0, 0.3],
              ],
              50,
            ),
          },
        ]
  const rows = parts.flatMap((p) => p.x)
  const y = parts.flatMap((p) => p.x.map(() => p.c))
  return { rows, y }
}

/**
 * Semi-supervised EM for two Gaussian classes with a shared covariance, stepped from the labelled-only fit, on a data
 * set where the model is right and one where it is wrong.
 */
export function SemiSupervisedEm() {
  const { values: state, set } = useParams({ data: 'right' as DataKey, perClass: 2, lambda: 1, seed: 1 })
  const key = state.data
  const { perClass, lambda, seed } = state
  const [centre, setCentre] = useState<[number, number]>([2.5, 0.5])
  const t = useTokens()

  const data = useMemo(() => makeData(key, centre, seed), [key, centre, seed])
  const split = useMemo(
    () => labelPerClass(data.y, perClass, keyFromPath(0, seed, 'gssl-em', 'split')),
    [data, perClass, seed],
  )
  const labels = split.labels

  // The whole EM trace, from the labelled-only fit (step 0) until it converges or reaches MAX_STEPS.
  const steps = useMemo(
    () => semiSupervisedEm({ x: data.rows, labels, classes: 2 }, { unlabelledWeight: lambda, maxSteps: MAX_STEPS }),
    [data, labels, lambda],
  )

  const walk = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [steps, pause, seek])
  const at = Math.min(walk.frame, steps.length - 1)
  const cur = steps[at]

  const unlabelledX = useMemo(() => split.unlabelled.map((i) => data.rows[i]), [split, data])
  const accuracy = (s: EmState) => {
    const p = classPosterior(s, unlabelledX)
    let right = 0
    split.unlabelled.forEach((i, j) => {
      if ((p[2 * j + 1] > 0.5 ? 1 : 0) === data.y[i]) right++
    })
    return right / split.unlabelled.length
  }
  const field = useMemo(() => centredField(classPosterior(cur, GRID.points), GRID), [cur])
  const startField = useMemo(() => centredField(classPosterior(steps[0], GRID.points), GRID), [steps])
  const ellipses = [0, 1].map((k) => {
    const e = covarianceEllipse(cur.means[k], cur.covariances[k], { nStd: 2, points: 60 })
    // omai's 60 points do not repeat the first one; repeat it so the curve closes.
    const pts = toArray(e.points) as number[][]
    const ring = [...pts, pts[0]]
    return { x: ring.map((p) => p[0]), y: ring.map((p) => p[1]) }
  })

  const surface = useMemo(
    () => [
      heatmap(field, {
        x: GRID.xs,
        y: GRID.ys,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        centre: 0,
        range: [-0.5, 0.5],
        label: '$P(\\text{class } 1) - \\tfrac{1}{2}$',
        opacity: 0.45,
      }),
      contours(field, { x: GRID.xs, y: GRID.ys, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
      contours(startField, {
        x: GRID.xs,
        y: GRID.ys,
        levels: [0],
        colour: t.fg,
        labels: false,
        dash: 'dashed',
        width: 1,
        name: 'labelled-only boundary',
      }),
    ],
    [field, startField, t.mode, t.fg],
  )
  const build = useCallback(
    (f: Figure) => {
      const slot = (c: number) => (c === 0 ? t.tab0 : t.tab1)
      const unlabelledCls = labels.map((l, i) => (l < 0 ? data.y[i] : -1))
      return cartesian(
        [
          ...surface,
          points(
            [0, 1]
              .flatMap((c) => [
                {
                  name: `class ${c}, unlabelled`,
                  ...pointsOf(data.rows, unlabelledCls, c),
                  colour: slot(c),
                  size: 4,
                  opacity: 0.6,
                },
                {
                  name: `class ${c}, labelled`,
                  ...pointsOf(data.rows, labels, c),
                  colour: slot(c),
                  size: 11,
                  outline: true,
                },
              ])
              .filter((p) => p.x.length > 0),
          ),
          lines(
            ellipses.map((e, k) => ({ name: `class ${k} Gaussian, 2 sd`, x: e.x, y: e.y, colour: slot(k), width: 2 })),
          ),
        ],
        { figure: f, aspect: 'equal', x: { label: '$x_1$', limits: X_RANGE }, y: { label: '$x_2$', limits: Y_RANGE } },
      )
    },
    [surface, labels, data, ellipses, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Semi-supervised EM, step by step"
      caption={`Two classes in the plane, ${data.y.length} points, of which ${perClass} per class are labelled (large marks); small marks are unlabelled points coloured by their true class, which EM never sees. The model gives each class a Gaussian with one shared covariance. Step 0 is the fit to the labelled points alone; its boundary is the dashed line. Each step is an M-step (refit the means, weights and covariance from all points, an unlabelled point counted with weight $\\lambda$ and split between the classes by its posterior) and an E-step (recompute the posteriors). The shading is the current $P(\\text{class } 1) - \\tfrac{1}{2}$, with its boundary in ink, and the ellipses enclose two standard deviations of each fitted Gaussian. Drag the handle to move the centre of class 1. With the model right, EM moves the boundary towards the Bayes boundary; with class 1 split into a near and a far cluster, the second Gaussian chases the far cluster, the first swallows the near one, and accuracy falls below the labelled-only fit. Lowering $\\lambda$ limits the damage.`}
      controls={
        <>
          <Select label="data" value={key} options={DATA} onChange={(v) => set({ data: v })} />
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 2, 5, 10]}
          />
          <NumberField
            label="unlabelled weight $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0, 0.1, 0.5, 1]}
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
            <Player controller={walk} stamp={(a) => `step ${a}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: `${at} of ${steps.length - 1}` },
        { label: 'accuracy on unlabelled points', value: percent(accuracy(cur)) },
        { label: 'labelled-only fit (step 0)', value: percent(accuracy(steps[0])) },
        { label: 'objective per point', value: cur.objective.toFixed(3) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 420}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggablePoints
            points={[centre]}
            labels={['class 1 centre']}
            colour={t.tab1}
            constrain={DRAG}
            onChange={(pts) => {
              const p = pts[0]
              if (p) setCentre([Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10])
            }}
          />
        }
      />
    </FigureFrame>
  )
}
