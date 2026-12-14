import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  centredMoons,
  gridField,
  labelledByAnchors,
  predictionGrid,
  randomFeatureMap,
  twoClusters,
} from '../_shared/figure-helpers'
import { entropyMinimisationPath, softmaxProbabilities } from '../_shared/methods'

const NX = 41
const NY = 31
const L2 = 0.01
const LAMBDA_MAX = 3
const LAMBDA_STEP = 0.1
const LAMBDAS = Array.from({ length: Math.round(LAMBDA_MAX / LAMBDA_STEP) + 1 }, (_, i) => i * LAMBDA_STEP)
// Moons: logistic regression on 40 random Fourier features of lengthscale 0.5 (a smooth nonlinear classifier).
const MOON_FEATURES = randomFeatureMap(40, 0.5, 1)
const LINEAR = (rows: readonly (readonly number[])[]) => rows.map((r) => [r[0], r[1]])

type DataKey = 'moons' | 'clusters'
const DATA = [
  { value: 'moons', label: 'two moons (random-feature logistic regression)' },
  { value: 'clusters', label: 'two clusters (linear logistic regression)' },
] as const
type Anchors = [number, number][][]

const SETUP: Record<DataKey, { x: [number, number]; y: [number, number]; anchors: Anchors; features: typeof LINEAR }> =
  {
    moons: {
      x: [-1.8, 1.8],
      y: [-1.3, 1.3],
      anchors: [
        [
          [0.5, -0.25],
          [-0.5, 0.75],
        ],
        [
          [-0.5, 0.25],
          [0.5, -0.75],
        ],
      ],
      features: MOON_FEATURES,
    },
    clusters: {
      x: [-2.7, 2.7],
      y: [-1.9, 1.9],
      anchors: [
        [
          [-1.0, 0.9],
          [-0.5, 0.8],
        ],
        [
          [1.0, -0.9],
          [0.5, -0.8],
        ],
      ],
      features: LINEAR,
    },
  }

const LN2 = Math.log(2)

/**
 * Entropy minimisation on two data sets with two labelled points per class: the boundary at the chosen weight λ, and
 * the mean entropy of the unlabelled predictions and the unlabelled accuracy along the path of λ.
 */
export function EntropyBoundary() {
  const { values: state, set } = useParams({
    data: 'moons' as DataKey,
    moonNoise: 0.1,
    clusterSd: 0.55,
    lambda: 1,
    seed: 3,
  })
  const key = state.data
  const noise = key === 'moons' ? state.moonNoise : state.clusterSd
  const setup = SETUP[key]
  const lambdaIndex = Math.min(LAMBDAS.length - 1, Math.max(0, Math.round(state.lambda / LAMBDA_STEP)))
  const t = useTokens()
  const slots = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const [anchors, setAnchors] = useState<Record<DataKey, Anchors>>({
    moons: SETUP.moons.anchors,
    clusters: SETUP.clusters.anchors,
  })

  const data = useMemo(
    () => (key === 'moons' ? centredMoons(state.seed, noise) : twoClusters(state.seed, noise)),
    [key, noise, state.seed],
  )
  const features = useMemo(() => setup.features(data.rows), [setup, data])
  const grid = useMemo(() => {
    const g = predictionGrid(setup.x, setup.y, NX, NY)
    return { ...g, features: setup.features(g.rows) }
  }, [setup])
  const split = useMemo(() => labelledByAnchors(data, anchors[key]), [data, anchors, key])

  // The whole path of λ (about 50 ms on the main thread).
  const run = useMemo(() => {
    const unlabelledFeatures = split.unlabelled.map((i) => features[i])
    const fits = entropyMinimisationPath(
      {
        labelled: split.labelled.map((i) => features[i]),
        labels: split.classes,
        unlabelled: unlabelledFeatures,
        classes: 2,
      },
      { lambdas: LAMBDAS, l2: L2, maxSteps: 400 },
    )
    const accuracy = fits.map((fit) => {
      const p = softmaxProbabilities(unlabelledFeatures, fit)
      let right = 0
      split.unlabelled.forEach((i, j) => {
        if ((p[2 * j + 1] > 0.5 ? 1 : 0) === data.y[i]) right++
      })
      return right / split.unlabelled.length
    })
    return { fits, accuracy, entropyBits: fits.map((f) => f.entropy / LN2) }
  }, [features, split, data])
  const fit = run.fits[lambdaIndex]
  const p1 = useMemo(() => {
    if (!fit) return null
    const p = softmaxProbabilities(grid.features, fit)
    return gridField(
      Float64Array.from({ length: NX * NY }, (_, i) => p[2 * i + 1]),
      NX,
      NY,
      (v) => v - 0.5,
    )
  }, [fit, grid])
  const lambda = LAMBDAS[lambdaIndex]

  const surface = useMemo(
    () =>
      p1
        ? [
            heatmap(p1, {
              x: grid.gx,
              y: grid.gy,
              ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
              centre: 0,
              range: [-0.5, 0.5],
              label: '$P(\\text{class } 1) - \\tfrac{1}{2}$',
              opacity: 0.5,
            }),
            contours(p1, { x: grid.gx, y: grid.gy, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
          ]
        : [],
    [p1, grid, t.mode, t.fg],
  )
  const buildData = useCallback(
    (f: Figure) => {
      const byClass = [0, 1].map((c) => split.unlabelled.filter((i) => data.y[i] === c))
      return cartesian(
        [
          ...surface,
          points(
            byClass
              .map((rows, c) => ({
                name: `class ${c}, unlabelled`,
                x: rows.map((i) => data.rows[i][0]),
                y: rows.map((i) => data.rows[i][1]),
                colour: slots[c],
                size: 4,
                opacity: 0.6,
              }))
              .filter((s) => s.x.length > 0),
          ),
          points(
            [0, 1]
              .map((c) => {
                const rows = split.labelled.filter((_, j) => split.classes[j] === c)
                return {
                  name: `class ${c}, labelled`,
                  x: rows.map((i) => data.rows[i][0]),
                  y: rows.map((i) => data.rows[i][1]),
                  colour: slots[c],
                  size: 12,
                  outline: true,
                }
              })
              .filter((s) => s.x.length > 0),
          ),
        ],
        { figure: f, aspect: 'equal', x: { label: '$x_1$', limits: setup.x }, y: { label: '$x_2$', limits: setup.y } },
      )
    },
    [surface, split, data, setup, slots],
  )
  const buildPath = useCallback(
    (f: Figure) =>
      cartesian(
        [
          lines([
            { name: 'mean entropy (bits)', x: LAMBDAS, y: run.entropyBits, colour: slots[2], width: 2 },
            { name: 'unlabelled accuracy', x: LAMBDAS, y: run.accuracy, colour: t.fg, width: 2 },
            { name: 'chosen $\\lambda$', x: [lambda, lambda], y: [0, 1.02], colour: t.muted, width: 1, opacity: 0.7 },
          ]),
        ],
        {
          figure: f,
          x: { label: 'entropy weight $\\lambda$', limits: [0, LAMBDA_MAX] },
          y: { label: 'value', limits: [0, 1.02] },
        },
      ),
    [run, lambda, slots, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Entropy minimisation moves the boundary into the gap"
      caption="Left: two hundred points, two per class labelled (large markers); small markers show the true class of the unlabelled points, and the shading is the model's $P(\text{class } 1) - \tfrac{1}{2}$ with the boundary in ink. Drag any labelled point: it snaps to the nearest point of its class. The slider sets the weight $\lambda$ of the mean entropy of the unlabelled predictions; $\lambda = 0$ is plain L2-penalised logistic regression on the four labels. Each $\lambda$ is fitted by L-BFGS from the solution at the previous $\lambda$, increasing $\lambda$ in steps of 0.1. Right: along that path, the mean entropy of the unlabelled predictions in bits (falling) and the accuracy on the unlabelled points. With the default labels the boundary leaves the moons' tips and settles in the gap. Move a labelled point of each class onto the far ends of the moons and the path stalls in a boundary that cuts each moon: the entropy is low there too, because only a few points lie near it."
      controls={
        <>
          <Select label="data set" value={key} options={DATA} onChange={(v) => set({ data: v })} />
          {key === 'moons' ? (
            <NumberField
              label="noise sd"
              value={state.moonNoise}
              onChange={(v) => set({ moonNoise: v })}
              min={0}
              max={0.5}
              step={0.01}
              ladder={[0.05, 0.1, 0.2, 0.3]}
            />
          ) : (
            <NumberField
              label="cluster sd"
              value={state.clusterSd}
              onChange={(v) => set({ clusterSd: v })}
              min={0.01}
              max={1.5}
              step={0.01}
              ladder={[0.3, 0.55, 0.8, 1.1]}
            />
          )}
          <NumberField
            label="entropy weight $\lambda$"
            value={state.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={LAMBDA_MAX}
            step={LAMBDA_STEP}
          />
          <NumberField
            label="data seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: '$\\lambda$', value: formatNumber(lambda) },
        { label: 'unlabelled accuracy', value: formatNumber(run.accuracy[lambdaIndex]) },
        { label: 'mean entropy (bits)', value: formatNumber(run.entropyBits[lambdaIndex]) },
        { label: 'labelled cross-entropy (nats)', value: fit ? formatNumber(fit.crossEntropy) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={430 / 340}
          build={buildData}
          overlay={
            <>
              {anchors[key].flatMap((list, c) =>
                list.map((_, a) => {
                  const i = split.byAnchor[c][a]
                  if (i < 0) return null
                  return (
                    <DraggablePoints
                      key={`h${c}-${a}`}
                      points={[[data.rows[i][0], data.rows[i][1]]]}
                      labels={[`label ${c}`]}
                      colour={slots[c]}
                      onChange={(pts) => {
                        const p = pts[0]
                        if (!p) return
                        setAnchors((all) => {
                          const next = all[key].map((l) => l.map((q) => [q[0], q[1]] as [number, number]))
                          next[c][a] = [p[0], p[1]]
                          return { ...all, [key]: next }
                        })
                      }}
                    />
                  )
                }),
              )}
            </>
          }
        />
        <ResponsiveChart className="min-w-0" aspect={290 / 340} build={buildPath} />
      </div>
    </FigureFrame>
  )
}
