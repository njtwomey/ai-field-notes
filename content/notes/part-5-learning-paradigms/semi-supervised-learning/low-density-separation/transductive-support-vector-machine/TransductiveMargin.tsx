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
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  centredMoons,
  gridField,
  labelledByAnchors,
  predictionGrid,
  randomFeatureMap,
  twoClusters,
} from '../_shared/figure-helpers'
import { symmetricHinge, symmetricSigmoid } from '../_shared/losses'
import { tsvmDecision, tsvmFit, tsvmStages } from '../_shared/methods'

const NX = 41
const NY = 31
const DOUBLINGS = 10
const CLIP = 1.5
const MOON_FEATURES = randomFeatureMap(40, 0.5, 1)
const LINEAR = (rows: readonly (readonly number[])[]) => rows.map((r) => [r[0], r[1]])
const T = toFlat(linspace(-2.5, 2.5, 201))
const HINGE = T.map((t) => symmetricHinge(t))
const SIGMOID = T.map((t) => symmetricSigmoid(t))

type DataKey = 'clusters' | 'moons'
const DATA = [
  { value: 'clusters', label: 'two clusters (linear SVM)' },
  { value: 'moons', label: 'two moons (random-feature SVM)' },
] as const
type Anchors = [number, number][][]

const SETUP: Record<DataKey, { x: [number, number]; y: [number, number]; anchors: Anchors; features: typeof LINEAR }> =
  {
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
  }

/**
 * The ∇TSVM continuation on two data sets with two labelled points per class: the decision function and margins at
 * each stage as the unlabelled cost C* doubles, and where the unlabelled outputs sit on the symmetric loss.
 */
export function TransductiveMargin() {
  const { values: state, set } = useParams({
    data: 'clusters' as DataKey,
    clusterSd: 0.45,
    moonNoise: 0.1,
    C: 10,
    Cstar: 10,
    seed: 1,
  })
  const key = state.data
  const spread = key === 'moons' ? state.moonNoise : state.clusterSd
  const setup = SETUP[key]
  const { C, Cstar, seed } = state
  const t = useTokens()
  const slots = useMemo(() => [t.tab0, t.tab1], [t])

  const [anchors, setAnchors] = useState<Record<DataKey, Anchors>>({
    clusters: SETUP.clusters.anchors,
    moons: SETUP.moons.anchors,
  })

  const data = useMemo(
    () => (key === 'moons' ? centredMoons(seed, spread) : twoClusters(seed, spread)),
    [key, spread, seed],
  )
  const features = useMemo(() => setup.features(data.rows), [setup, data])
  const grid = useMemo(() => {
    const g = predictionGrid(setup.x, setup.y, NX, NY)
    return { ...g, features: setup.features(g.rows) }
  }, [setup])
  const split = useMemo(() => labelledByAnchors(data, anchors[key]), [data, anchors, key])

  // The supervised baseline and the eleven stages (a few tens of milliseconds on the main thread).
  const result = useMemo(() => {
    const problem = {
      labelled: split.labelled.map((i) => features[i]),
      labels: split.classes.map((c) => (c === 1 ? 1 : -1)),
      unlabelled: split.unlabelled.map((i) => features[i]),
    }
    const supervised = tsvmFit(problem, { C, Cstar: 0, balance: null })
    const stages = tsvmStages(problem, { C, Cstar, doublings: DOUBLINGS })
    const accuracy = stages.map((s) => {
      let right = 0
      split.unlabelled.forEach((i, j) => {
        if ((s.unlabelledOutputs[j] > 0 ? 1 : 0) === data.y[i]) right++
      })
      return right / split.unlabelled.length
    })
    const supervisedF = tsvmDecision(problem.unlabelled, supervised)
    let supervisedRight = 0
    split.unlabelled.forEach((i, j) => {
      if ((supervisedF[j] > 0 ? 1 : 0) === data.y[i]) supervisedRight++
    })
    return {
      supervised,
      supervisedAccuracy: supervisedRight / split.unlabelled.length,
      supervisedField: gridField(tsvmDecision(grid.features, supervised), NX, NY),
      stages,
      accuracy,
      inMargin: stages.map((s) => s.unlabelledOutputs.filter((f) => Math.abs(f) < 1).length),
    }
  }, [features, split, data, grid, C, Cstar])

  const settings = `${key}/${spread}/${seed}/${C}/${Cstar}/${split.labelled.join(',')}`
  const walk = usePlayback(DOUBLINGS + 1, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const at = walk.frame
  const stage = result.stages[Math.min(at, DOUBLINGS)]

  const field = useMemo(() => gridField(tsvmDecision(grid.features, stage), NX, NY), [stage, grid])
  const shaded = useMemo(() => field.map((row) => row.map((v) => Math.max(-CLIP, Math.min(CLIP, v)))), [field])

  const surface = useMemo(
    () => [
      heatmap(shaded, {
        x: grid.gx,
        y: grid.gy,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        centre: 0,
        range: [-CLIP, CLIP],
        label: '$f(x)$',
        opacity: 0.5,
      }),
      contours(field, { x: grid.gx, y: grid.gy, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
      contours(field, {
        x: grid.gx,
        y: grid.gy,
        levels: [-1, 1],
        colour: t.fg,
        labels: false,
        dash: 'dashed',
        width: 1,
        name: 'margin $f = \\pm 1$',
      }),
      contours(result.supervisedField, {
        x: grid.gx,
        y: grid.gy,
        levels: [0],
        colour: t.muted,
        labels: false,
        dash: 'dashed',
        width: 1.5,
        name: 'supervised SVM boundary',
      }),
    ],
    [shaded, field, result.supervisedField, grid, t.mode, t.fg, t.muted],
  )
  const byClass = useMemo(
    () => [0, 1].map((c) => split.unlabelled.map((i, j) => ({ i, j })).filter(({ i }) => data.y[i] === c)),
    [split, data],
  )
  const buildData = useCallback(
    (f: Figure) =>
      cartesian(
        [
          ...surface,
          points(
            byClass
              .map((rows, c) => ({
                name: `class ${c}, unlabelled`,
                x: rows.map(({ i }) => data.rows[i][0]),
                y: rows.map(({ i }) => data.rows[i][1]),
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
      ),
    [surface, byClass, split, data, setup, slots],
  )
  const buildLoss = useCallback(
    (f: Figure) =>
      cartesian(
        [
          lines([
            { name: 'symmetric hinge', x: T, y: HINGE, colour: t.muted, width: 1, opacity: 0.7 },
            { name: '$e^{-3f^2}$', x: T, y: SIGMOID, colour: t.fg, width: 2 },
          ]),
          points(
            byClass
              .map((rows, c) => ({
                name: `class ${c}, unlabelled`,
                x: rows.map(({ j }) => stage.unlabelledOutputs[j]),
                y: rows.map(({ j }) => symmetricSigmoid(stage.unlabelledOutputs[j])),
                colour: slots[c],
                size: 4,
                opacity: 0.6,
              }))
              .filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: f,
          x: { label: 'output $f(x)$ of an unlabelled point', limits: [-2.5, 2.5] },
          y: { label: 'loss', limits: [0, 1.05] },
        },
      ),
    [byClass, stage, slots, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The transductive SVM pushes the margin off the unlabelled points"
      caption="Left: two hundred points, two per class labelled (large markers; drag any of them, and it snaps to the nearest point of its class). The shading is the decision value $f(x)$, clipped to $\pm 1.5$, with the boundary $f = 0$ in ink and the margins $f = \pm 1$ dashed; the grey dashed line is the boundary of the supervised SVM (squared hinge, free bias) on the four labels alone. The player steps through the continuation of $\nabla$TSVM: stage $k$ minimises the objective with $C^*$ multiplied by $2^{k-10}$, starting from stage $k - 1$. The balancing constraint fixes the mean output on the unlabelled points to the mean labelled label, 0 here. Right: the symmetric hinge $\max(0, 1 - |f|)$ (grey) and the smooth loss $e^{-3f^2}$ that $\nabla$TSVM minimises (ink), with every unlabelled point placed at its output $f$. As $C^*$ grows the points leave the bump: the margin empties and the boundary turns into the gap between the clusters."
      controls={
        <>
          <Select label="data set" value={key} options={DATA} onChange={(v) => set({ data: v })} />
          {key === 'clusters' ? (
            <NumberField
              label="cluster sd"
              value={state.clusterSd}
              onChange={(v) => set({ clusterSd: v })}
              min={0.01}
              max={1.5}
              step={0.01}
              ladder={[0.3, 0.45, 0.7, 1]}
            />
          ) : (
            <NumberField
              label="noise sd"
              value={state.moonNoise}
              onChange={(v) => set({ moonNoise: v })}
              min={0}
              max={0.5}
              step={0.01}
              ladder={[0.05, 0.1, 0.2, 0.3]}
            />
          )}
          <NumberField
            label="labelled cost $C$"
            value={C}
            onChange={(v) => set({ C: v })}
            min={1e-3}
            max={1e4}
            log
            ladder={[1, 10, 100]}
          />
          <NumberField
            label="final unlabelled cost $C^*$"
            value={Cstar}
            onChange={(v) => set({ Cstar: v })}
            min={0}
            max={1e4}
            ladder={[0.1, 1, 10, 100]}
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
            <Player
              controller={walk}
              stamp={(k) => `stage ${k}: $C^*$ = ${formatNumber(Cstar * 2 ** (k - DOUBLINGS))}`}
            />
          </div>
        </>
      }
      readouts={[
        { label: '$C^*$ at this stage', value: formatNumber(stage.Cstar) },
        {
          label: 'unlabelled accuracy (supervised SVM)',
          value: `${formatNumber(result.accuracy[at])} (${formatNumber(result.supervisedAccuracy)})`,
        },
        { label: 'unlabelled points with $|f| < 1$', value: `${result.inMargin[at]} of ${split.unlabelled.length}` },
        { label: 'objective', value: formatNumber(stage.objective) },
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
        <ResponsiveChart className="min-w-0" aspect={290 / 340} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
