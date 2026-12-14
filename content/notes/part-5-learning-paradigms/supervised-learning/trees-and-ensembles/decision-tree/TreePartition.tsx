import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { decisionTreeClassifier, leafCount } from 'omai-engine/trees'
import palette from '@design/palette.json'

const N_TRAIN = 300
const N_TEST = 2000
const BOX = 3
const GRID = toFlat(linspace(-BOX, BOX, 61))
const RANGE: [number, number] = [0, 1]
const FLIP = 0.1

/** Class 1 inside a disc of radius 1.8, class 0 outside, with 10% of labels flipped. */
function sample(n: number, seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const X: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const p = [BOX * (2 * item(g.uniform([])) - 1), BOX * (2 * item(g.uniform([])) - 1)]
    const inside = p[0] * p[0] + p[1] * p[1] < 1.8 * 1.8 ? 1 : 0
    X.push(p)
    y.push(item(g.uniform([])) < FLIP ? 1 - inside : inside)
  }
  return { X, y }
}

const CRITERIA = [
  { value: 'gini', label: 'Gini' },
  { value: 'entropy', label: 'entropy' },
] as const
type Impurity = (typeof CRITERIA)[number]['value']

/** A classification tree on 2D data: each leaf is an axis-aligned rectangle shaded by its fraction of class 1. */
export function TreePartition() {
  const t = useTokens()
  const { values, set } = useParams({ depth: 3, criterion: 'gini' as Impurity, seed: 1 })
  const { depth, criterion, seed } = values

  const train = useMemo(() => sample(N_TRAIN, seed), [seed])
  const test = useMemo(() => sample(N_TEST, 1000 + seed), [seed])

  const r = useMemo(() => {
    // Depth 0 is a single leaf: a split must then decrease the impurity by more than it can.
    const hyper = depth === 0 ? { criterion, minImpurityDecrease: 1 } : { criterion, maxDepth: depth }
    const tree = decisionTreeClassifier({ ...hyper, record: 0 }).fit({ x: train.X, y: train.y })
    const accuracy = (d: { X: number[][]; y: number[] }) =>
      toFlat(tree.predict(d.X)).reduce((acc, p, i) => acc + (p === d.y[i] ? 1 : 0), 0) / d.y.length
    // Probability of class 1 (the last column) on the grid, one row of the heatmap per value of x₂.
    const raw = tree.predictProba?.(GRID.flatMap((b) => GRID.map((a) => [a, b])))
    const proba = raw === undefined ? [] : toFlat(raw)
    const k = tree.params.classes.length
    const z = GRID.map((_, r) =>
      GRID.map((_, c) => (k === 2 ? (proba[(r * GRID.length + c) * 2 + 1] ?? 0) : (tree.params.classes[0] ?? 0))),
    )
    return { z, leaves: leafCount(tree.params), trainAcc: accuracy(train), testAcc: accuracy(test) }
  }, [train, test, depth, criterion])

  const surface = useMemo(
    () =>
      heatmap(r.z, {
        x: GRID,
        y: GRID,
        smooth: 'cells',
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        range: RANGE,
        label: 'leaf fraction of class 1',
      }),
    [r.z, t.mode],
  )

  const classes = useMemo(
    () =>
      [0, 1].map((c) => {
        const idx = train.y.flatMap((y, i) => (y === c ? [i] : []))
        return { x: idx.map((i) => train.X[i][0]), y: idx.map((i) => train.X[i][1]) }
      }),
    [train],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            { name: 'class 0', ...classes[0], colour: t.tab0 },
            { name: 'class 1', ...classes[1], colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: '$x_1$', limits: [-BOX, BOX] }, y: { label: '$x_2$', limits: [-BOX, BOX] } },
      ),
    [surface, classes, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Recursive partitioning of the plane"
      caption="Class 1 lies inside a circle of radius 1.8 and class 0 outside it, with 10% of labels flipped at random. Each split cuts one rectangle in two along one axis, so every leaf is a rectangle, shaded by the fraction of its training points in class 1. Depth 0 is a single leaf. Shallow trees approximate the circle with a coarse staircase; deep trees carve out single noisy points, and training accuracy climbs towards 1 while test accuracy, measured on 2,000 fresh points, falls. Test accuracy usually peaks between depths 4 and 6, at about 0.83. No classifier can exceed 0.9 on average, the fraction of labels left unflipped."
      controls={
        <>
          <NumberField
            label="maximum depth"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={0}
            max={12}
            step={1}
            integer
          />
          <Choice label="impurity" value={criterion} options={CRITERIA} onChange={(v) => set({ criterion: v })} />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'leaves', value: String(r.leaves) },
        { label: 'training accuracy', value: formatNumber(r.trainAcc) },
        { label: 'test accuracy', value: formatNumber(r.testAcc) },
      ]}
    >
      <ResponsiveChart aspect={720 / 420} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}
