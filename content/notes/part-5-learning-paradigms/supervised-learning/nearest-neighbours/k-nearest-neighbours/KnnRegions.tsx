import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNearest } from 'omai-engine/numerics/spatial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toArray, toFlat } from 'omai-engine/tensor'

type P = [number, number]

const PER_CLASS = 100
const N_TEST = 2000
const CENTRES = 6
const SPREAD = 0.45
const K_MAX = 150
const GRID = toFlat(linspace(-3.5, 3.5, 61))
const RANGE: [number, number] = [0, 1]

/** Each class is a mixture of six Gaussian bumps whose centres are themselves drawn around a class centre. */
function makeWorld(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const centres: P[][] = [
    [-0.6, 0.6],
    [0.6, -0.6],
  ].map(([cx, cy]) =>
    Array.from({ length: CENTRES }, (): P => [cx + 1.1 * item(g.normal([])), cy + 1.1 * item(g.normal([]))]),
  )
  const draw = (label: number, n: number, h: Generator): P[] =>
    Array.from({ length: n }, () => {
      const c = centres[label][Math.floor(item(h.uniform([])) * CENTRES)]
      return [c[0] + SPREAD * item(h.normal([])), c[1] + SPREAD * item(h.normal([]))]
    })
  // Class-conditional density up to a constant shared by both classes.
  const density = (label: number, p: P) =>
    centres[label].reduce((a, c) => a + Math.exp(-((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2) / (2 * SPREAD * SPREAD)), 0)
  const train = [...draw(0, PER_CLASS, g), ...draw(1, PER_CLASS, g)]
  const labels = train.map((_, i) => (i < PER_CLASS ? 0 : 1))
  const h = new Generator(keyFromPath(0, seed + 500))
  const testLabels = Array.from({ length: N_TEST }, (_, i) => (i < N_TEST / 2 ? 0 : 1))
  const test = testLabels.map((l) => draw(l, 1, h)[0])
  return { train, labels, test, testLabels, density }
}

/** cum[q][r] = number of class-1 points among the r nearest training points to query q (r = 0 … K_MAX). */
function neighbourCounts(queries: P[], train: P[], labels: number[]): Uint16Array[] {
  const rows = toArray(kNearest(train, queries, K_MAX).indices) as number[][]
  return rows.map((row) => {
    const cum = new Uint16Array(K_MAX + 1)
    row.forEach((i, r) => (cum[r + 1] = cum[r] + labels[i]))
    return cum
  })
}

/** k-nearest-neighbour classification on two classes: decision regions and error against k. */
export function KnnRegions() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ k: 15, seed: 2 })

  const world = useMemo(() => makeWorld(values.seed), [values.seed])
  const pre = useMemo(() => {
    const { train, labels, test, testLabels, density } = world
    const gridPts = GRID.flatMap((y) => GRID.map((x): P => [x, y]))
    const gridCum = neighbourCounts(gridPts, train, labels)
    const trainCum = neighbourCounts(train, train, labels)
    const testCum = neighbourCounts(test, train, labels)
    // A tie (exactly half the votes) counts as half an error, as if broken by a coin.
    const errorAt = (cum: Uint16Array[], truth: number[], kk: number) =>
      cum.reduce((a, c, i) => {
        const f = c[kk] / kk
        return a + (f === 0.5 ? 0.5 : (f > 0.5 ? 1 : 0) === truth[i] ? 0 : 1)
      }, 0) / truth.length
    const ks = Array.from({ length: K_MAX }, (_, i) => i + 1)
    const trainErr = ks.map((kk) => errorAt(trainCum, labels, kk))
    const testErr = ks.map((kk) => errorAt(testCum, testLabels, kk))
    const bayes =
      test.reduce((a, p, i) => a + ((density(1, p) > density(0, p) ? 1 : 0) === testLabels[i] ? 0 : 1), 0) / N_TEST
    return { gridCum, ks, trainErr, testErr, bayes }
  }, [world])

  const surface = useMemo(() => {
    const z = GRID.map((_, row) => GRID.map((__, col) => pre.gridCum[row * GRID.length + col][values.k] / values.k))
    return heatmap(z, {
      x: GRID,
      y: GRID,
      ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
      range: RANGE,
      centre: 0.5,
      // A short label in two lines: the colour bar takes the width of its longest line from the panel.
      label: 'share in\nclass 1',
    })
  }, [pre, values.k, mode])

  const buildRegions = useCallback(
    (fig: Figure) => {
      const of = (c: number) => world.train.filter((_, i) => world.labels[i] === c)
      const [c0, c1] = [of(0), of(1)]
      return cartesian(
        [
          surface,
          points([
            { name: 'class 0', x: c0.map((p) => p[0]), y: c0.map((p) => p[1]), colour: t.tab0 },
            { name: 'class 1', x: c1.map((p) => p[0]), y: c1.map((p) => p[1]), colour: t.tab1, symbol: 'rect' },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x_1$', limits: [GRID[0], GRID[GRID.length - 1]] },
          y: { label: '$x_2$', limits: [GRID[0], GRID[GRID.length - 1]] },
        },
      )
    },
    [surface, world, t],
  )

  const errorTop = useMemo(() => niceRange([0, Math.max(...pre.trainErr, ...pre.testErr, pre.bayes)])[1], [pre])
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training error', x: pre.ks, y: pre.trainErr, colour: t.tab0 },
            { name: 'test error', x: pre.ks, y: pre.testErr, colour: t.tab1 },
            { name: 'Bayes error', x: [1, K_MAX], y: [pre.bayes, pre.bayes], colour: t.muted, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: '$k$', limits: [1, K_MAX] }, y: { label: 'error rate', limits: [0, errorTop] } },
      ),
    [pre, errorTop, t],
  )

  const best = pre.testErr.indexOf(Math.min(...pre.testErr)) + 1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="k-nearest neighbours: decision regions and the choice of k"
      caption="Each class is a mixture of six Gaussian bumps; 100 training points per class. Left: shading (blue 0 to red 1) is the share of the $k$ nearest training points that are in class 1, and the classifier predicts class 1 where it exceeds one half. With $k = 1$ every training point owns a cell and training error is zero. Large $k$ averages over a wide neighbourhood and smooths away real structure. Right: training and test error against $k$ (blue and orange), with the Bayes error of the true mixture (dashed grey). Drag the vertical line at $k$, or use the slider."
      controls={
        <>
          <NumberField
            label="neighbours $k$"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={K_MAX}
            step={1}
            integer
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'training error', value: formatNumber(pre.trainErr[values.k - 1]) },
        { label: 'test error', value: formatNumber(pre.testErr[values.k - 1]) },
        { label: 'best k (test)', value: String(best) },
        { label: 'Bayes error', value: formatNumber(pre.bayes) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1} build={buildRegions} />
        <ResponsiveChart
          aspect={1}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={values.k}
              onChange={(v) => set({ k: Math.round(v) })}
              min={1}
              max={K_MAX}
              step={1}
              label="k"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
