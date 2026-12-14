import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  bagMeans,
  boundary,
  classMeans,
  invCal,
  meanMap,
  oracleFit,
  proportionBags,
  proportionLossFit,
  scoreWeights,
  type Grouping,
  type Weights,
} from '../_shared/mean-map'

const ROWS = 400
const INVCAL_C = 10
const INVCAL_EPSILON = 0.05

const GROUPINGS = [
  { value: 'random' as Grouping, label: 'random rows' },
  { value: 'sorted' as Grouping, label: 'sorted by $x_1$' },
]

const pair = (m: number[]) => `(${formatNumber(m[0])}, ${formatNumber(m[1])})`

/**
 * The mean map, inverse calibration, the proportion loss and the oracle fitted to the same bags: the bag means, the
 * class means the mean map recovers from them, and the four decision boundaries.
 */
export function MeanMapExplorer() {
  const t = useTokens()
  const { values, set } = useParams({
    bagSize: 10,
    grouping: 'random' as Grouping,
    separation: 2,
    lambda: 0.03,
    seed: 1,
  })
  const { bagSize, grouping, separation, lambda, seed } = values

  const data = useMemo(
    () => proportionBags(ROWS, bagSize, grouping, separation, seed),
    [bagSize, grouping, separation, seed],
  )
  const fixed = useMemo(() => {
    const ic = invCal(data, INVCAL_C, INVCAL_EPSILON)
    const pl = proportionLossFit(data)
    const oracle = oracleFit(data)
    return {
      ic,
      pl,
      oracle,
      means: bagMeans(data),
      truth: classMeans(data),
      score: { ic: scoreWeights(data, ic), pl: scoreWeights(data, pl), oracle: scoreWeights(data, oracle) },
    }
  }, [data])
  const mm = useMemo(() => meanMap(data, lambda), [data, lambda])
  const mmScore = useMemo(() => scoreWeights(data, mm.weights), [data, mm])

  const lo = -3
  const hi = separation + 3

  const build = useCallback(
    (fig: Figure) => {
      const cls = (c: number) => ({
        name: `class ${c}`,
        x: data.x.filter((_, i) => data.y[i] === c).map((r) => r[0]),
        y: data.x.filter((_, i) => data.y[i] === c).map((r) => r[1]),
        colour: c === 0 ? t.tab0 : t.tab1,
        symbol: c === 0 ? 'circle' : 'rect',
        size: 6,
        opacity: 0.35,
      })
      const line = (name: string, w: Weights, colour: string, dash?: 'dashed') => {
        const b = boundary(w, lo, hi)
        return b === null ? [] : [{ name, ...b, colour, width: 2, ...(dash ? { dash } : {}) }]
      }
      const [m0, m1] = mm.estimated
      return cartesian(
        [
          points([
            cls(0),
            cls(1),
            {
              name: 'bag means',
              x: fixed.means.map((m) => m[0]),
              y: fixed.means.map((m) => m[1]),
              colour: t.muted,
              size: 7,
            },
          ]),
          lines([
            {
              name: 'between estimated class means',
              x: [m0[0], m1[0]],
              y: [m0[1], m1[1]],
              colour: t.muted,
              width: 1,
              dash: 'dotted',
            },
            ...line('mean map', mm.weights, t.tab3),
            ...line('inverse calibration', fixed.ic, t.tab4),
            ...line('proportion loss', fixed.pl, t.tab5),
            ...line('true labels (oracle)', fixed.oracle, t.fg, 'dashed'),
          ]),
          points([
            {
              name: 'true class means',
              x: fixed.truth.map((m) => m[0]),
              y: fixed.truth.map((m) => m[1]),
              colour: t.fg,
              symbol: 'cross',
              size: 14,
            },
            {
              name: 'mean-map class means',
              x: [m0[0], m1[0]],
              y: [m0[1], m1[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 14,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [lo, hi] },
          y: { label: '$x_2$', limits: [lo, hi] },
        },
      )
    },
    [t, data, fixed, mm, lo, hi],
  )

  const triple = (f: (s: { accuracy: number; logLoss: number }) => number) =>
    [mmScore, fixed.score.ic, fixed.score.pl, fixed.score.oracle].map((s) => formatNumber(f(s))).join(' / ')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The mean map and inverse calibration on the same bags"
      controls={
        <>
          <NumberField
            label="bag size"
            value={bagSize}
            onChange={(v) => set({ bagSize: v })}
            min={2}
            max={200}
            step={1}
            integer
            ladder={[2, 10, 50, 100]}
          />
          <Choice
            label="bags formed from"
            value={grouping}
            options={GROUPINGS}
            onChange={(v) => set({ grouping: v as Grouping })}
            width="auto"
          />
          <NumberField
            label="class separation"
            value={separation}
            onChange={(v) => set({ separation: v })}
            min={0.5}
            max={4}
            step={0.25}
          />
          <NumberField
            label="mean-map penalty $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.001}
            max={1}
            step={0.01}
            ladder={[0.003, 0.03, 0.3]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      caption="Four hundred rows of two Gaussian classes (class 0 centred at $(s, 0)$, class 1 at $(0, s)$, $s$ the class separation) are grouped into bags, and each bag reveals only its fraction of class 1. Grey dots are the bag means. The lines are the boundaries of the mean map (yellow), inverse calibration (pink), the proportion loss (dark green) and logistic regression on the true labels (ink, dashed). The mean map solves for the two class means (ink diamonds) that best explain the bag means by least squares; ink crosses mark the true class means. Under random bags the bag means lie along the dotted segment between the estimated class means, at the position set by each bag's proportion, and the diamonds land on the crosses: at the defaults the mean map and the oracle both classify 0.925 of the rows. Sorting the rows by $x_1$ before bagging breaks the assumption that a class looks the same in every bag. The $x_1$ coordinates of the estimated class means then spread apart (2.58 and −0.71 instead of 1.99 and −0.01) while the $x_2$ coordinates stay right, and the mean map's accuracy falls to 0.880 and its log loss rises from 0.257 to 0.299. Inverse calibration needs proportions strictly between 0 and 1: with bags of two, every bag is pure or one half, its tolerance tubes contain zero, and it learns no boundary. With few large bags the proportion matrix is close to rank one and the mean-map estimate drifts. Raising $\lambda$ shrinks the mean-map weights, which tames an overconfident fit when the estimated means are too far apart."
      readouts={[
        { label: 'bags', value: String(data.pi.length) },
        { label: 'accuracy (mean map / InvCal / proportion loss / oracle)', value: triple((s) => s.accuracy) },
        { label: 'log loss', value: triple((s) => s.logLoss) },
        { label: 'class 0 mean: mean map / true', value: `${pair(mm.estimated[0])} / ${pair(fixed.truth[0])}` },
        { label: 'class 1 mean: mean map / true', value: `${pair(mm.estimated[1])} / ${pair(fixed.truth[1])}` },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
