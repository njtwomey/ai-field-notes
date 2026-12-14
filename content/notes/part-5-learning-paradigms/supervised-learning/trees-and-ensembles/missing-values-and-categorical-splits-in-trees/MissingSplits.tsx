import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { compareTrees, type Mechanism, missingSample, rootCurves, surrogateSplit } from '../_shared/missing'

const MECHANISMS = [
  { value: 'MCAR' as Mechanism, label: 'completely at random' },
  { value: 'MNAR' as Mechanism, label: 'more often when $x_1$ is large' },
]

/** Impurity decrease of a root split on a feature with missing values, for three ways of routing the missing rows. */
export function MissingSplits() {
  const t = useTokens()
  const { values, set } = useParams({
    rate: 0.2,
    mechanism: 'MNAR' as Mechanism,
    n: 400,
    depth: 3,
    seed: 1,
    threshold: 0.5,
  })
  const { rate, mechanism, n, depth, seed, threshold } = values
  const train = useMemo(() => missingSample({ n, rate, mechanism, seed }, 1), [n, rate, mechanism, seed])
  const test = useMemo(() => missingSample({ n: 2000, rate, mechanism, seed }, 2), [rate, mechanism, seed])
  const curves = useMemo(() => rootCurves(train), [train])
  const trees = useMemo(() => compareTrees(train, test, depth), [train, test, depth])

  const at = useMemo(() => {
    let k = 0
    curves.thresholds.forEach((v, i) => {
      if (Math.abs(v - threshold) < Math.abs(curves.thresholds[k] - threshold)) k = i
    })
    const s = surrogateSplit(
      train.x,
      train.y.map((_, i) => i),
      { feature: 0, threshold: curves.thresholds[k] ?? threshold },
      1,
    )
    return { k, s }
  }, [curves, threshold, train])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'missing rows sent left', x: curves.thresholds, y: curves.missingLeft, colour: t.tab0, width: 2 },
            { name: 'missing rows sent right', x: curves.thresholds, y: curves.missingRight, colour: t.tab1, width: 2 },
            {
              name: 'missing rows routed by a surrogate on $x_2$',
              x: curves.thresholds,
              y: curves.surrogate,
              colour: t.tab2,
              width: 2,
            },
          ]),
          ...(Number.isFinite(curves.engine.decrease)
            ? [
                points([
                  {
                    name: "omai's best split",
                    x: [curves.engine.threshold],
                    y: [curves.engine.decrease],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'threshold on $x_1$', limits: [0, 1] },
          y: { label: 'Gini decrease at the root', limits: [0, 0.3] },
        },
      ),
    [curves, t],
  )

  const pick = (a: number[]) => (a[at.k] === undefined ? '…' : formatNumber(a[at.k]))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the missing rows go"
      caption={`${n} training rows with features $x_1$ uniform on $[0, 1]$, $x_2 = x_1$ plus noise of sd 0.15 and $x_3$ pure noise; the class is 1 with probability 0.85 when $x_1 > 0.5$ and 0.15 otherwise. $x_1$ is missing in a fraction of the rows, either completely at random or with probability rising with $x_1$. The curves are the Gini decrease of the root split $x_1 \\le$ threshold when the rows missing $x_1$ all go left (blue), all go right (orange), or are routed by CART's surrogate (green), the split on $x_2$ that best mimics the primary split on the rows where both are present. The ink diamond is omai's split search, which tries both directions at every threshold and keeps the better: it sits on the upper of the blue and orange curves. When $x_1$ is missing more often where it is large, the missing rows are mostly class 1 and sending them right recovers part of the lost decrease; the surrogate recovers most of it, because $x_2$ nearly duplicates $x_1$. Drag the line to move the threshold. Readouts compare the test accuracy of depth-${depth} omai trees on 2000 fresh rows with the same missingness.`}
      controls={
        <>
          <NumberField
            label="fraction missing"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0}
            max={0.5}
            step={0.05}
          />
          <Choice
            label="$x_1$ is missing"
            value={mechanism}
            options={MECHANISMS}
            onChange={(v) => set({ mechanism: v as Mechanism })}
            width="auto"
          />
          <NumberField
            label="training rows"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={1000}
            step={50}
            integer
            ladder={[200, 400, 1000]}
          />
          <NumberField
            label="tree depth"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={50} step={1} integer />
        </>
      }
      readouts={[
        {
          label: 'decrease: left, right, surrogate',
          value: `${pick(curves.missingLeft)}, ${pick(curves.missingRight)}, ${pick(curves.surrogate)}`,
        },
        {
          label: 'surrogate on x₂',
          value:
            at.s.agreement > at.s.majority
              ? `x₂ ${at.s.flip ? '>' : '≤'} ${formatNumber(at.s.threshold)}, agrees ${formatNumber(at.s.agreement)}`
              : 'none beats the majority side',
        },
        {
          label: "omai's split",
          value: Number.isFinite(curves.engine.decrease)
            ? `x₁ ≤ ${formatNumber(curves.engine.threshold)}, missing go ${curves.engine.missingLeft ? 'left' : 'right'}`
            : '…',
        },
        {
          label: 'class 1 among missing, among all',
          value: `${curves.missingCount ? formatNumber(curves.missingRate1) : '–'}, ${formatNumber(curves.rate1)}`,
        },
        {
          label: 'test accuracy: NaN, mean, mean + indicator',
          value: `${formatNumber(trees.native)}, ${formatNumber(trees.meanImputed)}, ${formatNumber(trees.indicator)}`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={threshold}
            onChange={(v) => set({ threshold: Number(Math.min(0.98, Math.max(0.02, v)).toFixed(3)) })}
            min={0.02}
            max={0.98}
            step={0.005}
            label="threshold on $x_1$"
          />
        }
      />
    </FigureFrame>
  )
}
