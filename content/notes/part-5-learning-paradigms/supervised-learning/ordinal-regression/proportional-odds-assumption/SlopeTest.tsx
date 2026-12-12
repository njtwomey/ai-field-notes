import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { fitShared1d, nonParallelSample } from '../_shared/ordinal'
import { brant } from './brant'
import { expit } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const X = toFlat(linspace(-3, 3, 121))
const K = 4
const BINS = 10
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg

/**
 * One feature, four classes, with split-specific slopes β_j = 1.2(1 + δ(j − 1)). At δ = 0 proportional odds holds.
 * Solid curves are separate binary logits per split; dashed curves the proportional-odds fit with one shared slope.
 */
export function SlopeTest() {
  const t = useTokens()
  const { values: state, set } = useParams({ delta: 0, n: 400 })

  const result = useMemo(() => {
    const { x, y } = nonParallelSample(state.n, state.delta, 11)
    const test = brant(x, y)
    const pom = fitShared1d(x, y, K, 'cumulative-logit')
    // Empirical exceedance proportions in equal-width bins of x.
    const edges = toFlat(linspace(-3, 3, BINS + 1))
    const centres = edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2)
    const curves = [0, 1, 2].flatMap((j) => {
      const f = test.fits[j]
      return [
        { name: `P(y > ${j + 1}), separate`, j, x: X, y: X.map((v) => item(expit(f.a + f.b * v))), dashed: false },
        {
          name: `P(y > ${j + 1}), shared slope`,
          j,
          x: X,
          y: X.map((v) => item(expit(pom.w * v - pom.theta[j]))),
          dashed: true,
        },
      ]
    })
    const binned = [0, 1, 2].map((j) => {
      const props = centres.map((_, b) => {
        const inBin = x.flatMap((v, i) => (v >= edges[b] && v < edges[b + 1] ? [y[i] > j ? 1 : 0] : []))
        return inBin.length ? inBin.reduce((s: number, v) => s + v, 0) / inBin.length : NaN
      })
      // Empty bins are left out rather than drawn at NaN.
      const keep = props.flatMap((p, b) => (Number.isFinite(p) ? [b] : []))
      return { name: `binned y > ${j + 1}`, j, x: keep.map((b) => centres[b]), y: keep.map((b) => props[b]) }
    })
    return { test, pom, curves, binned }
  }, [state.delta, state.n])

  const { test, pom } = result
  const build = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = result.curves.map((c) => ({
        name: c.name,
        x: c.x,
        y: c.y,
        colour: slotColour(t, c.j),
        ...(c.dashed ? { dash: 'dashed' as const } : {}),
      }))
      const sets: PointSet[] = result.binned
        .filter((b) => b.x.length > 0)
        .map((b) => ({ name: b.name, x: b.x, y: b.y, colour: slotColour(t, b.j) }))
      return cartesian([lines(curves), ...(sets.length ? [points(sets)] : [])], {
        figure: fig,
        x: { label: 'feature x', limits: [-3, 3] },
        y: { label: 'P(y > j | x)', limits: [0, 1] },
      })
    },
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Testing whether the cumulative splits share a slope"
      caption={
        <MathText text="Data come from four classes whose cumulative splits have their own slopes, $P(y > j \mid x) = \sigma(\beta_j x - \theta_j)$ with $\beta_j = 1.2\,(1 + \delta(j - 2))$ for $j = 1, 2, 3$. Solid curves are separate logistic regressions for each split $y > j$; dashed curves are the proportional-odds fit, which forces one slope. Points are binned proportions. At $\delta = 0$ the separate slopes agree up to noise and Brant's test rejects in about 5% of samples at the 0.05 level; as $|\delta|$ grows the slopes separate and the p-value falls. A larger sample detects a smaller spread." />
      }
      controls={
        <>
          <NumberField
            label="slope spread δ"
            value={state.delta}
            onChange={(v) => set({ delta: v })}
            min={-0.6}
            max={0.6}
            step={0.02}
            slider={false}
          />
          <NumberField
            label="sample size n"
            integer
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={2000}
            step={50}
            slider={false}
          />
        </>
      }
      readouts={[
        ...test.slopes.map((b, j) => ({
          label: `slope, split ${j + 1}`,
          value: `${formatNumber(b)} ± ${formatNumber(test.se[j])}`,
        })),
        { label: 'shared slope', value: formatNumber(pom.w) },
        { label: 'Brant χ² (2 df)', value: formatNumber(test.chi2) },
        { label: 'p-value', value: test.p < 1e-4 ? '< 0.0001' : formatNumber(test.p) },
      ]}
    >
      <div role="img" aria-label="Separate and shared-slope cumulative logit curves">
        <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={build} />
      </div>
    </FigureFrame>
  )
}
