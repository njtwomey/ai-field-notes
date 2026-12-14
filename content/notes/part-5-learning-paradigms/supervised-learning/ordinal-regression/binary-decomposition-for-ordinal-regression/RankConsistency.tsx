import { useCallback, useMemo } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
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
import { formatNumber, type Tokens } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { classAxis, classBars, useClassColors } from '../_shared/classColor'
import { exceedanceProbs, fitShared1d, logistic1d, nonParallelSample } from '../_shared/ordinal'
import { expit } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Heads = 'independent' | 'shared'
const HEADS: { value: Heads; label: string }[] = [
  { value: 'independent', label: 'independent (Frank & Hall)' },
  { value: 'shared', label: 'shared slope (CORAL)' },
]
const X = toFlat(linspace(-3, 3, 241))
const K = 4
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg
/**
 * Three binary classifiers for y > 1, y > 2 and y > 3 on one feature. Fitted independently, their curves can cross, and
 * the differenced class probabilities go negative there. With one shared slope and separate intercepts (CORAL), the
 * curves are ordered everywhere.
 */
export function RankConsistency() {
  const t = useTokens()
  const { values: state, set } = useParams({ heads: 'independent' as Heads, n: 60, delta: 0.8, at: 2 })
  const colors = useClassColors(K)

  const fits = useMemo(() => {
    const { x, y } = nonParallelSample(state.n, state.delta, 23)
    const separate = [0, 1, 2].map((j) =>
      logistic1d(
        x,
        y.map((v) => (v > j ? 1 : 0)),
      ),
    )
    const shared = fitShared1d(x, y, K, 'all-threshold')
    const exceed = {
      independent: (v: number) => separate.map((f) => item(expit(f.a + f.b * v))),
      shared: (v: number) => shared.theta.map((th) => item(expit(shared.w * v - th))),
    }
    const crossed = X.filter((v) => exceedanceProbs(exceed.independent(v)).some((p) => p < 0)).length / X.length
    return { exceed, crossed }
  }, [state.n, state.delta])

  const curves = useMemo(() => {
    const out: Curve[] = []
    for (const kind of ['independent', 'shared'] as const) {
      const rows = X.map(fits.exceed[kind])
      const off = kind !== state.heads
      ;[0, 1, 2].forEach((j) =>
        out.push({
          name: `$P(y > ${j + 1})$, ${kind}`,
          x: X,
          y: rows.map((r) => r[j]),
          ...(off
            ? { colour: t.muted, dash: 'dashed' as const, width: 1, opacity: 0.7 }
            : { colour: slotColour(t, j) }),
        }),
      )
    }
    return out
  }, [fits, state.heads, t])

  const probs = exceedanceProbs(fits.exceed[state.heads](state.at))
  const lowest = Math.min(0, ...probs)
  const setAt = (v: number) => set({ at: Number((Math.round(Math.min(3, Math.max(-3, v)) / 0.02) * 0.02).toFixed(2)) })

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'feature $x$', limits: [-3, 3] },
        y: { label: '$P(y > k \\mid x)$', limits: [0, 1] },
      }),
    [curves],
  )
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian([classBars(probs, colors, '$P(y = k \\mid x)$')], {
        figure: fig,
        legend: false,
        x: classAxis('class $k$', K),
        y: { label: 'probability', limits: [lowest < 0 ? Math.floor(lowest * 10) / 10 : 0, 1] },
      }),
    [probs, colors, lowest],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rank consistency of binary decompositions"
      caption={
        <MathText text="Each curve is one binary classifier's estimate of $P(y > k \mid x)$, and class probabilities are the differences $P(y > k - 1) - P(y > k)$. The data's true splits have slopes $1.2\,(1 + \delta(k - 2))$. Independent fits to a small sample can cross, and where they cross a class probability is negative. A shared slope with ordered intercepts keeps the curves nested. The heads not selected are drawn dashed grey. Drag the pink cursor to read the class probabilities of the selected heads." />
      }
      controls={
        <>
          <Choice label="binary heads" value={state.heads} options={HEADS} onChange={(v) => set({ heads: v })} />
          <NumberField
            label="sample size $n$"
            integer
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={600}
            step={10}
          />
          <NumberField
            label="slope spread $\delta$"
            value={state.delta}
            onChange={(v) => set({ delta: v })}
            min={0}
            max={1.2}
            step={0.05}
          />
          <NumberField
            label="query $x$"
            value={state.at}
            onChange={(v) => set({ at: v })}
            min={-3}
            max={3}
            step={0.02}
          />
        </>
      }
      readouts={[
        ...probs.map((p, k) => ({ label: `P(y = ${k + 1})`, value: formatNumber(p) })),
        { label: 'share of x with a negative class (independent)', value: formatNumber(fits.crossed) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[3fr_2fr]">
        <div role="img" aria-label="Binary classifier outputs against the feature">
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 300}
            narrowAspect={430 / 300}
            build={buildCurves}
            overlay={
              <DraggableLine
                colour={t.tab4}
                axis="x"
                value={state.at}
                onChange={setAt}
                min={-3}
                max={3}
                step={0.02}
                label="x"
              />
            }
          />
        </div>
        <div role="img" aria-label="Class probabilities at the cursor">
          <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={290 / 300} build={buildBars} />
        </div>
      </div>
    </FigureFrame>
  )
}
