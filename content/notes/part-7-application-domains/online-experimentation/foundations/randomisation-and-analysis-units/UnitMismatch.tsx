import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure-helpers'
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

type Alpha = '0.01' | '0.05' | '0.1'

const M_MAX = 50
const ALPHAS: { value: Alpha; label: string }[] = [
  { value: '0.01', label: '0.01' },
  { value: '0.05', label: '0.05' },
  { value: '0.1', label: '0.10' },
]

/** Probability that a test which ignores within-unit correlation rejects a true null: |N(0, D)| ≥ z_{1−α/2}. */
function falsePositiveRate(m: number, rho: number, alpha: number): number {
  const deff = 1 + (m - 1) * rho
  return 2 * (1 - item(ndtr(item(ndtri(1 - alpha / 2)) / Math.sqrt(deff))))
}

/**
 * A/A tests randomised by user but analysed as if every page view were independent. With m views per user and
 * intra-user correlation ρ, the true variance of the mean is 1 + (m − 1)ρ times the naive one, so the naive z-statistic
 * is N(0, D) under the null rather than N(0, 1).
 */
export function UnitMismatch() {
  const t = useTokens()
  const { values, set } = useParams({ m: 10, rho: 0.1, alpha: '0.05' as Alpha })
  const { m, rho, alpha } = values

  const curve = useMemo(() => {
    const a = Number(alpha)
    const ms = Array.from({ length: M_MAX }, (_, i) => i + 1)
    return { ms, rate: ms.map((k) => falsePositiveRate(k, rho, a)), a }
  }, [rho, alpha])

  const deff = 1 + (m - 1) * rho

  const yRange = useHeldRange(zeroRange([...curve.rate, curve.a]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'false-positive rate', x: curve.ms, y: curve.rate, colour: t.tab0, width: 2 },
            { name: '$\\alpha$', x: [1, M_MAX], y: [curve.a, curve.a], colour: t.tab1, dash: 'dashed', width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'page views per user, $m$', limits: [1, M_MAX] },
          y: { label: '$P$(significant A/A test)', limits: yRange },
        },
      ),
    [curve, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A/A false positives when the analysis unit is finer than the randomisation unit"
      caption="Users are randomised, but the test treats each of a user's $m$ page views as an independent observation. Views of one user are correlated with intra-user correlation $\rho$, so the naive standard error is too small by a factor $\sqrt{1 + (m - 1)\rho}$. The curve is the resulting probability that an A/A test is declared significant. Drag the line labelled $m$, or use its slider, to change the number of views per user."
      controls={
        <>
          <NumberField
            label="page views per user, $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={M_MAX}
            step={1}
            integer
          />
          <NumberField
            label="intra-user correlation $\rho$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <Choice label="$\alpha$" value={alpha} options={ALPHAS} onChange={(v) => set({ alpha: v })} />
        </>
      }
      readouts={[
        { label: 'design effect $1 + (m - 1)\\rho$', value: formatNumber(deff) },
        { label: 'naive se ÷ true se', value: formatNumber(1 / Math.sqrt(deff)) },
        { label: 'A/A false-positive rate', value: formatNumber(falsePositiveRate(m, rho, Number(alpha))) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={m}
            onChange={(x) => set({ m: Math.min(M_MAX, Math.max(1, Math.round(x))) })}
            min={1}
            max={M_MAX}
            step={1}
            label="$m$"
          />
        }
      />
    </FigureFrame>
  )
}
