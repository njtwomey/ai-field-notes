import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { powerTTest } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'

/**
 * Power against a mean difference δ (in units of the outcome's standard deviation σ) for two designs with the same
 * number of measurements per condition: n pairs measured twice, with within-pair correlation ρ, or two independent
 * groups of n. The paired difference has standard deviation σ√(2(1 − ρ)); the independent difference σ√(2/n).
 */
export function PairingPower() {
  const tokens = useTokens()
  const { values, set } = useParams({ rho: 0.6, n: 15, effect: 0.5, alpha: 0.05 })

  const result = useMemo(() => {
    // The paired test is the one-sample test of the n differences, whose standardised mean is δ / (σ√(2(1 − ρ))).
    const paired = (r: number) =>
      powerTTest({
        effectSize: values.effect / Math.sqrt(2 * (1 - r)),
        nobs: values.n,
        alpha: values.alpha,
        kind: 'paired',
      })
    const independent = powerTTest({
      effectSize: values.effect,
      nobs: values.n,
      alpha: values.alpha,
      kind: 'two-sample',
    })
    const rs = toFlat(linspace(-0.5, 0.95, 146))
    return { rs, powers: rs.map(paired), paired, independent }
  }, [values.n, values.effect, values.alpha])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'paired design', x: result.rs, y: result.powers, colour: tokens.tab0 },
            {
              name: 'two independent groups',
              x: [-0.5, 0.95],
              y: [result.independent, result.independent],
              colour: tokens.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'within-pair correlation ρ', limits: [-0.5, 0.95] },
          y: { label: 'power', limits: [0, 1] },
        },
      ),
    [result, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pairing pays when measurements correlate"
      caption="Power of a two-sided $t$-test to detect a mean difference, for $n$ pairs measured under both conditions against two independent groups of $n$. The paired design removes the variation shared within a pair, so its power grows with the correlation $\rho$ between the two measurements. Below $\rho = 0$ pairing hurts. Drag the line labelled $\rho$, or use its slider."
      controls={
        <>
          <NumberField
            label="within-pair correlation ρ"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={-0.5}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="pairs n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={3}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="true difference δ/σ"
            value={values.effect}
            onChange={(v) => set({ effect: v })}
            min={0.05}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="significance level α"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={0.1}
            step={0.005}
          />
        </>
      }
      readouts={[
        { label: 'power, paired', value: formatNumber(result.paired(values.rho)) },
        { label: 'power, independent', value: formatNumber(result.independent) },
        { label: 'variance ratio 1 − ρ', value: formatNumber(1 - values.rho) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab2}
            axis="x"
            value={values.rho}
            onChange={(v) => set({ rho: Math.min(0.95, Math.max(-0.5, v)) })}
            min={-0.5}
            max={0.95}
            step={0.01}
            label="ρ"
          />
        }
      />
    </FigureFrame>
  )
}
