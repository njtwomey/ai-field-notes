import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'

export function MNARSensitivityExplorer() {
  const { values, set } = useParams({ delta: -1.0, dropoutRate: 0.3 })

  const results = useMemo(() => {
    const baseEffect = 1.6
    const seBase = 0.35
    const pMis = values.dropoutRate

    // Delta-adjusted effect: Delta(delta) = baseEffect + pMis * delta
    // Standard error slightly expands under MNAR uncertainty
    const seAdjusted = seBase * Math.sqrt(1 + 0.5 * pMis)

    // Tipping point: delta where lower bound of 95% CI crosses 0:
    // baseEffect + pMis * delta_tip - 1.96 * seAdjusted = 0
    // => delta_tip = (1.96 * seAdjusted - baseEffect) / pMis
    const deltaTipSig = (1.96 * seAdjusted - baseEffect) / pMis
    // Tipping point where point estimate itself reaches 0:
    const deltaTipPoint = -baseEffect / pMis

    // Generate curve across delta in [-3.0, 1.0]
    const deltaGrid: number[] = []
    const effectCurve: number[] = []
    const upperCiCurve: number[] = []
    const lowerCiCurve: number[] = []
    const zeroLine: number[] = []

    for (let d = -3.0; d <= 1.05; d += 0.05) {
      const eff = baseEffect + pMis * d
      deltaGrid.push(d)
      effectCurve.push(eff)
      upperCiCurve.push(eff + 1.96 * seAdjusted)
      lowerCiCurve.push(eff - 1.96 * seAdjusted)
      zeroLine.push(0)
    }

    const currentEffect = baseEffect + pMis * values.delta
    const currentLower = currentEffect - 1.96 * seAdjusted
    const currentUpper = currentEffect + 1.96 * seAdjusted

    const markerX = [values.delta]
    const markerY = [currentEffect]

    return {
      baseEffect,
      currentEffect,
      currentLower,
      currentUpper,
      deltaTipSig,
      deltaTipPoint,
      deltaGrid,
      effectCurve,
      upperCiCurve,
      lowerCiCurve,
      zeroLine,
      markerX,
      markerY,
    }
  }, [values.delta, values.dropoutRate])

  const isSignificantlyPositive = results.currentLower > 0

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'null effect line ($\\Delta = 0$)',
              x: results.deltaGrid,
              y: results.zeroLine,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.5,
            },
            {
              name: 'upper 95% confidence bound',
              x: results.deltaGrid,
              y: results.upperCiCurve,
              colour: t.tab1,
              width: 1,
              opacity: 0.45,
            },
            {
              name: 'lower 95% confidence bound',
              x: results.deltaGrid,
              y: results.lowerCiCurve,
              colour: t.tab1,
              width: 1,
              opacity: 0.45,
            },
            {
              name: '$\\delta$-adjusted point estimate $\\Delta(\\delta)$',
              x: results.deltaGrid,
              y: results.effectCurve,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current sensitivity setting',
              x: results.markerX,
              y: results.markerY,
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Adjusted treatment effect vs dropout penalty',
          x: { label: 'unobserved dropout shift $\\delta$ (units)', limits: [-3.0, 1.0] },
          y: { label: 'adjusted treatment effect $\\Delta(\\delta)$', limits: [-1.5, 3.0] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tipping-point sensitivity analysis under MNAR departures"
      caption="The treatment effect $\Delta(\delta) = \Delta_{\mathrm{MAR}} + p_{\mathrm{mis}} \delta$ when the dropouts in the treatment arm, a share $p_{\mathrm{mis}}$ set by the dropout rate, are assumed to have outcomes $\delta$ units away from what MAR predicts (blue, with the chosen $\delta$ as an ink diamond; drag the amber line to change it), with its 95% confidence bounds (orange lines) and zero (green, dashed). Under MAR ($\delta = 0$) the effect is 1.6 and significant ($p < 0.05$). The effect falls linearly as $\delta$ grows more negative; the tipping point $\delta^*$ in the readouts is the value at which the lower bound reaches zero, about $-2.9$ at the default dropout rate of 0.3."
      controls={
        <>
          <NumberField
            label="dropout offset $\delta$"
            value={values.delta}
            onChange={(v) => set({ delta: v })}
            min={-3.0}
            max={1.0}
            step={0.1}
          />
          <NumberField
            label="treatment dropout rate"
            value={values.dropoutRate}
            onChange={(v) => set({ dropoutRate: v })}
            min={0.1}
            max={0.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'baseline MAR effect', value: `+${results.baseEffect.toFixed(2)}` },
        { label: 'adjusted effect $\\Delta(\\delta)$', value: `${results.currentEffect.toFixed(2)}` },
        { label: '95% CI bound', value: `[${results.currentLower.toFixed(2)}, ${results.currentUpper.toFixed(2)}]` },
        {
          label: 'statistical significance',
          value: isSignificantlyPositive ? 'p < 0.05 (significant)' : 'not significant (covers 0)',
        },
        { label: 'tipping point $\\delta^*$', value: `${results.deltaTipSig.toFixed(2)} units` },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={values.delta}
            onChange={(v) => set({ delta: Math.round(v * 10) / 10 })}
            min={-3}
            max={1}
            step={0.1}
            label="dropout offset delta"
          />
        }
      />
    </FigureFrame>
  )
}
