import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitGpSurrogate } from 'omai-engine/tune'
import { ReadoutGroups } from '../../../_shared/ReadoutGroups'
import { useSettled } from '../../../_shared/figureHooks'
import { FORRESTER_MIN, forresterAt, forresterCurve, forresterLow } from '../../_shared/forrester'
import { twoFidelityGp } from '../_shared/twoFidelityGp'

const LOW = forresterLow()
/** The full-fidelity loss f and its cheap version at one point. */
const f = forresterAt
const fLow = LOW.at
const XS = Array.from({ length: 201 }, (_, i) => i / 200)
const GRID = XS.map((x) => [x])
const TRUE_HIGH = forresterCurve(XS)
const TRUE_LOW = LOW.curve(XS)
const Y_RANGE: [number, number] = [-12, 20]

/** n evenly spaced points on [0, 1], both ends included. */
const evenly = (n: number) => Array.from({ length: n }, (_, i) => i / (n - 1))

/** The posterior mean and ±2 sd band of one fidelity on the grid, its error against f, and where its mean is lowest. */
function summarise(p: { mean: readonly number[]; std: readonly number[] }) {
  const mean = [...p.mean]
  const rmse = Math.sqrt(mean.reduce((a, m, i) => a + (m - TRUE_HIGH[i]) ** 2, 0) / XS.length)
  const at = mean.indexOf(Math.min(...mean))
  return {
    mean,
    upper: mean.map((m, i) => m + 2 * p.std[i]),
    lower: mean.map((m, i) => m - 2 * p.std[i]),
    rmse,
    argmin: XS[at],
    trueAtArgmin: TRUE_HIGH[at],
  }
}

/**
 * The autoregressive two-fidelity Gaussian process on Forrester's function: many cheap evaluations and a few
 * expensive ones, against a Gaussian process fitted to the expensive evaluations alone.
 */
export function TwoFidelityPosterior() {
  const { values: state, set } = useParams({ high: 4, low: 11, alone: true as boolean })
  const { alone } = state

  // The fits rerun once the counts come to rest.
  const counts = useMemo(() => ({ high: state.high, low: state.low }), [state.high, state.low])
  const settled = useSettled(counts)
  const fit = useMemo(() => {
    const xLow = evenly(settled.low)
    const xHigh = evenly(settled.high)
    const yLow = xLow.map(fLow)
    const yHigh = xHigh.map(f)
    const gp = twoFidelityGp({ x: xLow.map((x) => [x]), y: yLow }, { x: xHigh.map((x) => [x]), y: yHigh })
    const single = fitGpSurrogate(
      xHigh.map((x) => [x]),
      yHigh,
      { noise: 1e-6 },
    )
    return {
      xLow,
      yLow,
      xHigh,
      yHigh,
      rho: gp.rho,
      joint: summarise(gp.predict(GRID, 1)),
      single: summarise(single.predict(GRID)),
    }
  }, [settled])
  const stale = settled !== counts

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          band([
            {
              name: 'joint model ± 2 sd',
              x: XS,
              lower: fit.joint.lower,
              upper: fit.joint.upper,
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            { name: 'cheap version f_lo', x: XS, y: TRUE_LOW, colour: t.muted, width: 1, opacity: 0.45 },
            { name: 'full fidelity f', x: XS, y: TRUE_HIGH, colour: t.fg, width: 1, opacity: 0.45, dash: 'dashed' },
            { name: 'joint model, mean', x: XS, y: fit.joint.mean, colour: t.tab0, width: 2, opacity },
            ...(alone
              ? [
                  {
                    name: 'expensive alone, mean',
                    x: XS,
                    y: fit.single.mean,
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed' as const,
                    opacity,
                  },
                ]
              : []),
          ]),
          points([
            { name: 'cheap evaluations', x: fit.xLow, y: fit.yLow, colour: t.tab1, size: 6 },
            { name: 'expensive evaluations', x: fit.xHigh, y: fit.yHigh, colour: t.fg, size: 8 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'hyperparameter x', limits: [0, 1] },
          y: { label: 'loss', limits: Y_RANGE },
        },
      )
    },
    [fit, alone, stale, t],
  )
  const where = (s: { argmin: number; trueAtArgmin: number }) =>
    `x = ${formatNumber(s.argmin)}, f = ${formatNumber(s.trueAtArgmin)}`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cheap evaluations through a learned relation"
      caption="The Forrester function f stands for the full-fidelity loss (ink, dashed) and its tilted cheap version for a low-fidelity evaluation (muted). Orange points are cheap evaluations and ink points expensive ones, both evenly spaced on [0, 1]. Blue is the posterior of the autoregressive model f = ρ·f_lo + δ, fitted by marginal likelihood: its mean and a band of two standard deviations at full fidelity. Green, dashed, is a Gaussian process fitted to the expensive evaluations alone. The readouts give the fitted scale ρ (the truth is 2), the root-mean-square error of each mean against f over [0, 1], and where each mean is lowest with the true loss there. With four expensive evaluations the joint model finds the narrow minimum near 0.757 and the expensive-only model does not. With three, at 0, 0.5 and 1, the fit cannot tell the scale from the discrepancy and settles on the wrong ρ."
      controls={
        <>
          <NumberField
            label="expensive evaluations"
            value={state.high}
            onChange={(v) => set({ high: v })}
            min={3}
            max={10}
            integer
            ladder={[3, 4, 5, 6]}
            slider={false}
          />
          <NumberField
            label="cheap evaluations"
            value={state.low}
            onChange={(v) => set({ low: v })}
            min={4}
            max={41}
            integer
            ladder={[6, 11, 21]}
            slider={false}
          />
          <Toggle
            label="show a GP on the expensive evaluations alone"
            value={alone}
            onChange={(v) => set({ alone: v })}
          />
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
        <ReadoutGroups
          groups={[
            {
              title: 'joint model',
              items: [
                { label: 'fitted ρ', value: formatNumber(fit.rho) },
                { label: 'error of the mean (RMS)', value: formatNumber(fit.joint.rmse) },
                { label: 'lowest mean at', value: where(fit.joint) },
              ],
            },
            {
              title: 'expensive evaluations alone',
              items: [
                { label: 'error of the mean (RMS)', value: formatNumber(fit.single.rmse) },
                { label: 'lowest mean at', value: where(fit.single) },
              ],
            },
            {
              title: 'truth',
              items: [{ label: 'minimum of f', value: `x = 0.757, f = ${formatNumber(FORRESTER_MIN)}` }],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
