import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { momentTrace } from '../_shared/adam-moments'

/** Adam's per-coordinate step m/√v over the first steps, with and without the correction for zero initialisation. */
export function BiasCorrection() {
  const t = useTokens()
  const { values, set } = useParams({ mean: 1, noise: 1, beta1: 0.9, beta2: 0.999, steps: 2000, seed: 1 })
  const trace = useMemo(() => momentTrace(values), [values])
  const steps = trace.corrected.map((_, i) => i + 1)
  const snr = values.mean / Math.sqrt(values.mean ** 2 + values.noise ** 2)

  const peak = useMemo(() => {
    let at = 1
    let size = 0
    trace.uncorrected.forEach((r, i) => {
      if (Math.abs(r) > size) {
        size = Math.abs(r)
        at = i + 1
      }
    })
    return { at, size }
  }, [trace])
  const lateMean = useMemo(() => {
    const late = trace.corrected.slice(Math.floor(trace.corrected.length / 2))
    return late.reduce((s, v) => s + v, 0) / Math.max(1, late.length)
  }, [trace])
  const top = Math.max(1.5, Math.ceil(peak.size + 0.5))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$\\mu/\\sqrt{\\mu^2 + \\sigma^2}$',
              x: [1, values.steps],
              y: [snr, snr],
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'uncorrected $m/\\sqrt{v}$', x: steps, y: trace.uncorrected, colour: t.tab1, width: 1.5 },
            { name: 'corrected $\\hat{m}/\\sqrt{\\hat{v}}$', x: steps, y: trace.corrected, colour: t.tab0, width: 1.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step $t$', scale: 'log', limits: [1, values.steps] },
          y: { label: 'step / $\\alpha$', limits: [-top, top] },
        },
      ),
    [steps, trace, snr, top, values.steps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bias correction of Adam's moment estimates"
      caption={`One coordinate's gradient is $g = \\mu + \\sigma\\epsilon$ at every step, with $\\epsilon$ standard normal. Both curves are the step that Adam takes in that coordinate, in units of $\\alpha$: the ratio of the moving average of $g$ (decay $\\beta_1$) to the root of the moving average of $g^2$ (decay $\\beta_2$), computed by the engine's moving-average transformation with and without the division by $1 - \\beta^t$. The step axis is logarithmic. Without correction the second moment starts near zero and the step is several times $\\alpha$ for the first few hundred steps. With correction the first step is exactly $\\pm\\alpha$ and the step settles near $\\mu/\\sqrt{\\mu^2 + \\sigma^2}$ (dashed), the signal-to-noise ratio of the gradient.`}
      controls={
        <>
          <NumberField
            label="gradient mean $\mu$"
            value={values.mean}
            onChange={(v) => set({ mean: v })}
            min={-3}
            max={3}
            step={0.1}
            ladder={[0, 0.5, 1, 2]}
          />
          <NumberField
            label="gradient noise $\sigma$"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={5}
            step={0.1}
            ladder={[0, 0.5, 1, 3]}
          />
          <NumberField
            label="$\beta_1$"
            value={values.beta1}
            onChange={(v) => set({ beta1: v })}
            min={0}
            max={0.999}
            step={0.001}
            ladder={[0, 0.5, 0.9, 0.95, 0.99]}
          />
          <NumberField
            label="$\beta_2$"
            value={values.beta2}
            onChange={(v) => set({ beta2: v })}
            min={0.5}
            max={0.9999}
            step={0.0001}
            ladder={[0.9, 0.95, 0.99, 0.999, 0.9999]}
          />
          <NumberField
            label="steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={20000}
            integer
            log
            ladder={[100, 1000, 2000, 10000]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'uncorrected step at $t = 1$', value: formatNumber(trace.uncorrected[0] ?? NaN) },
        { label: 'largest uncorrected |step|', value: `${formatNumber(peak.size)} at t = ${peak.at}` },
        { label: 'corrected step, mean over the second half', value: formatNumber(lateMean) },
        { label: '$\\mu/\\sqrt{\\mu^2 + \\sigma^2}$', value: formatNumber(snr) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} build={build} />
    </FigureFrame>
  )
}
