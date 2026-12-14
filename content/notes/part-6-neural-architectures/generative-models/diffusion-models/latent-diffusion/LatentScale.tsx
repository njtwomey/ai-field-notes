import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { crossoverTime, effectiveLogSnr, VP_SCHEDULES, type ScheduleName } from '../_shared/noise-levels'

const TIMES = Array.from({ length: 401 }, (_, i) => i / 400)
const SCHEDULES: { value: ScheduleName; label: string }[] = [
  { value: 'linear', label: 'linear' },
  { value: 'cosine', label: 'cosine' },
]
const f2 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toFixed(2))) : 'never')

/**
 * The signal-to-noise ratio a diffusion schedule actually applies to latents whose standard deviation is s rather
 * than 1: x_t = α z + σ ε with Var z = s² has log-SNR λ(t) + 2 log s. Rescaling the latents to unit variance restores
 * the schedule as designed.
 */
export function LatentScale() {
  const t = useTokens()
  const { values, set } = useParams({ scale: 5.49, schedule: 'linear' as ScheduleName })
  const schedule = VP_SCHEDULES[values.schedule]

  const curves = useMemo(
    () => ({
      unit: effectiveLogSnr(schedule, TIMES, 1),
      raw: effectiveLogSnr(schedule, TIMES, values.scale),
    }),
    [schedule, values.scale],
  )
  const crossUnit = crossoverTime(schedule, 1)
  const crossRaw = crossoverTime(schedule, values.scale)
  const endShift = 2 * Math.log(values.scale)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'latents rescaled to unit variance', x: TIMES, y: curves.unit, colour: t.tab0 },
            { name: `unscaled latents, $s = ${values.scale}$`, x: TIMES, y: curves.raw, colour: t.tab1 },
            { name: 'signal = noise', x: [0, 1], y: [0, 0], colour: t.muted, dash: 'dotted', width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'diffusion time $t$', limits: [0, 1] },
          y: { label: 'effective log-SNR $\\log(\\alpha^2 s^2 / \\sigma^2)$', limits: [-14, 16] },
        },
      ),
    [curves, values.scale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Latent scale shifts the noise schedule"
      caption="A noise schedule is designed for data of unit variance. Latents with standard deviation $s$ receive an effective log signal-to-noise ratio higher by $2 \log s$ at every time (orange, against the rescaled latents in blue). The default $s = 5.49 = 1/0.18215$ is the latent spread implied by Stable Diffusion v1's fixed rescaling factor. Unscaled, signal and noise reach equal variance much later in the schedule, and the last step keeps about 30 times more signal relative to noise than designed, so a sampler that starts from pure noise starts from inputs unlike any the network saw at that time. Rescaling to unit variance restores the designed curve."
      controls={
        <>
          <NumberField
            label="latent standard deviation $s$"
            value={values.scale}
            onChange={(v) => set({ scale: v })}
            min={0.1}
            max={10}
            step={0.01}
          />
          <Select label="schedule" value={values.schedule} options={SCHEDULES} onChange={(v) => set({ schedule: v })} />
        </>
      }
      readouts={[
        { label: 'signal = noise at $t$, rescaled', value: f2(crossUnit) },
        { label: 'unscaled', value: f2(crossRaw) },
        { label: 'shift of log-SNR, $2 \\log s$', value: f2(endShift) },
        { label: 'log-SNR at the last step, unscaled', value: f2(curves.raw.filter(Number.isFinite).at(-1) ?? NaN) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
