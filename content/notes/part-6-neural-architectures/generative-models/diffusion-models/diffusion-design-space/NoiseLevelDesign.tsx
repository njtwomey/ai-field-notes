import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  edmLevels,
  logSnrCurve,
  RECIPES,
  trainingEmphasis,
  VP_SCHEDULES,
  vpLevels,
  type ScheduleName,
} from '../_shared/noise-levels'

type View = 'schedules' | 'emphasis'
const VIEWS: { value: View; label: string }[] = [
  { value: 'schedules', label: 'log-SNR of each schedule' },
  { value: 'emphasis', label: 'training emphasis per noise level' },
]
const TIMES = Array.from({ length: 401 }, (_, i) => i / 400)
const LAMBDAS = Array.from({ length: 241 }, (_, i) => -12 + (24 * i) / 240)
const NAMES: ScheduleName[] = ['linear', 'cosine', 'sigmoid']
const EDM_NAME = 'EDM, $\\rho = 7$ spacing'
const f2 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toFixed(2))) : '—')

/**
 * Two views of the noise-level axis of a diffusion model. The schedules view plots the log signal-to-noise ratio
 * λ = log(α² / σ²) against diffusion time for three variance-preserving schedules and for EDM's ρ = 7 sampler
 * spacing, with the levels an n-step sampler visits. The emphasis view plots, per unit of λ, how much weight each
 * training recipe puts on the noise-prediction error, normalised to a peak of 1.
 */
export function NoiseLevelDesign() {
  const t = useTokens()
  const { values, set } = useParams({ view: 'schedules' as View, steps: 10 })
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3], [t])

  const schedules = useMemo(() => {
    const curves = NAMES.map((name) => ({ name, y: logSnrCurve(VP_SCHEDULES[name], TIMES) }))
    const edmCurve = edmLevels(200)
    const marks = NAMES.map((name) => vpLevels(VP_SCHEDULES[name], values.steps))
    const edmMarks = edmLevels(values.steps)
    return { curves, edmCurve, marks, edmMarks }
  }, [values.steps])

  const emphasis = useMemo(
    () =>
      RECIPES.map((recipe) => ({
        name: recipe.name,
        y: trainingEmphasis(recipe, LAMBDAS).map((v) => (v > 1e-4 ? v : Number.NaN)),
      })),
    [],
  )

  const build = useCallback(
    (fig: Figure) => {
      if (values.view === 'emphasis')
        return cartesian(
          [
            lines(emphasis.map((c, k) => ({ name: c.name, x: LAMBDAS, y: c.y, colour: colours[k] ?? t.fg }))),
            lines([{ name: 'signal = noise', x: [0, 0], y: [1e-4, 1], colour: t.muted, dash: 'dashed', width: 1 }]),
          ],
          {
            figure: fig,
            x: { label: 'log-SNR $\\lambda = \\log(\\alpha^2/\\sigma^2)$ (noisy ← → clean)', limits: [-12, 12] },
            y: {
              label: 'weight on $\\lVert \\hat{\\varepsilon} - \\varepsilon \\rVert^2$ per unit $\\lambda$ (peak 1)',
              scale: 'log',
              limits: [1e-4, 1.5],
            },
          },
        )
      return cartesian(
        [
          lines([
            ...schedules.curves.map((c, k) => ({ name: c.name, x: TIMES, y: c.y, colour: colours[k] ?? t.fg })),
            {
              name: EDM_NAME,
              x: schedules.edmCurve.t,
              y: schedules.edmCurve.logSnr,
              colour: colours[3] ?? t.fg,
              dash: 'dashed' as const,
            },
            { name: 'signal = noise', x: [0, 1], y: [0, 0], colour: t.muted, width: 1, dash: 'dotted' as const },
          ]),
          points([
            // Each schedule's step dots share its curve's name, so one legend entry covers both.
            ...schedules.marks.map((m, k) => ({
              name: NAMES[k] ?? '',
              x: m.t,
              y: m.logSnr,
              colour: colours[k] ?? t.fg,
              size: 5,
            })),
            {
              name: EDM_NAME,
              x: schedules.edmMarks.t,
              y: schedules.edmMarks.logSnr,
              colour: colours[3] ?? t.fg,
              size: 5,
              symbol: 'diamond',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'diffusion time t (EDM: share of steps left)', limits: [0, 1] },
          y: { label: 'log-SNR $\\lambda$', limits: [-14, 14] },
        },
      )
    },
    [values.view, schedules, emphasis, colours, t],
  )

  const lin = schedules.marks[0]?.logSnr ?? []
  const cos = schedules.marks[1]?.logSnr ?? []
  const edm = schedules.edmMarks.logSnr
  const between = (xs: readonly number[], lo: number, hi: number) => xs.filter((v) => v >= lo && v <= hi).length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Noise levels: where a schedule spends its steps and where training spends its effort"
      caption="Schedules view: the log signal-to-noise ratio $\lambda$ against diffusion time for the linear ($\beta$ from 0.1 to 20), cosine and sigmoid variance-preserving schedules, and EDM's noise levels $\sigma$ from 80 to 0.002 with $\rho = 7$ spacing, plotted against the share of sampler steps still to go ($\lambda = -2 \ln \sigma$). Dots (diamonds for EDM) mark the levels an $n$-step sampler visits, uniform in $t$ for the VP schedules. Emphasis view: the weight each training recipe puts on the noise-prediction error per unit of $\lambda$, which combines the loss weight with how often training draws each noise level; the evidence lower bound would be a flat line. Above half its peak, the $\varepsilon$ loss on the linear schedule covers $\lambda$ from about $-10$ to 2, min-SNR-5 on the cosine schedule from $-2.6$ to 1.9 and EDM from $-6$ to 0; the $v$ loss on the cosine schedule grows towards the noisiest level the schedule reaches."
      controls={
        <>
          <Select label="view" value={values.view} options={VIEWS} onChange={(v) => set({ view: v })} />
          <NumberField
            label="sampler steps $n$"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={2}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'steps with $|\\lambda| \\le 2$, linear', value: String(between(lin, -2, 2)) },
        { label: 'cosine', value: String(between(cos, -2, 2)) },
        { label: 'EDM', value: String(between(edm, -2, 2)) },
        {
          label: '$\\lambda$ at the first step: linear / cosine / EDM',
          value: `${f2(lin[0] ?? NaN)} / ${f2(cos[0] ?? NaN)} / ${f2(edm[0] ?? NaN)}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
