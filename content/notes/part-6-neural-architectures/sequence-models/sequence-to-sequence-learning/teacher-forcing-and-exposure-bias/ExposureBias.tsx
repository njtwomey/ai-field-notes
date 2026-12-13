import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { exposureCurves, exposureRollouts, trainedOffTrackError } from '../_shared/seq2seq'

/**
 * Exposure bias in a Markov model of generation. A token is wrong with probability ε while the prefix is correct and
 * with probability ε_off once the prefix holds an error. Teacher forcing measures only the first rate; free-running
 * generation pays the second after its first mistake. Scheduled sampling, with a share ρ of the model's own tokens as
 * training inputs, is assumed to bring ε_off down towards ε in proportion to ρ.
 */
export function ExposureBias() {
  const t = useTokens()
  const { values, set } = useParams({
    stepError: 0.05,
    offTrackError: 0.5,
    share: 0.5,
    length: 20,
    draws: 10,
    seed: 1,
  })
  const model = useMemo(
    () => ({
      stepError: values.stepError,
      offTrackError: values.offTrackError,
      samplingShare: values.share,
      length: values.length,
    }),
    [values.stepError, values.offTrackError, values.share, values.length],
  )
  const curves = useMemo(() => exposureCurves(model), [model])
  const paths = useMemo(() => exposureRollouts(model, values.seed, values.draws), [model, values.seed, values.draws])
  const offAfter = trainedOffTrackError(model)

  const rates = useMemo(() => {
    const steps = curves.steps.slice(1)
    const diff = (c: readonly number[]) => steps.map((s) => (c[s] ?? 0) - (c[s - 1] ?? 0))
    return { steps, tf: diff(curves.teacherForced), free: diff(curves.freeRunning), ss: diff(curves.scheduled) }
  }, [curves])

  const top = useMemo(() => {
    const ends = [...paths.freeRunning, ...paths.scheduled, curves.freeRunning, curves.teacherForced].map(
      (c) => c[c.length - 1] ?? 0,
    )
    return Math.max(1, ...ends) * 1.05
  }, [curves, paths])

  const buildCumulative = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...paths.freeRunning.map((y) => ({ x: curves.steps, y, colour: t.tab1, width: 1, opacity: 0.25 })),
            ...paths.scheduled.map((y) => ({ x: curves.steps, y, colour: t.tab2, width: 1, opacity: 0.25 })),
            {
              name: 'teacher-forced evaluation, $\\varepsilon t$',
              x: curves.steps,
              y: curves.teacherForced,
              colour: t.fg,
              dash: 'dashed' as const,
              width: 2,
            },
            { name: 'generation, teacher forcing', x: curves.steps, y: curves.freeRunning, colour: t.tab1, width: 2.5 },
            {
              name: 'generation, scheduled sampling',
              x: curves.steps,
              y: curves.scheduled,
              colour: t.tab2,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'generated tokens $t$', limits: [0, values.length] },
          y: { label: 'wrong tokens so far', limits: [0, top] },
        },
      ),
    [curves, paths, values.length, top, t],
  )

  const buildRate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'teacher-forced', x: rates.steps, y: rates.tf, colour: t.fg, dash: 'dashed' as const, width: 2 },
            { name: 'teacher forcing', x: rates.steps, y: rates.free, colour: t.tab1, width: 2.5 },
            { name: 'scheduled sampling', x: rates.steps, y: rates.ss, colour: t.tab2, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step $t$', limits: [1, values.length] },
          y: { label: '$P$(token $t$ is wrong)', limits: [0, 1] },
        },
      ),
    [rates, values.length, t],
  )

  const last = (c: readonly number[]) => c[c.length - 1] ?? 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Errors compound once the model leaves the teacher's prefixes"
      caption="A Markov model of generation, not a trained network. While every token so far is right, the next one is wrong with probability $\varepsilon$, the error rate that teacher-forced training and evaluation measure. After the first mistake the prefix is one the model never saw in training, and each later token is wrong with probability $\varepsilon_{\mathrm{off}}$. The dashed line is what teacher forcing reports: $\varepsilon t$ wrong tokens after $t$ steps. The orange curve is free-running generation by the teacher-forced model; the green curve assumes scheduled sampling with a share $\rho$ of the model's own tokens lowers $\varepsilon_{\mathrm{off}}$ linearly towards $\varepsilon$. Thin lines are sampled generations (the same random numbers drive both models). Right: the expected error rate at each step, which climbs from $\varepsilon$ towards $\varepsilon_{\mathrm{off}}$."
      controls={
        <>
          <NumberField
            label="error on a correct prefix, $\varepsilon$"
            value={values.stepError}
            onChange={(v) => set({ stepError: v })}
            min={0.005}
            max={0.3}
            step={0.005}
          />
          <NumberField
            label="error after a mistake, $\varepsilon_{\mathrm{off}}$"
            value={values.offTrackError}
            onChange={(v) => set({ offTrackError: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="share of model tokens in training, $\rho$"
            value={values.share}
            onChange={(v) => set({ share: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="sequence length $T$"
            value={values.length}
            onChange={(v) => set({ length: v })}
            min={2}
            max={200}
            step={1}
            integer
            ladder={[10, 20, 50, 100, 200]}
          />
          <NumberField
            label="sampled generations"
            value={values.draws}
            onChange={(v) => set({ draws: v })}
            min={0}
            max={50}
            step={1}
            integer
            ladder={[0, 10, 50]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'teacher-forced, $\\varepsilon T$', value: formatNumber(last(curves.teacherForced)) },
        { label: 'generated, teacher forcing', value: formatNumber(last(curves.freeRunning)) },
        { label: 'generated, scheduled sampling', value: formatNumber(last(curves.scheduled)) },
        { label: '$\\varepsilon_{\\mathrm{off}}$ after scheduled sampling', value: formatNumber(offAfter) },
        {
          label: '$P$(no wrong token), $(1 - \\varepsilon)^T$',
          value: formatNumber((1 - values.stepError) ** values.length),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0 md:col-span-2"
          aspect={720 / 360}
          narrowAspect={1.1}
          build={buildCumulative}
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildRate} />
      </div>
    </FigureFrame>
  )
}
