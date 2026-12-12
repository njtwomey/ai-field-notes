import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { stepValues } from '../_shared/reasoning-search'

/** Monte Carlo step labels of one reasoning trace beside the true step values and the outcome-only label. */
export function StepValues() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 4, wrongStep: 3, stepAccuracy: 0.9, recovery: 0.02, rollouts: 8, seed: 1 })
  const steps = Math.max(2, Math.min(8, Math.round(values.steps)))
  const wrongStep = Math.min(steps, Math.max(0, Math.round(values.wrongStep)))
  const rollouts = Math.max(1, Math.round(values.rollouts))
  const seed = Math.max(0, Math.round(values.seed))
  const { stepAccuracy, recovery } = values

  const labels = useMemo(
    () => stepValues({ steps, stepAccuracy, recovery, wrongStep, rollouts, seed }),
    [steps, stepAccuracy, recovery, wrongStep, rollouts, seed],
  )
  const categories = useMemo(
    () => Array.from({ length: steps + 1 }, (_, i) => (i === 0 ? 'question' : `after step ${i}`)),
    [steps],
  )
  const wrongOptions = useMemo(
    () => [
      { value: 0, label: 'none (a correct trace)' },
      ...Array.from({ length: steps }, (_, i) => ({ value: i + 1, label: `step ${i + 1}` })),
    ],
    [steps],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(categories, [
            { name: 'true chance of finishing correct', values: labels.value, colour: t.muted },
            {
              name: `Monte Carlo estimate, ${rollouts} rollouts (±1 standard error)`,
              values: labels.estimate,
              colour: t.tab0,
              intervals: labels.estimate.map((e, i): [number, number] => [
                Math.max(0, e - (labels.standardError[i] ?? 0)),
                Math.min(1, e + (labels.standardError[i] ?? 0)),
              ]),
            },
            { name: 'outcome-only label', values: labels.value.map(() => labels.outcome), colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'prefix of the sampled solution' },
          y: { label: 'label', limits: [0, 1.05] },
        },
      ),
    [categories, labels, rollouts, t],
  )

  const progress = labels.estimate.slice(1).map((e, i) => e - (labels.estimate[i] ?? 0))
  const worst = progress.reduce((k, v, i) => (v < (progress[k] ?? 0) ? i : k), 0)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Step labels from rollouts"
      caption="A solution of several steps is sampled; the chosen step is wrong and every other step is right. From a correct prefix the generator writes a correct next step with probability q; a prefix with an error finishes correct only by recovery. Grey: the true chance that a continuation of each prefix reaches the right answer. Blue: its estimate from the rollouts, the soft label of Math-Shepherd; the hard label is 1 when any rollout succeeds. Orange: the trace's own outcome given to every step, which is all an outcome reward provides. With few rollouts the estimates are noisy and the hard label can call the wrong step good; change the rollout seed to draw again."
      controls={
        <>
          <NumberField
            label="steps in the solution"
            value={steps}
            onChange={(v) => set({ steps: v, wrongStep: Math.min(values.wrongStep, Math.round(v)) })}
            min={2}
            max={8}
            step={1}
            integer
            slider={false}
          />
          <Select label="wrong step" value={wrongStep} options={wrongOptions} onChange={(v) => set({ wrongStep: v })} />
          <NumberField
            label="step accuracy q"
            value={stepAccuracy}
            onChange={(v) => set({ stepAccuracy: Math.min(1, Math.max(0.05, v)) })}
            min={0.05}
            max={1}
            step={0.01}
          />
          <NumberField
            label="recovery after an error"
            value={recovery}
            onChange={(v) => set({ recovery: Math.min(0.5, Math.max(0, v)) })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="rollouts per prefix"
            value={rollouts}
            onChange={(v) => set({ rollouts: v })}
            min={1}
            max={1024}
            step={1}
            integer
            ladder={[1, 4, 8, 16, 64, 256]}
            slider={false}
          />
          <NumberField
            label="rollout seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        {
          label: 'soft labels',
          value: labels.estimate
            .slice(1)
            .map((v) => formatNumber(v, { digits: 2 }))
            .join('  '),
        },
        { label: 'hard labels', value: labels.hard.slice(1).join('  ') },
        { label: 'outcome label', value: String(labels.outcome) },
        {
          label: 'largest estimated drop',
          value: `step ${worst + 1} (${formatNumber(progress[worst] ?? 0, { digits: 2 })})`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
