import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { StreamDrift } from 'omai-engine/data'
import { contentStage } from '@/workers/stage'
import type { EnsembleInput, EnsembleMethod, EnsembleResult } from '../_shared/online-ensembles'
import { windowAverage } from '../_shared/stream-learners'

const LENGTH = 3000
const DRIFTS = [
  { value: 'abrupt', label: 'abrupt' },
  { value: 'gradual', label: 'gradual' },
  { value: 'incremental', label: 'incremental' },
  { value: 'recurring', label: 'recurring' },
] as const

/**
 * Prequential accuracy of one Hoeffding tree, online bagging, online boosting and ADWIN bagging on one drifting
 * stream, trained in the stage worker.
 */
export function OnlineEnsembles() {
  const { values: fig, set } = useParams({
    members: 10,
    drift: 'abrupt' as StreamDrift,
    noise: 0.1,
    window: 200,
    seed: 1,
  })
  const { members, drift, noise, window: width, seed } = fig
  const t = useTokens()

  const input: EnsembleInput = useMemo(
    () => ({ members, drift, noise, seed, length: LENGTH, dim: 2 }),
    [members, drift, noise, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, EnsembleResult>({
        name: 'learning the stream',
        module: 'streaming-and-incremental-learning/_shared/online-ensembles',
        fn: 'ensembleRuns',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<EnsembleResult>({ stages, inputs: [input] })
  const result = job.result

  const methods = useMemo(
    () =>
      [
        { key: 'single', name: 'one Hoeffding tree', colour: t.tab0 },
        { key: 'bagging', name: `online bagging, ${members} trees`, colour: t.tab1 },
        { key: 'boosting', name: `online boosting, ${members} trees`, colour: t.tab2 },
        { key: 'adwin', name: `ADWIN bagging, ${members} trees`, colour: t.tab3 },
      ] as { key: EnsembleMethod; name: string; colour: string }[],
    [members, t],
  )
  const curves = useMemo(
    () =>
      result ? methods.map((m) => windowAverage(result.correct[m.key], width)) : methods.map(() => [] as number[]),
    [result, methods, width],
  )
  const steps = useMemo(
    () => (result ? Array.from({ length: result.correct.single.length }, (_, i) => i + 1) : []),
    [result],
  )

  const build = useCallback(
    (f: Figure) => {
      const drifts = result?.changepoints ?? []
      const replacements = result?.replacements ?? []
      return cartesian(
        [
          lines([
            ...methods.map((m, i) => ({ name: m.name, x: steps, y: curves[i] ?? [], colour: m.colour })),
            { name: 'chance', x: [0, LENGTH], y: [0.5, 0.5], colour: t.muted, dash: 'dotted' as const, width: 1 },
            {
              name: 'drift point',
              x: drifts.flatMap((p) => [p, p, Number.NaN]),
              y: drifts.flatMap(() => [0, 1, Number.NaN]),
              colour: t.fg,
              dash: 'dashed' as const,
              width: 1,
            },
          ]),
          points(
            [
              {
                name: 'ADWIN replaces a tree',
                x: replacements,
                y: replacements.map(() => 0.03),
                colour: t.fg,
                symbol: 'diamond' as const,
                size: 5,
              },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: f,
          x: { label: 'examples $t$', limits: [0, LENGTH] },
          y: { label: `accuracy over the last ${width} examples`, limits: [0, 1] },
        },
      )
    },
    [result, methods, curves, steps, width, t],
  )

  const mean = (v: readonly number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0)
  const busy = job.phase !== 'done'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Online ensembles of Hoeffding trees on a drifting stream"
      caption={`A stream of ${LENGTH} examples with two standard normal features and two classes; each concept is a linear boundary through the origin, the concept changes at the dashed lines, and a share of the labels (the noise) is replaced by a random class. Each method predicts every example before it learns from it, so each curve is a prequential accuracy over a sliding window. Online bagging gives each tree each example a Poisson(1) number of times; online boosting raises the Poisson rate of an example for the next tree when the current tree gets it wrong; ADWIN bagging is online bagging with an ADWIN detector on each tree's errors, and the diamonds mark the steps at which it replaced the tree with the worst recent error by a new one. A Hoeffding tree never revises a split and its leaves count every example since they were made, so the single tree and plain bagging recover slowly or not at all after a drift. Trained in your browser's worker${busy ? ' (running…)' : ''}.`}
      controls={
        <>
          <NumberField
            label="trees per ensemble"
            value={members}
            onChange={(v) => set({ members: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 5, 10, 20]}
          />
          <Select label="drift" value={drift} options={DRIFTS} onChange={(v) => set({ drift: v as StreamDrift })} />
          <NumberField
            label="label noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.05}
          />
          <NumberField
            label="window (examples)"
            value={width}
            onChange={(v) => set({ window: v })}
            min={10}
            max={1000}
            step={10}
            integer
            ladder={[50, 200, 500]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...methods.map((m) => ({
          label: `mean accuracy: ${m.name}`,
          value: result ? formatNumber(mean(result.correct[m.key])) : '…',
        })),
        { label: 'trees replaced by ADWIN bagging', value: result ? result.replacements.length : '…' },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
