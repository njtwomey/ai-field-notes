import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { TuningCurve, TuningInput } from '../_shared/tuning'

/** Validation error against boosting rounds for two learning rates and two depths, with the early-stopping rounds. */
export function TuningCurves() {
  const t = useTokens()
  const { values, set } = useParams({ rounds: 300, rateA: 0.3, rateB: 0.1, depthA: 2, depthB: 6, patience: 20 })
  const { rounds, rateA, rateB, depthA, depthB, patience } = values
  const input = useMemo(
    (): TuningInput => ({ rounds, rates: [rateA, rateB], depths: [depthA, depthB], patience, seed: 1 }),
    [rounds, rateA, rateB, depthA, depthB, patience],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, TuningCurve[]>({
        name: 'boosting four configurations',
        module: 'trees-and-ensembles/_shared/tuning',
        fn: 'curves',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<TuningCurve[]>({ stages, inputs: [input] })
  const [last, setLast] = useState<TuningCurve[] | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last ?? []

  const view = useMemo(() => {
    const best = run.length ? Math.min(...run.map((c) => c.valid[c.best])) : 1
    const rateColour = (rate: number) => (rate === run[0]?.rate ? t.tab0 : t.tab1)
    return {
      limits: [0.9 * best, 2.2 * best] as [number, number],
      curves: run.map((c) => ({
        name: `ν = ${formatNumber(c.rate)}, depth ${c.depth}`,
        x: c.valid.map((_, m) => m),
        y: c.valid,
        colour: rateColour(c.rate),
        width: 2,
        ...(c.depth === run[0]?.depth ? {} : { dash: 'dashed' as const }),
      })),
      stops: { x: run.map((c) => c.stop), y: run.map((c) => c.valid[c.stop]) },
    }
  }, [run, t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(view.curves),
          points([{ name: 'early stop', ...view.stops, colour: t.fg, symbol: 'diamond', size: 11 }]),
        ],
        {
          figure: fig,
          x: { label: 'boosting round', limits: [0, rounds] },
          y: { label: 'validation mean squared error', limits: view.limits },
        },
      ),
    [view, rounds, t],
  )

  const status = job.phase === 'running' ? ` (boosting… ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning rate, depth and early stopping"
      caption={`Friedman's first regression problem (noise variance 1): omai's gradient boosting with squared loss on 500 training rows, for each pairing of two learning rates (colour) and two tree depths (solid and dashed). The curves are the validation error after each round on 500 held-out rows. A diamond marks where early stopping with a patience of ${patience} rounds ends: the best round so far, once ${patience} further rounds have not beaten it. Readouts give the error of each stopped model on 2000 test rows the stopping rule never saw. A smaller rate takes proportionally more rounds to reach its minimum and its curve is flatter around it; with too few rounds it never gets there. Deeper trees reach their minimum sooner and overfit sooner; this target has only one two-way interaction, so depth 2 is enough.${status}`}
      controls={
        <>
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={20}
            max={1500}
            step={10}
            integer
            ladder={[100, 300, 1000]}
            slider={false}
          />
          <NumberField
            label="learning rate A"
            value={rateA}
            onChange={(v) => set({ rateA: v })}
            min={0.005}
            max={1}
            step={0.005}
            ladder={[0.03, 0.1, 0.3, 1]}
            slider={false}
          />
          <NumberField
            label="learning rate B"
            value={rateB}
            onChange={(v) => set({ rateB: v })}
            min={0.005}
            max={1}
            step={0.005}
            ladder={[0.03, 0.1, 0.3, 1]}
            slider={false}
          />
          <NumberField
            label="depth A"
            value={depthA}
            onChange={(v) => set({ depthA: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="depth B"
            value={depthB}
            onChange={(v) => set({ depthB: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="patience"
            value={patience}
            onChange={(v) => set({ patience: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[10, 20, 50]}
          />
        </>
      }
      readouts={run.map((c) => ({
        label: `ν ${formatNumber(c.rate)}, depth ${c.depth}`,
        value: `stop ${c.stop}, test ${formatNumber(c.test[c.stop])}`,
      }))}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
