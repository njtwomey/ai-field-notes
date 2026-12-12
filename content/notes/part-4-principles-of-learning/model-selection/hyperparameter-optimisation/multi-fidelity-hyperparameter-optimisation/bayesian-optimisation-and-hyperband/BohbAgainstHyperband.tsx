import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../../_shared/figureHooks'
import type { Comparison, ComparisonInput } from './bohb-comparison.stage'

/** The maximum budget R (epochs) and the reduction factor, as in the worked example. */
const R = 81
const ETA = 3
/** Points on the budget axis at which the runs are compared. */
const GRID = 120
/** The budgets of the rungs of Hyperband's brackets for R = 81 and η = 3, the budgets a model can be fitted at. */
const RUNG_BUDGETS = [1, 3, 9, 27, 81]
const RUNG_LABELS = RUNG_BUDGETS.map(String)
/** The final loss of the best configuration of every surface. */
const OPTIMUM = 0.05

/**
 * The final loss of the configuration each method returns, against the budget spent, for random search, Hyperband
 * and BOHB on seeded learning curves over d hyperparameters whose best final loss is known.
 */
export function BohbAgainstHyperband() {
  const { values: state, set } = useParams({ d: 6, crossing: 0.5, noise: 0, rho: 1 / 3, passes: 3, seeds: 8 })
  const { d, crossing, noise, rho, passes, seeds } = state
  // The comparison runs in the stage worker once the controls come to rest.
  const latest = useMemo<ComparisonInput>(
    () => ({ d, crossing, noise, rho, passes, seeds, maxBudget: R, eta: ETA, grid: GRID }),
    [d, crossing, noise, rho, passes, seeds],
  )
  const settled = useSettled(latest)
  const stages = useMemo(
    () => [
      contentStage<undefined, Comparison>({
        name: 'comparing',
        module: 'bayesian-optimisation-and-hyperband/bohb-comparison',
        fn: 'compare',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<Comparison>({ stages, inputs: [settled] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running' || settled !== latest

  const last = GRID - 1
  const total = r?.budgets[last] ?? 1
  const passMarks = useMemo(
    () => (r === undefined ? [] : Array.from({ length: r.input.passes - 1 }, (_, p) => (p + 1) * r.passBudget)),
    [r],
  )
  const lossRange = useHeldRange(
    fitRange(r === undefined ? [OPTIMUM, 0.1] : [...r.random, ...r.hyperband, ...r.bohb, OPTIMUM], [0, 0.1]),
    `${d}|${crossing}`,
  )

  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(r === undefined
            ? []
            : [
                lines([
                  { name: 'random search', x: r.budgets, y: r.random, colour: t.tab0, width: 2, opacity },
                  { name: 'Hyperband', x: r.budgets, y: r.hyperband, colour: t.tab2, width: 2, opacity },
                  { name: 'BOHB', x: r.budgets, y: r.bohb, colour: t.tab1, width: 2, opacity },
                ]),
              ]),
          referenceLines(
            {
              y: [{ value: OPTIMUM, label: 'best possible' }],
              x: passMarks.map((b, k) => ({ value: b, label: `pass ${k + 2}` })),
            },
            { colour: t.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          title: 'final loss of the returned configuration',
          x: { label: 'budget spent (full trainings of 81 epochs)', limits: [0, total] },
          y: { label: 'final loss', limits: lossRange },
        },
      ),
    [r, passMarks, total, lossRange, opacity, t],
  )
  const buildModel = useCallback(
    (fig: Figure) =>
      cartesian(
        r === undefined || r.modelBudgets.length === 0
          ? []
          : [
              points([
                {
                  name: 'model budget',
                  x: r.modelBudgets.map((m) => m.spent),
                  y: r.modelBudgets.map((m) => RUNG_BUDGETS.indexOf(m.budget)),
                  colour: t.tab1,
                  opacity,
                },
              ]),
            ],
        {
          figure: fig,
          title: "BOHB's model budget (first seed)",
          x: { label: 'budget spent (full trainings of 81 epochs)', limits: [0, total] },
          y: {
            label: 'epochs',
            limits: [-0.5, RUNG_LABELS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (RUNG_LABELS[v] ?? '') : ''),
          },
        },
      ),
    [r, total, opacity, t],
  )

  return (
    <FigureFrame
      readouts={[
        {
          label: 'random search',
          value: r ? formatNumber(r.random[last]) : '—',
          group: `after ${formatNumber(total)} full trainings`,
        },
        {
          label: 'Hyperband',
          value: r ? formatNumber(r.hyperband[last]) : '—',
          group: `after ${formatNumber(total)} full trainings`,
        },
        {
          label: 'BOHB',
          value: r ? formatNumber(r.bohb[last]) : '—',
          group: `after ${formatNumber(total)} full trainings`,
        },
        { label: 'best possible', value: formatNumber(OPTIMUM), group: `after ${formatNumber(total)} full trainings` },
        {
          label: 'configurations drawn at random',
          value: r ? `${Math.round(100 * r.randomShare)}%` : '—',
          group: 'BOHB',
        },
      ]}
      width="fill"
      height="auto"
      title="BOHB, Hyperband and random search at equal budget"
      caption="Seeded learning curves over d hyperparameters in [0, 1]: each configuration's loss falls as a power law from its value at 1 epoch to its final value at R = 81 epochs, which is a smooth bowl with its minimum 0.05 at a random centre. The crossing κ sets how often a configuration that starts well ends badly. Top: the true final loss of the configuration each method would return (the one with the lowest loss seen), against the budget spent, averaged over the seeds. Random search trains every configuration to 81 epochs; Hyperband runs its five brackets with η = 3, repeated for each pass; BOHB runs the same brackets with a fraction ρ of configurations drawn at random and the rest from its density model. ρ = 1 turns BOHB into Hyperband. Bottom: the budget whose results BOHB's model is fitted to when each bracket draws its configurations, for the first seed. The model starts on cheap budgets and moves up to 81 epochs as results accumulate there."
      controls={
        <>
          <NumberField
            label="hyperparameters d"
            value={d}
            onChange={(v) => set({ d: v })}
            min={1}
            max={10}
            integer
            ladder={[2, 4, 6, 8]}
            slider={false}
          />
          <NumberField
            label="crossing κ"
            value={crossing}
            onChange={(v) => set({ crossing: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.05}
            ladder={[0, 0.005, 0.01]}
            slider={false}
          />
          <NumberField
            label="random fraction ρ"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={1}
            ladder={[0, 1 / 3, 1]}
            slider={false}
          />
          <NumberField
            label="Hyperband passes"
            value={passes}
            onChange={(v) => set({ passes: v })}
            min={1}
            max={5}
            integer
            ladder={[1, 2, 3, 5]}
            slider={false}
          />
          <NumberField
            label="seeds"
            value={seeds}
            onChange={(v) => set({ seeds: v })}
            min={1}
            max={20}
            integer
            ladder={[4, 8, 16]}
            slider={false}
          />
        </>
      }
    >
      <div className="flex flex-col gap-2">
        {job.phase === 'running' && (
          <div className="text-xs text-muted-foreground">
            {job.stageName}… {Math.round(100 * job.progress)}%
          </div>
        )}
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={buildLoss} />
        <ResponsiveChart aspect={720 / 140} narrowAspect={2.6} build={buildModel} />
      </div>
    </FigureFrame>
  )
}
