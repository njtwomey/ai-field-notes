import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { successiveHalvingSchedule, type SimulatedEvaluation } from 'omai-engine/tune'
import { learningCurves, scheduleBudget, simulate, spentOf } from '../_shared/learningCurves'

const SEEDS = 100
/** The opening seed: its best configuration ranks fourth at budget 1, so rung 0 drops it. */
const SEED = 50

/** Budgets 1, 2, …, R: the curves are tabulated at every integer budget. */
const budgetsTo = (R: number) => Array.from({ length: R }, (_, i) => i + 1)

/** One polyline through several curves, each cut at its own last budget, separated by NaN. */
function joined(rows: number[][], configs: number[], upTo: (i: number) => number) {
  const x: number[] = []
  const y: number[] = []
  for (const i of configs) {
    const last = upTo(i)
    if (last < 1) continue
    for (let t = 1; t <= last; t++) {
      x.push(t)
      y.push(rows[i][t - 1])
    }
    x.push(NaN)
    y.push(NaN)
  }
  return { x, y }
}

/** The run after each rung: the evaluations so far, the rung's own, who is still in the race, and the budget spent. */
interface RungStep {
  readonly rung: number
  readonly budget: number
  readonly evaluations: readonly SimulatedEvaluation[]
  readonly evaluated: readonly SimulatedEvaluation[]
  readonly alive: ReadonlySet<number>
  readonly spent: number
  /** The best evaluation of the highest rung reached. */
  readonly incumbent: SimulatedEvaluation | undefined
}

/**
 * Successive halving run over a seeded family of learning curves: which configurations each rung keeps, how far each
 * was trained, and whether the configuration with the best final loss survives. A second readout repeats the run
 * over 100 seeds.
 */
export function SuccessiveHalvingRun() {
  const { values: state, set } = useParams({
    n: 9,
    eta: 3,
    maxBudget: 9,
    crossing: 0.5,
    noise: 0,
    seed: SEED,
    hidden: true as boolean,
  })
  const { n, eta, maxBudget, crossing, noise, seed, hidden } = state

  const result = useMemo(() => {
    const curves = learningCurves(keyFromPath(0, 'successive-halving', seed), {
      n,
      budgets: budgetsTo(maxBudget),
      crossing,
      noise,
    })
    const schedule = successiveHalvingSchedule({
      nConfigs: n,
      minResource: 1,
      maxResource: maxBudget,
      reductionFactor: eta,
    })
    const rungs = schedule.brackets[0].rungs
    // One worker: the rungs run one after another, so the run after rung k is every evaluation of rungs 0 to k.
    const end = simulate(curves, schedule)
    const steps: RungStep[] = [
      {
        rung: -1,
        budget: 0,
        evaluations: [],
        evaluated: [],
        alive: new Set(curves.values.map((_, i) => i)),
        spent: 0,
        incumbent: undefined,
      },
      ...rungs.map((g, k): RungStep => {
        const evaluations = end.evaluations.filter((e) => e.rung <= k)
        const evaluated = evaluations.filter((e) => e.rung === k)
        const promoted = end.promotions.filter((p) => p.rung === k + 1).map((p) => p.config)
        const alive = new Set(k < rungs.length - 1 ? promoted : evaluated.map((e) => e.config))
        const incumbent = evaluated.reduce<SimulatedEvaluation | undefined>(
          (b, e) => (b === undefined || e.loss < b.loss ? e : b),
          undefined,
        )
        return { rung: k, budget: g.resource, evaluations, evaluated, alive, spent: spentOf(evaluations), incumbent }
      }),
    ]
    return {
      observed: curves.values,
      clean: curves.clean,
      final: curves.final,
      best: curves.best,
      rungBudgets: rungs.map((g) => g.resource),
      budget: scheduleBudget(schedule),
      steps,
    }
  }, [n, eta, maxBudget, crossing, noise, seed])

  // The same schedule over many seeds: how often the best configuration reaches the last rung. It reruns once the
  // controls come to rest.
  const inputs = useMemo(() => ({ n, eta, maxBudget, crossing, noise }), [n, eta, maxBudget, crossing, noise])
  const settled = useSettled(inputs)
  const repeated = useMemo(() => {
    const budgets = budgetsTo(settled.maxBudget)
    const schedule = successiveHalvingSchedule({
      nConfigs: settled.n,
      minResource: 1,
      maxResource: settled.maxBudget,
      reductionFactor: settled.eta,
    })
    const top = schedule.brackets[0].rungs.length - 1
    let survived = 0
    let regret = 0
    for (let s = 0; s < SEEDS; s++) {
      const curves = learningCurves(keyFromPath(0, 'successive-halving/repeat', s), {
        n: settled.n,
        budgets,
        crossing: settled.crossing,
        noise: settled.noise,
      })
      const end = simulate(curves, schedule)
      if (end.evaluations.some((e) => e.config === curves.best && e.rung === top)) survived++
      if (end.incumbent) regret += curves.final[end.incumbent.config] - curves.final[curves.best]
    }
    return { survived: survived / SEEDS, regret: regret / SEEDS }
  }, [settled])

  const count = result.steps.length
  const playback = usePlayback(count, { fps: 60 })
  // A new run opens at its start.
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const at = Math.min(playback.frame, count - 1)
  const now = result.steps[at]

  // How far each configuration has been trained by this step, and whether it is still in the race.
  const reached = new Array<number>(n).fill(0)
  for (const e of now.evaluations) reached[e.config] = Math.max(reached[e.config], e.budget)
  const all = Array.from({ length: n }, (_, i) => i)
  const live = joined(
    result.observed,
    all.filter((i) => now.alive.has(i) && i !== result.best),
    (i) => reached[i],
  )
  const dropped = joined(
    result.observed,
    all.filter((i) => !now.alive.has(i) && i !== result.best),
    (i) => reached[i],
  )
  const unseen = joined(result.clean, all, () => maxBudget)
  const bestPath = joined(result.observed, [result.best], (i) => reached[i])
  const bestAlive = now.alive.has(result.best)
  const allFull = n * maxBudget
  const incumbent = now.incumbent

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(hidden
              ? [{ name: 'not yet seen', x: unseen.x, y: unseen.y, colour: t.muted, width: 1, opacity: 0.45 }]
              : []),
            { name: 'stopped', x: dropped.x, y: dropped.y, colour: t.muted, width: 1.5, opacity: 0.7 },
            { name: 'still training', x: live.x, y: live.y, colour: t.tab1, width: 1.5 },
            ...(hidden
              ? [
                  {
                    name: 'best final loss (unseen part)',
                    x: budgetsTo(maxBudget),
                    y: result.clean[result.best],
                    colour: t.fg,
                    width: 1,
                    opacity: 0.45,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            ...(bestPath.x.length > 0
              ? [{ name: 'best final loss', x: bestPath.x, y: bestPath.y, colour: t.fg, width: 2 }]
              : []),
          ]),
          ...(at > 0
            ? [
                points([
                  {
                    name: 'earlier evaluations',
                    x: now.evaluations.map((e) => e.budget),
                    y: now.evaluations.map((e) => e.loss),
                    colour: t.muted,
                    size: 5,
                    opacity: 0.45,
                  },
                  {
                    name: 'evaluated at this rung',
                    x: now.evaluated.map(() => now.budget),
                    y: now.evaluated.map((e) => e.loss),
                    colour: t.tab1,
                    size: 7,
                  },
                ]),
              ]
            : []),
          referenceLines(
            { x: result.rungBudgets.map((b, k) => ({ value: b, label: `r${k} = ${b}` })) },
            { colour: t.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          // A margin left of budget 1 keeps the first rung's label inside the plot, off the y tick labels; the
          // margin's own end (0.85) gets no tick label.
          x: {
            label: 'budget (epochs)',
            scale: 'log',
            limits: [0.85, maxBudget],
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: 'validation loss', limits: [0, 1.05] },
        },
      ),
    [hidden, unseen, dropped, live, bestPath, result, maxBudget, at, now, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Successive halving over learning curves"
      caption={`Each line is one configuration's validation loss against its training budget, from a seeded family of power-law curves whose final losses are known. The crossing $\\kappa$ sets how often a curve that starts well ends badly. Step through the rungs: at each rung every surviving configuration is trained to the rung's budget (vertical lines), the best $1/\\eta$ are kept (orange) and the rest stop (grey). The configuration with the lowest final loss is drawn in ink, dashed beyond the point it was trained to. With the opening settings ($n = 9$, $\\eta = 3$, $R = 9$, $\\kappa = 0.5$, no noise, seed ${SEED}) it ranks fourth at budget 1 and is dropped, as in the worked example. The last readouts repeat the run over 100 seeds.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="configurations $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={243}
            integer
            ladder={[9, 27, 81]}
          />
          <NumberField
            label="reduction factor $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={2}
            max={6}
            integer
            ladder={[2, 3, 4]}
          />
          <NumberField
            label="maximum budget $R$ (epochs)"
            value={maxBudget}
            onChange={(v) => set({ maxBudget: v })}
            min={2}
            max={81}
            integer
            ladder={[9, 27, 81]}
          />
          <NumberField
            label="crossing $\kappa$"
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
            max={0.1}
            ladder={[0, 0.01, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <Toggle label="show the unseen rest of each curve" value={hidden} onChange={(v) => set({ hidden: v })} />
          <div className="w-full">
            <Player controller={playback} stamp={(p) => (p === 0 ? 'start' : `rung ${p - 1}`)} />
          </div>
        </>
      }
      readouts={[
        {
          label: 'rung',
          value: at === 0 ? 'none yet' : `${now.rung}: ${now.evaluated.length} at budget ${now.budget}`,
        },
        { label: 'budget spent', value: `${now.spent} of ${result.budget} (${allFull} to train all to R)` },
        { label: 'best configuration still in the race', value: bestAlive ? 'yes' : 'no' },
        {
          label: 'final loss: incumbent / best',
          value: incumbent
            ? `${formatNumber(result.final[incumbent.config])} / ${formatNumber(result.final[result.best])}`
            : `— / ${formatNumber(result.final[result.best])}`,
        },
        { label: `best survives, over ${SEEDS} seeds`, value: `${Math.round(100 * repeated.survived)}%` },
        { label: 'mean regret of the result', value: formatNumber(repeated.regret) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
