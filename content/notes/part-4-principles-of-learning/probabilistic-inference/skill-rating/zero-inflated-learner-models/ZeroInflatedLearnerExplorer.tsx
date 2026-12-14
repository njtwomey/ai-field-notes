import { useCallback, useMemo, useState } from 'react'
import { cartesian, columns, lines, points, type Curve } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useTokens, useHeldRange, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { LearnerModelKind, LearnerModelResult } from '../_shared/learnerModels'
import type { LearnerStudy, LearnerStudyInput } from '../_shared/learner-models.stage'

const fmt = (v: number | undefined, digits = 3) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—'

const MODELS: Record<LearnerModelKind, { name: string; slot: number }> = {
  irt: { name: 'IRT (2PL)', slot: 0 },
  ktm: { name: 'linear KTM', slot: 1 },
  zilm: { name: 'IRT-ZILM', slot: 2 },
}
const ORDER: readonly LearnerModelKind[] = ['irt', 'ktm', 'zilm']
const GROUPS = ['no condition', 'dyslexia', 'dyscalculia', 'SPD', 'two or more']
const COUNTS = ['no condition', 'one condition', 'two or more']
const ZEROS = ['structural (context)', 'incorrect (ability)']

type Baseline = 'irt' | 'ktm'
const BASELINES: { value: Baseline; label: string }[] = [
  { value: 'irt', label: 'IRT (2PL)' },
  { value: 'ktm', label: 'linear KTM' },
]

const padded = (values: number[]): Range => niceRange(padRange(extentOf(values) ?? [-1, 1], 0.05))

/** The last finished result, kept while a new run computes. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function ZeroInflatedLearnerExplorer() {
  const tk = useTokens()
  const [students, setStudents] = useState(120)
  const [inflationRate, setInflationRate] = useState(0.6)
  const [baselineModel, setBaselineModel] = useState<Baseline>('irt')

  const items = 40
  const attempts = 20
  const spread = 2
  const seed = 1
  const maxSteps = 120

  const stages = useMemo(() => {
    const input: LearnerStudyInput = { students, rate: inflationRate, items, attempts, spread, seed, maxSteps }
    return [
      contentStage<undefined, LearnerStudy>({
        name: 'fitting the learner models',
        module: 'skill-rating/_shared/learner-models',
        fn: 'learnerStudy',
        input: () => input,
      }),
    ]
  }, [students, inflationRate])
  const job = useJob<LearnerStudy>({ stages, inputs: [students, inflationRate] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase !== 'done'
  const opacity = stale ? 0.4 : 1

  const of = (m: LearnerModelKind): LearnerModelResult | undefined => run?.results.find((r) => r.model === m)
  const baseline = of(baselineModel)
  const zilm = of('zilm')

  const counts = useMemo(() => (run ? Array.from(run.truth.conditionCount, (c) => Math.min(2, c)) : []), [run])
  const truthAbility = useMemo(() => (run ? Array.from(run.truth.ability) : []), [run])

  const key = run ? `${run.input.students}/${run.input.rate}` : ''
  const abilityRange = useHeldRange(
    padded([
      ...truthAbility,
      ...(baseline ? Array.from(baseline.fit.ability) : []),
      ...(zilm ? Array.from(zilm.fit.ability) : []),
    ]),
    key,
  )
  const biasRange = useHeldRange(
    padded([
      0,
      ...(run?.results ?? []).flatMap((r) => r.equity.groups.map((g) => (Number.isFinite(g.bias) ? g.bias : 0))),
    ]),
    key,
  )
  const zeros = zilm?.zeros
  const zeroX = useMemo(
    () =>
      zeros && run
        ? Array.from(zeros.student, (p, j) => run.truth.ability[p] - run.truth.difficulty[zeros.item[j]])
        : [],
    [zeros, run],
  )
  const zeroRange = useHeldRange(padded(zeroX), key)

  const slots = useMemo(() => [tk.tab0, tk.tab1, tk.tab2], [tk])

  const scatter = useCallback(
    (r: LearnerModelResult | undefined, title: string) => (fig: Figure) => {
      const layers = []
      if (r && run) {
        const fitAbility = Array.from(r.fit.ability)
        const lo = Math.min(...truthAbility, ...fitAbility)
        const hi = Math.max(...truthAbility, ...fitAbility)
        layers.push(
          lines([{ name: '$\\hat\\theta = \\theta$', x: [lo, hi], y: [lo, hi], colour: tk.fg, dash: 'dashed' }]),
        )
        const sets = COUNTS.flatMap((name, g) => {
          const js = counts.flatMap((c, p) => (c === g ? [p] : []))
          return js.length
            ? [
                {
                  name,
                  x: js.map((p) => truthAbility[p]),
                  y: js.map((p) => fitAbility[p]),
                  colour: slots[g],
                  size: 5,
                  opacity,
                },
              ]
            : []
        })
        if (sets.length) layers.push(points(sets))
      }
      return cartesian(layers, {
        figure: fig,
        title,
        aspect: 'equal',
        x: { label: 'true ability θ', limits: abilityRange },
        y: { label: 'estimated ability θ̂', limits: abilityRange },
      })
    },
    [run, truthAbility, counts, slots, opacity, abilityRange, tk],
  )
  const buildBaseline = useMemo(
    () => scatter(baseline, baseline ? MODELS[baseline.model].name : 'Baseline model'),
    [scatter, baseline],
  )
  const buildZilm = useMemo(() => scatter(zilm, 'IRT-ZILM'), [scatter, zilm])

  const groupsByModel = useMemo(
    () => ORDER.map((m) => run?.results.find((r) => r.model === m)?.equity.groups ?? []),
    [run],
  )
  const buildBias = useCallback(
    (fig: Figure) => {
      const bars = ORDER.map((m, j) => ({
        x: groupsByModel[j].map((g) => g.group + (j - 1) * 0.27),
        height: groupsByModel[j].map((g) => (Number.isFinite(g.bias) ? g.bias : 0)),
        width: 0.25,
        name: MODELS[m].name,
        colour: slots[MODELS[m].slot],
        opacity: 0.85 * opacity,
      })).filter((s) => s.x.length > 0)
      return cartesian(
        [
          ...(bars.length ? [columns(bars)] : []),
          lines([
            { name: 'no bias', x: [-0.5, GROUPS.length - 0.5], y: [0, 0], colour: tk.muted, dash: 'dashed' } as Curve,
          ]),
        ],
        {
          figure: fig,
          title: 'Ability bias by condition group',
          x: {
            label: 'group',
            limits: [-0.5, GROUPS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (GROUPS[v] ?? '') : ''),
          },
          y: { label: 'mean θ̂ − θ (bias)', limits: biasRange },
        },
      )
    },
    [groupsByModel, slots, opacity, biasRange, tk],
  )

  const buildZeros = useCallback(
    (fig: Figure) => {
      const zeroKind = zeros ? Array.from(zeros.structural, (s) => (s ? 0 : 1)) : []
      const sets = zeros
        ? ZEROS.flatMap((label, kind) => {
            const pick = zeroKind.flatMap((k, j) => (k === kind ? [j] : []))
            return pick.length
              ? [
                  {
                    name: label,
                    x: pick.map((j) => zeroX[j]),
                    y: pick.map((j) => zeros.posterior[j]),
                    colour: slots[kind],
                    size: 4,
                    opacity,
                  },
                ]
              : []
          })
        : []
      return cartesian(sets.length ? [points(sets)] : [], {
        figure: fig,
        title: 'Structural zero posterior probability',
        x: { label: 'true θ − b of student and item', limits: zeroRange },
        y: { label: 'posterior that zero is structural', limits: [0, 1] },
      })
    },
    [zeros, zeroX, slots, opacity, zeroRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ability estimates with and without zero inflation"
      purpose="Standard learner models attribute every incorrect answer to low ability. When an item format is unsuitable for a neurodivergent student, zeros arise from context rather than inability. IRT-ZILM models structural zeros with probability π, removing ability bias."
      controls={
        <>
          <NumberField
            label="Students"
            value={students}
            onChange={setStudents}
            min={60}
            max={300}
            step={30}
            integer
            ladder={[60, 120, 200]}
          />
          <NumberField
            label="Unsuitable format zero rate r"
            value={inflationRate}
            onChange={setInflationRate}
            min={0.1}
            max={0.9}
            step={0.1}
            ladder={[0.2, 0.4, 0.6, 0.8]}
          />
          <Select label="Baseline model" value={baselineModel} onChange={setBaselineModel} options={BASELINES} />
        </>
      }
      readouts={[
        ...ORDER.map((m) => {
          const r = of(m)
          return {
            label: `${MODELS[m].name}: equity gap · RMSE · test NLL`,
            value: r ? `${fmt(r.equity.gap)} · ${fmt(r.equity.rmse)} · ${fmt(r.test.nll)}` : '—',
          }
        }),
        { label: 'Structural-zero AUROC', value: fmt(zeros?.auroc) },
        ...(job.phase === 'running'
          ? [{ label: job.stageName ?? 'fitting', value: `${Math.round(100 * job.progress)}%` }]
          : []),
      ]}
      caption="Simulated students with abilities $\theta \sim \Gauss(0, 1)$, some with one or more neurodivergent conditions, answer items in several formats; an unsuitable format produces a zero at rate $r$. Top: estimated against true ability for the chosen baseline model (left) and for IRT-ZILM (right), coloured by the number of conditions; the ink dashed line is $\hat\theta = \theta$. The baseline places students who meet unsuitable formats below the diagonal. Bottom left: mean bias $\hat\theta - \theta$ per condition group for IRT, linear KTM and IRT-ZILM. Bottom right: IRT-ZILM's posterior probability that each zero is structural, coloured by whether it was. IRT-ZILM separates structural zeros caused by the format from errors caused by low ability, which reduces the bias."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildBaseline} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildZilm} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildBias} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildZeros} />
      </div>
    </FigureFrame>
  )
}
