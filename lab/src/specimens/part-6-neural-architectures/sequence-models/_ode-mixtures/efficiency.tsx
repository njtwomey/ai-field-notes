/**
 * "Neural ODEs with stochastic vector field mixtures: efficiency": the forward-evaluation analysis of §4.3 (fig. 11),
 * computed here. VF, VF with TVLoss, SVFM and SVFM with TVLoss are trained in the page's worker on one dataset
 * (svfm-run.ts nfeStudy, composed on omai-engine); every instance's realised path is then solved alone by Dormand–Prince
 * at several tolerances, and its function evaluations (NFE) are set beside the NFE of the whole set solved as one system
 * and beside the variance of its VF along the path.
 */
import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, heatmap, histogram, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import {
  architecture,
  f3,
  FIELD_DEFAULTS,
  FieldControls,
  meanOf,
  PI_DEFAULTS,
  PiControls,
  SELECTIONS,
  solverDefaults,
  SolverControls,
  type Selection,
} from './shared'
import type { NfeJob, NfeStudy, NfeStudyModel } from './svfm-run'
import { createNfeWorker, present, tab, TRAIN_DEFAULTS, TrainingControls } from './view-kit'

const DATA = [
  { value: 'moons', label: 'moons' },
  { value: 'circles', label: 'nested circles' },
  { value: 'xor', label: 'XOR' },
] as const
type DataKind = (typeof DATA)[number]['value']
const POINTS: readonly { value: number; label: string }[] = [
  { value: 300, label: '300' },
  { value: 1000, label: '1,000' },
]
const COMPONENTS: readonly { value: number; label: string }[] = [2, 4, 8].map((k) => ({ value: k, label: String(k) }))
const TOLERANCES = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
const LABELS = ['VF', 'VF + TVLoss', 'SVFM', 'SVFM + TVLoss']
const LAMBDA_LADDER = [0.01, 0.1, 1]

const DEFAULTS = {
  data: 'moons' as DataKind,
  n: 1000,
  components: 4,
  selection: 'pick-and-stick' as Selection,
  lambdaT: 0.1,
  lambdaV: 0.1,
  ...PI_DEFAULTS,
  ...FIELD_DEFAULTS,
  // Sampled paths are not drawn here (the study measures every instance), so the solver row hides its count.
  ...solverDefaults(5, null),
  shown: 0,
  ...TRAIN_DEFAULTS,
}
type Values = typeof DEFAULTS

/** The worker job: the data and the four models of fig. 11, trained in turn and measured at every tolerance. */
function jobOf(v: Values): NfeJob {
  const tv = { transport: true, variance: true, transportWeight: v.lambdaT, varianceWeight: v.lambdaV }
  const mix = { components: v.components, stochastic: true, selection: v.selection }
  const models: NfeStudyModel[] = [
    { label: LABELS[0] },
    { label: LABELS[1], losses: tv },
    { label: LABELS[2], ...mix },
    { label: LABELS[3], ...mix, losses: tv },
  ]
  return {
    data: { kind: 'classes', set: v.data, n: v.n, seed: v.seed + 1 },
    study: {
      models,
      training: { ...architecture(v, v, { ...v, shown: null }), steps: v.steps, learningRate: v.learningRate },
      tolerances: TOLERANCES,
      seed: v.seed,
    },
  }
}

export function SvfmEfficiencyShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams(DEFAULTS)
  const trained = useWorkerRun<Values, NfeStudy>(v, jobOf, createNfeWorker, 'study')
  const study = trained.shown?.result ?? null
  const [tolIndex, setTolIndex] = useState(2)
  const tol = Math.min(tolIndex, TOLERANCES.length - 1)
  const results = useMemo(() => study?.results ?? [], [study])
  const pending = !trained.shown ? (trained.running ? 'training…' : 'press Run to start') : undefined
  const status = trained.running
    ? 'model ' +
      Math.min(4, Math.floor(trained.progress * 4) + 1) +
      ' of 4 (' +
      Math.round(100 * trained.progress) +
      '%)'
    : study
      ? results.length + ' models trained and measured' + (study.error ? ' (stopped: ' + study.error + ')' : '')
      : ''

  const maxNfe = useMemo(() => {
    let m = 10
    for (const r of results) for (const value of r.perInstance[tol]) m = Math.max(m, value)
    return m
  }, [results, tol])
  const binWidth = Math.max(1, Math.ceil(maxNfe / 40))
  const bins = Math.ceil((maxNfe + binWidth) / binWidth)

  const buildHistogram = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = present([
        ...results.map((r, i) =>
          histogram(Array.from(r.perInstance[tol]), {
            bins,
            range: [0, bins * binWidth],
            name: r.label,
            colour: tab(t, i),
            opacity: 0.45,
          }),
        ),
        results.length > 0 &&
          lines(
            results.map((r, i) => ({
              name: r.label + ' (all as one)',
              x: [r.batch[tol], r.batch[tol]],
              y: [
                0,
                Math.max(
                  1,
                  ...countsTop(
                    results.map((q) => q.perInstance[tol]),
                    binWidth,
                  ),
                ),
              ],
              colour: tab(t, i),
              dash: 'dashed' as const,
              width: 1.5,
            })),
          ),
      ])
      return cartesian(layers, {
        figure: fig,
        title: pending ?? 'NFE per instance at rtol ' + TOLERANCES[tol],
        x: { label: 'NFE per instance', limits: [0, bins * binWidth] },
        y: { label: 'instances', limits: { kind: 'auto', includeZero: true } },
      })
    },
    [results, tol, bins, binWidth, pending, t],
  )
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        results.length > 0
          ? [
              lines(
                results.flatMap((r, i) => [
                  {
                    name: r.label,
                    x: TOLERANCES,
                    y: r.perInstance.map((a) => meanOf(a)),
                    colour: tab(t, i),
                    markers: true,
                  },
                  {
                    name: r.label + ' (all as one)',
                    x: TOLERANCES,
                    y: r.batch,
                    colour: tab(t, i),
                    dash: 'dashed' as const,
                  },
                ]),
              ),
              lines([
                {
                  name: 'rtol shown',
                  x: [TOLERANCES[tol], TOLERANCES[tol]],
                  y: [1, 10 * maxNfe],
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'NFE against the tolerance',
          legend: false,
          x: { label: 'relative tolerance', scale: 'log', limits: [1e-6, 1e-2] },
          y: { label: 'NFE', scale: 'log' },
        },
      ),
    [results, tol, maxNfe, t],
  )
  const buildScatter = useCallback(
    (fig: Figure) =>
      cartesian(
        results.length > 0
          ? [
              points(
                results.map((r, i) => ({
                  name: r.label,
                  x: Array.from(r.fieldVariance, (value) => Math.max(value, 1e-8)),
                  y: Array.from(r.perInstance[tol]),
                  colour: tab(t, i),
                  size: 3,
                  opacity: 0.6,
                  outline: false,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'NFE against the variance of the VF',
          legend: false,
          x: { label: 'variance of the VF along the path', scale: 'log' },
          y: { label: 'NFE per instance', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [results, tol, t],
  )
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        results.length > 0
          ? [
              bars(
                results.map((r) => r.label),
                [
                  { name: 'mean per instance', values: results.map((r) => meanOf(r.perInstance[tol])), colour: t.tab5 },
                  { name: 'all as one system', values: results.map((r) => r.batch[tol]), colour: t.tab6 },
                ],
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'by model (loss setting)',
          y: { label: 'NFE', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [results, tol, t],
  )

  const controls = (
    <div className="flex w-full flex-col gap-3">
      <ControlPanel title="1 · data and models" columns={3}>
        <Select label="data" value={v.data} options={DATA} onChange={(data) => set({ data })} />
        <Choice label="points" value={v.n} options={POINTS} onChange={(n) => set({ n })} />
        <Choice
          label="SVFM components K"
          value={v.components}
          options={COMPONENTS}
          onChange={(components) => set({ components })}
        />
        <Select
          label="component selection"
          value={v.selection}
          options={SELECTIONS}
          onChange={(selection) => set({ selection })}
        />
        <NumberField
          label="TVLoss: λ of TLoss"
          value={v.lambdaT}
          onChange={(lambdaT) => set({ lambdaT })}
          min={1e-6}
          log
          ladder={LAMBDA_LADDER}
        />
        <NumberField
          label="TVLoss: λ of VLoss"
          value={v.lambdaV}
          onChange={(lambdaV) => set({ lambdaV })}
          min={1e-6}
          log
          ladder={LAMBDA_LADDER}
        />
      </ControlPanel>
      <PiControls values={v} onChange={set} />
      <FieldControls values={v} onChange={set} />
      <SolverControls values={{ ...v, shown: null }} onChange={({ shown: _shown, ...p }) => set(p)} />
      <TrainingControls values={v} onChange={set} title="2 · training" stepsLabel="iterations per model" />
      <TrainBar run={trained} status={status} label="Run" />
      <ControlPanel title="view" columns={2}>
        <Select
          label="tolerance shown (rtol)"
          value={tol}
          options={TOLERANCES.map((r, i) => ({ value: i, label: String(r) }))}
          onChange={setTolIndex}
        />
      </ControlPanel>
    </div>
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Work per instance"
        purpose="How many function evaluations each instance needs under each model, against the single number usually reported."
        controls={controls}
        readouts={results.map((r) => ({
          label: r.label,
          value:
            'acc ' + f3(r.accuracy) + ' · NFE mean ' + f3(meanOf(r.perInstance[tol])) + ' · all as one ' + r.batch[tol],
        }))}
        caption={
          'The NFE study of svfm-run.ts (composed on omai-engine): the four models are trained in turn in the page' +
          "'" +
          's worker (Adam, minibatches of 50, grid of 5 intervals; the fields as set below, π linear by default, since π only chooses which field and the fields carry the dynamics), then each instance' +
          "'" +
          's realised path (one component draw and one field sample, held for the solve) is solved alone by omai solveIvp (Dormand–Prince RK45), which gives every instance its own steps, at rtol 10⁻² … 10⁻⁶ (atol = rtol/100). Top left: the NFE of each instance at the tolerance chosen below; the dashed lines mark the NFE of all instances solved as one system (one step size for every instance, error measured over every coordinate), the number usually reported for a model, which the hardest instances set. Top right: the mean NFE per instance (solid) and the NFE of the whole set (dashed) against the tolerance. Bottom left: each instance' +
          "'" +
          's NFE against the variance of its VF along its path (VLoss for that instance): a constant VF makes the embedded error estimate vanish (eq. 16), so a few long steps pass. Bottom right: the mean per instance and the whole-set NFE by model. The counts include Dormand–Prince' +
          "'" +
          's start (the initial step selection), and under forward filtering each grid interval is a fresh solve.' +
          (study?.error ? ' Run stopped: ' + study.error : '')
        }
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1.4} build={buildHistogram} />
          <ResponsiveChart aspect={1.4} build={buildSweep} />
          <ResponsiveChart aspect={1.4} build={buildScatter} />
          <ResponsiveChart aspect={1.4} build={buildBars} />
        </div>
      </FigureFrame>
      <PairFigure study={study} tol={tol} />
    </>
  )
}

/** The tallest bin of each set of counts at a bin width (for the height of the dashed markers). */
function countsTop(sets: readonly Int32Array[], width: number): number[] {
  return sets.map((a) => {
    const counts = new Map<number, number>()
    let top = 0
    for (const value of a) {
      const b = Math.floor(value / width)
      const c = (counts.get(b) ?? 0) + 1
      counts.set(b, c)
      top = Math.max(top, c)
    }
    return top
  })
}

/** Fig. 11's right column: one model's NFE against another's, instance by instance, with the savings. */
function PairFigure({ study, tol }: { study: NfeStudy | null; tol: number }) {
  const t = useTokens()
  const results = useMemo(() => study?.results ?? [], [study])
  const [pair, setPair] = useState<[number, number]>([0, 3])
  const a = Math.min(pair[0], Math.max(0, results.length - 1))
  const b = Math.min(pair[1], Math.max(0, results.length - 1))
  const grid = useMemo(() => {
    if (results.length < 2 || a === b) return null
    const xa = results[a].perInstance[tol]
    const xb = results[b].perInstance[tol]
    let m = 1
    for (let i = 0; i < xa.length; i++) m = Math.max(m, xa[i], xb[i])
    const bins = 30
    const w = Math.ceil((m + 1) / bins)
    const z = Array.from({ length: bins }, () => new Array<number>(bins).fill(0))
    let saved = 0
    let fewer = 0
    for (let i = 0; i < xa.length; i++) {
      z[Math.min(bins - 1, Math.floor(xb[i] / w))][Math.min(bins - 1, Math.floor(xa[i] / w))]++
      saved += xa[i] - xb[i]
      if (xb[i] < xa[i]) fewer++
    }
    const centres = Array.from({ length: bins }, (_, i) => (i + 0.5) * w)
    return {
      z: z.map((r) => r.map((c) => (c > 0 ? c : Number.NaN))),
      centres,
      top: bins * w,
      saved,
      share: fewer / xa.length,
    }
  }, [results, a, b, tol])
  const options = (study?.labels ?? LABELS).map((l, i) => ({ value: i, label: l }))
  const title = grid
    ? results[b].label +
      ' saves ' +
      grid.saved +
      ' NFEs (' +
      Math.round(100 * grid.share) +
      '% of instances need fewer)'
    : 'choose two trained models'
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        grid
          ? [
              heatmap(grid.z, { x: grid.centres, y: grid.centres, ramp: 'blues', smooth: 'cells', label: 'instances' }),
              lines([
                { name: 'equal work', x: [0, grid.top], y: [0, grid.top], colour: t.fg, dash: 'dashed', width: 1.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title,
          legend: false,
          aspect: 'equal',
          x: { label: 'NFE, ' + (results[a]?.label ?? 'model A'), limits: [0, grid?.top ?? 100] },
          y: { label: 'NFE, ' + (results[b]?.label ?? 'model B'), limits: [0, grid?.top ?? 100] },
        },
      ),
    [grid, title, results, a, b, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Instance by instance"
      purpose="One model's work against another's for every instance: which instances get cheaper, and by how much."
      controls={
        <ControlPanel title="models" columns={2}>
          <Select label="across (x)" value={a} options={options} onChange={(x) => setPair([x, b])} />
          <Select label="up (y)" value={b} options={options} onChange={(y) => setPair([a, y])} />
        </ControlPanel>
      }
      caption="Each cell counts the instances that took that many evaluations under the model across (x) and the model up (y), at the tolerance chosen above; the diagonal is equal work, and cells below it are instances the second model solves with fewer evaluations. The title tallies the evaluations saved over all instances and the share of instances that need fewer (as in fig. 11, right)."
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart aspect={1} build={build} />
      </div>
    </FigureFrame>
  )
}
