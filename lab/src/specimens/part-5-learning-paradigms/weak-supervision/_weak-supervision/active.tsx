/**
 * Showcase: active learning with label proportions (Poyiadzis, Santos-Rodriguez and Twomey 2019). The learner holds two
 * small bags with known proportions and asks an LLP-oracle about bags it builds from a pool; the oracle answers with
 * the bag's class proportion only. The data, the query strategies, LP-LLP and the curves are composed from omai-engine
 * calls in `llp.ts` and run in the pages' worker; the lab draws them.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { band, cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'
import {
  ACTIVE_STRATEGIES,
  activeProblem,
  makeData,
  type ActiveCurves,
  type ActiveState,
  type ActiveStrategy,
  type Dataset,
} from './llp'
import { TrainBar, useTrainedRun } from './train'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const STRATEGY_NAMES: Record<ActiveStrategy, string> = {
  'us-lp': 'US-LP (k most uncertain, proportion)',
  'us-mass': 'US-Mass (most uncertain + its neighbours)',
  'us-exact': 'US-Exact (k most uncertain, true labels)',
  random: 'Random bag (proportion)',
}
const STRATEGY_OPTIONS = ACTIVE_STRATEGIES.map((value) => ({ value, label: STRATEGY_NAMES[value] }))
const STRATEGY_SLOT: Record<ActiveStrategy, 0 | 1 | 2 | 3> = { 'us-lp': 0, 'us-mass': 1, 'us-exact': 2, random: 3 }
const ROLES = ['starting bag (0.75 class 1)', 'starting bag (0.25 class 1)', 'queried', 'pool', 'test']
const ROLE_SYMBOLS = ['triangle', 'diamond', 'rect', 'circle', 'emptyCircle']
const DATASET_OPTIONS = [
  { value: 'half-kernel' as Dataset, label: 'half-kernel' },
  { value: 'xor' as Dataset, label: 'Gaussian XOR (overlapping, sd 0.5)' },
]

type Tok = ReturnType<typeof useTokens>
const slotColour = (t: Tok, k: 0 | 1 | 2 | 3) => [t.tab0, t.tab1, t.tab2, t.tab3][k]

function DataFields({
  values,
  set,
}: {
  values: { dataset: Dataset; n: number; gamma: number; seed: number }
  set: (v: Partial<{ dataset: Dataset; n: number; gamma: number; seed: number }>) => void
}) {
  return (
    <ControlPanel title="1 · data" columns={4}>
      <Select label="dataset" value={values.dataset} options={DATASET_OPTIONS} onChange={(v) => set({ dataset: v })} />
      <NumberField
        label="points"
        value={values.n}
        onChange={(v) => set({ n: v })}
        min={60}
        max={400}
        step={1}
        integer
        ladder={[150, 200, 300]}
      />
      <NumberField
        label="γ of the graph"
        value={values.gamma}
        onChange={(v) => set({ gamma: v })}
        min={0.01}
        max={1000}
        step={0.01}
        ladder={[1, 4, 16]}
      />
      <NumberField
        label="seed"
        value={values.seed}
        onChange={(v) => set({ seed: v })}
        min={0}
        max={9999}
        step={1}
        integer
      />
    </ControlPanel>
  )
}

type RunSettings = {
  dataset: Dataset
  n: number
  gamma: number
  seed: number
  strategy: ActiveStrategy
  bagSize: number
  queries: number
}

export function ActiveRunFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    dataset: 'half-kernel' as Dataset,
    n: 200,
    gamma: 4,
    seed: 1,
    strategy: 'us-lp' as ActiveStrategy,
    bagSize: 10,
    queries: 6,
  })
  const run = useTrainedRun<RunSettings, ActiveState[]>(values, (s) => ({ task: 'active-run', ...s }), 'querying')
  const shown = run.shown?.settings ?? values
  const { dataset: shownDataset, n: shownN, seed: shownSeed } = shown
  const { data, problem } = useMemo(() => {
    const d = makeData(shownDataset, shownN, 0.5, `lab/active/${shownDataset}/${shownSeed}`)
    return { data: d, problem: activeProblem(`lab/active/split/${shownSeed}`, d) }
  }, [shownDataset, shownN, shownSeed])
  const rows = data.x
  const truth = data.y
  const states = run.shown?.result ?? []
  const playback = usePlayback(Math.max(1, states.length), { fps: 2 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run.shown, pause, seek])
  const q = Math.min(playback.frame, Math.max(0, states.length - 1))
  const s = states[q] as ActiveState | undefined
  const test = useMemo(() => new Set(problem.test), [problem])
  const current = s?.query ?? []
  const answerTruth = current.map((i) => truth[i])

  const buildPoints = useCallback(
    (fig: Figure) => {
      const role = (i: number) => {
        const b = s ? s.bags[i] : problem.bags[i]
        if (b === 0 || b === 1) return b
        if (b >= 2) return 2
        return test.has(i) ? 4 : 3
      }
      const labels = s ? Array.from(s.labels) : truth.map(() => 0)
      const sets: PointSet[] = []
      for (let r = 0; r < ROLES.length; r++)
        for (const c of [0, 1]) {
          const idx = rows.flatMap((_, i) => (role(i) === r && labels[i] === c ? [i] : []))
          if (!idx.length) continue
          sets.push({
            name: `${ROLES[r]}, labelled class ${c}`,
            x: idx.map((i) => rows[i][0]),
            y: idx.map((i) => rows[i][1]),
            colour: c ? t.tab1 : t.tab0,
            symbol: ROLE_SYMBOLS[r],
            size: 8,
          })
        }
      if (current.length)
        sets.push({
          name: 'this query',
          x: current.map((i) => rows[i][0]),
          y: current.map((i) => rows[i][1]),
          colour: t.fg,
          symbol: 'emptyCircle',
          size: 15,
        })
      return cartesian([points(sets)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: 'x₁' },
        y: { label: 'x₂' },
      })
    },
    [rows, truth, s, problem, test, current, t],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) => {
      const colour = slotColour(t, STRATEGY_SLOT[shown.strategy])
      return cartesian(
        [
          lines(
            states.length
              ? [
                  {
                    name: 'test accuracy',
                    x: states.map((st) => st.t),
                    y: states.map((st) => st.accuracy),
                    colour,
                    markers: true,
                  },
                ]
              : [{ x: [0, shown.queries], y: [0.4, 0.4], colour: t.grid }],
          ),
          ...(s ? [points([{ name: 'shown', x: [s.t], y: [s.accuracy], colour: t.fg, size: 12 }])] : []),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'queries', limits: [0, shown.queries] },
          y: { label: 'test accuracy', limits: [0.4, 1.02] },
        },
      )
    },
    [states, s, shown, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Querying bags from an LLP-oracle, one query at a time"
      purpose="The learner builds a bag of k pool points and the oracle names only its class proportion. Querying the most uncertain points works even though the answer is a proportion: LP-LLP turns it into labels through the graph."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <DataFields values={values} set={set} />
          <ControlPanel title="2 · queries" columns={3}>
            <Select
              label="strategy"
              value={values.strategy}
              options={STRATEGY_OPTIONS}
              onChange={(v) => set({ strategy: v })}
            />
            <NumberField
              label="points per query k"
              value={values.bagSize}
              onChange={(v) => set({ bagSize: v })}
              min={1}
              max={40}
              step={1}
              integer
              ladder={[1, 5, 10, 20]}
            />
            <NumberField
              label="queries"
              value={values.queries}
              onChange={(v) => set({ queries: v })}
              min={1}
              max={30}
              step={1}
              integer
              ladder={[4, 6, 10]}
            />
          </ControlPanel>
          <TrainBar
            run={run}
            status={
              run.running
                ? 'querying…'
                : states.length
                  ? `${states.length - 1} / ${shown.queries} queries`
                  : 'press Train to query'
            }
          />
          <Player controller={playback} stamp={(f) => `query ${Math.min(f, Math.max(0, states.length - 1))}`} />
        </div>
      }
      readouts={
        s
          ? [
              { label: 'queries', value: `${s.t} of ${shown.queries}` },
              { label: 'test accuracy', value: f3(s.accuracy) },
              { label: 'this query', value: current.length ? `${current.length} points` : 'none yet (step 0)' },
              { label: 'oracle’s answer (share of class 1)', value: current.length ? f3(s.answer) : '—' },
              { label: 'true labels in the query', value: answerTruth.length ? answerTruth.join(' ') : '—' },
              ...(shown.strategy === 'us-mass'
                ? [
                    {
                      label: 'seed point uncertainty |f − ½|',
                      value: s.seed >= 0 ? f3(states[q - 1]?.uncertainty[s.seed]) : '—',
                    },
                  ]
                : []),
            ]
          : []
      }
      caption={
        <>
          An active-learning run on {shown.dataset === 'xor' ? 'Gaussian XOR' : 'the half-kernel'} ({shown.n} points):
          30% is held out for testing and the run starts from two bags of 16 with class-1 shares 0.75 and 0.25; every
          other point is in the pool. Each query builds a bag of k = {shown.bagSize} pool points by{' '}
          {STRATEGY_NAMES[shown.strategy]}, adds the oracle&apos;s answer as a new bag and refits LP-LLP (γ ={' '}
          {shown.gamma}). Colour is LP-LLP&apos;s label (blue class 0, orange class 1); marker shape is the role
          (triangle and diamond the starting bags, square queried, dot pool, ring test); the large rings mark the points
          of the query shown. Press Train, then play the queries from the start; the right chart is the test accuracy
          after each.
        </>
      }
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr]">
        <div>
          <p className="text-center text-xs text-muted-foreground">
            {run.shown ? `after ${s?.t ?? 0} queries` : 'press Train to query'}
          </p>
          <ResponsiveChart aspect={1.2} build={buildPoints} />
        </div>
        <div>
          <p className="text-center text-xs text-muted-foreground">test accuracy by query</p>
          <ResponsiveChart aspect={1} build={buildAccuracy} />
        </div>
      </div>
    </FigureFrame>
  )
}

type CurveSettings = {
  dataset: Dataset
  n: number
  gamma: number
  seed: number
  bagSize: number
  queries: number
  repeats: number
}

export function ActiveCurvesFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    dataset: 'half-kernel' as Dataset,
    n: 200,
    gamma: 4,
    seed: 1,
    bagSize: 10,
    queries: 4,
    repeats: 5,
  })
  const run = useTrainedRun<CurveSettings, ActiveCurves>(values, (s) => ({ task: 'active-curves', ...s }), 'running')
  const r = run.shown?.result
  const shown = run.shown?.settings ?? values
  const build = useCallback(
    (fig: Figure) => {
      if (!r)
        return cartesian([lines([{ x: [0, shown.queries], y: [0.5, 0.5], colour: t.grid }])], {
          figure: fig,
          legend: false,
          x: { label: 'queries', limits: [0, shown.queries] },
          y: { label: 'test accuracy (mean over datasets)', limits: [0.4, 1.02] },
        })
      const xs = Array.from({ length: r.mean[0].length }, (_, i) => i)
      const lo = Math.min(...r.mean.flatMap((m, k) => m.map((v, i) => v - r.sd[k][i])))
      const hi = Math.max(...r.mean.flatMap((m, k) => m.map((v, i) => v + r.sd[k][i])))
      return cartesian(
        [
          band(
            r.strategies.map((st, k) => ({
              x: xs,
              lower: xs.map((i) => r.mean[k][i] - r.sd[k][i]),
              upper: xs.map((i) => r.mean[k][i] + r.sd[k][i]),
              colour: slotColour(t, STRATEGY_SLOT[st]),
              opacity: 0.1,
            })),
          ),
          lines(
            r.strategies.map((st, k) => ({
              name: STRATEGY_NAMES[st],
              x: xs,
              y: r.mean[k],
              colour: slotColour(t, STRATEGY_SLOT[st]),
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          legend: true,
          x: { label: 'queries', limits: [0, xs.length - 1] },
          y: {
            label: 'test accuracy (mean over datasets)',
            limits: [Math.max(0, lo - 0.02), Math.min(1.02, hi + 0.02)],
          },
        },
      )
    },
    [r, shown.queries, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Accuracy against queries for every query strategy"
      purpose="The paper's experiment: the same start, four ways to build each queried bag. The exact oracle's labels set the ceiling; how close the proportion answers of US-LP and US-Mass come to it, and whether they beat random bags, depends on the data and on k."
      controls={
        <div className="flex w-full flex-col gap-3">
          <DataFields values={values} set={set} />
          <ControlPanel title="2 · experiment" columns={3}>
            <NumberField
              label="points per query k"
              value={values.bagSize}
              onChange={(v) => set({ bagSize: v })}
              min={1}
              max={40}
              step={1}
              integer
              ladder={[1, 5, 10, 20]}
            />
            <NumberField
              label="queries"
              value={values.queries}
              onChange={(v) => set({ queries: v })}
              min={1}
              max={20}
              step={1}
              integer
              ladder={[4, 8]}
            />
            <NumberField
              label="datasets"
              value={values.repeats}
              onChange={(v) => set({ repeats: v })}
              min={1}
              max={40}
              step={1}
              integer
              ladder={[3, 5, 10]}
            />
          </ControlPanel>
          <TrainBar
            run={run}
            status={
              run.running
                ? `${Math.round(run.progress * values.repeats * 4)} / ${values.repeats * 4} runs`
                : r
                  ? `${shown.repeats * 4} runs done`
                  : 'press Train to run the experiment'
            }
          />
        </div>
      }
      readouts={
        r
          ? r.strategies.map((st, k) => ({
              label: `${st} after ${shown.queries}`,
              value: `${f3(r.mean[k][shown.queries])} ± ${f3(r.sd[k][shown.queries])}`,
            }))
          : []
      }
      caption={
        <>
          {shown.repeats} datasets, each with the paper&apos;s start (two bags of 16 at 0.75 and 0.25, 30% test), every
          strategy run for {shown.queries} queries of k = {shown.bagSize} points from the same start. Lines are the mean
          test accuracy, bands ± one sd over datasets. With k = 1 every strategy that ranks by uncertainty is the same
          and the oracle&apos;s answer is the label itself.
        </>
      }
    >
      <ResponsiveChart aspect={16 / 9} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}
