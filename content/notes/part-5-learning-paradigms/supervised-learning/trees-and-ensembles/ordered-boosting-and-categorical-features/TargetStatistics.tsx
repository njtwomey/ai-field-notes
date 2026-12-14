import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { CARDINALITIES, type OrderedInput, type OrderedResult, SCHEMES } from '../_shared/ordered'

const K_OPTIONS = CARDINALITIES.map((k) => ({ value: String(k), label: String(k) }))
const SCHEME_OPTIONS = SCHEMES.map((s) => ({ value: s, label: s }))
type SchemeName = (typeof SCHEMES)[number]
const EDGES = Array.from({ length: 26 }, (_, i) => i / 25)

/** Greedy, out-of-fold and ordered target statistics of a pure-noise categorical feature, against its cardinality. */
export function TargetStatistics() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 600,
    rounds: 60,
    seed: 1,
    k: '1000',
    scheme: 'greedy' as SchemeName,
    showTrain: true as boolean,
  })
  const input = useMemo(
    (): OrderedInput => ({ n: values.n, rounds: values.rounds, seed: values.seed }),
    [values.n, values.rounds, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, OrderedResult>({
        name: 'target statistics',
        module: 'trees-and-ensembles/_shared/ordered',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<OrderedResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<OrderedResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const buildLoss = useCallback(
    (fig: Figure) => {
      const colours = [t.tab3, t.tab4, t.tab2]
      const ks = run ? CARDINALITIES : []
      const all = run
        ? run.runs.flatMap((r) => r.flatMap((s) => [s.testLoss, ...(values.showTrain ? [s.trainLoss] : [])]))
        : [0, 1]
      return cartesian(
        [
          lines([
            ...SCHEMES.map((s, j) => ({
              name: `${s}: test`,
              x: ks,
              y: run ? run.runs.map((r) => r[j].testLoss) : [],
              colour: colours[j],
              width: 2.5,
            })),
            ...(values.showTrain
              ? SCHEMES.map((s, j) => ({
                  name: `${s}: training`,
                  x: ks,
                  y: run ? run.runs.map((r) => r[j].trainLoss) : [],
                  colour: colours[j],
                  width: 1.5,
                  dash: 'dashed' as const,
                }))
              : []),
            {
              name: 'without the noise feature: test',
              x: ks,
              y: run?.baseline ?? [],
              colour: t.fg,
              width: 1,
              dash: 'dotted',
            },
          ]),
          points(
            SCHEMES.map((s, j) => ({
              name: `${s}`,
              x: ks,
              y: run ? run.runs.map((r) => r[j].testLoss) : [],
              colour: colours[j],
              size: 6,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'levels $K$ of the noise feature', scale: 'log', limits: [1.5, 1500] },
          y: { label: 'log loss', limits: [0, Math.max(0.8, ...all) * 1.05] },
        },
      )
    },
    [run, values.showTrain, t],
  )

  const k = CARDINALITIES.indexOf(Number(values.k))
  const j = SCHEMES.indexOf(values.scheme)
  const codes = useMemo(() => {
    if (run === undefined || k < 0 || j < 0) return undefined
    const train = run.runs[k][j].trainCode
    const y = run.trainY[k]
    return {
      zero: train.filter((_, i) => y[i] === 0),
      one: train.filter((_, i) => y[i] === 1),
      test: run.testCode[k],
    }
  }, [run, k, j])
  const buildCodes = useCallback(
    (fig: Figure) =>
      cartesian(
        codes
          ? [
              histogram(codes.test, { bins: EDGES, density: true, name: 'test rows', colour: t.muted, opacity: 0.35 }),
              ...(codes.zero.length
                ? [
                    histogram(codes.zero, {
                      bins: EDGES,
                      density: true,
                      name: 'training rows, $y = 0$',
                      colour: t.tab0,
                      outline: true,
                    }),
                  ]
                : []),
              ...(codes.one.length
                ? [
                    histogram(codes.one, {
                      bins: EDGES,
                      density: true,
                      name: 'training rows, $y = 1$',
                      colour: t.tab1,
                      outline: true,
                    }),
                  ]
                : []),
            ]
          : [lines([{ name: 'waiting', x: [], y: [], colour: t.muted }])],
        {
          figure: fig,
          x: { label: `encoded noise feature (${values.scheme}, $K = ${values.k}$)`, limits: [0, 1] },
          y: { label: 'density' },
        },
      ),
    [codes, values.scheme, values.k, t],
  )

  const status = job.phase === 'running' ? ` (boosting… ${Math.round(100 * job.progress)}%)` : ''
  const sel = run && k >= 0 && j >= 0 ? run.runs[k][j] : undefined
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Target statistics of a noise feature"
      caption={`${values.n} training rows with a binary label that depends on one numeric feature and one categorical feature of 8 levels. A third feature is categorical noise: $K$ equally likely levels, independent of everything. Both categorical features are replaced by a target statistic, the level's mean label shrunk towards the overall mean with weight 1, and omai's gradient boosting classifier (${values.rounds} depth-3 trees, learning rate 0.1) is fitted. Greedy statistics (amber; omai's targetEncoder applied to its own training rows) include each row's own label; out-of-fold statistics (pink; the encoder's cross-fitted output) use the other four folds; ordered statistics (green) use only the rows before it in a random permutation. Left: log loss on the training rows (dashed) and on 3000 test rows (solid, with dots), which are encoded with the full training means, against $K$. As $K$ grows the levels become rare, the greedy statistic of a rare level is mostly its own row's label, the trees split on it, training loss falls and test loss climbs far above the model without the noise feature (dotted ink). Right: the selected statistic of the noise feature on the training rows with label 0 (blue outline) and label 1 (orange outline), beside its values on the test rows (grey).${status}`}
      controls={
        <>
          <NumberField
            label="training rows"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={2000}
            integer
            ladder={[300, 600, 1500]}
          />
          <NumberField
            label="boosting rounds"
            value={values.rounds}
            onChange={(v) => set({ rounds: v })}
            min={10}
            max={300}
            integer
            ladder={[30, 60, 150]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={50} integer />
          <Toggle label="training loss" value={values.showTrain} onChange={(v) => set({ showTrain: v })} />
          <Choice
            label="levels $K$ (right)"
            value={values.k}
            options={K_OPTIONS}
            onChange={(v) => set({ k: v })}
            width="auto"
          />
          <Choice
            label="statistic (right)"
            value={values.scheme}
            options={SCHEME_OPTIONS}
            onChange={(v) => set({ scheme: v })}
            width="auto"
          />
        </>
      }
      readouts={[
        { label: 'training log loss', value: sel ? formatNumber(sel.trainLoss) : '…' },
        { label: 'test log loss', value: sel ? formatNumber(sel.testLoss) : '…' },
        { label: 'without the noise feature', value: run && k >= 0 ? formatNumber(run.baseline[k]) : '…' },
        { label: 'importance of the noise feature', value: sel ? formatNumber(sel.noiseImportance) : '…' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.2} build={buildLoss} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.2} build={buildCodes} />
      </div>
    </FigureFrame>
  )
}
