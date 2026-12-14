import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { MethodScore, PowersetInput, PowersetResult } from './powerset.stage'

type Metric = 'subset' | 'hamming' | 'micro'
const METRICS = [
  { value: 'subset' as Metric, label: 'subset accuracy' },
  { value: 'hamming' as Metric, label: 'Hamming loss' },
  { value: 'micro' as Metric, label: 'micro F1' },
]
const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '…')

/**
 * How many label combinations a sample contains as the number of labels grows, and binary relevance, the label
 * powerset and RAkEL with every subset size on the same random multilabel data.
 */
export function PowersetCombinations() {
  const t = useTokens()
  const { values, set } = useParams({ k: 3, metric: 'subset' as Metric, labels: 8, n: 400, meanLabels: 2, seed: 1 })
  const { k, metric, labels, n, meanLabels, seed } = values
  const input = useMemo((): PowersetInput => ({ n, labels, meanLabels, seed }), [n, labels, meanLabels, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, PowersetResult>({
        name: 'counting combinations and fitting the reductions',
        module: 'label-powerset-and-label-correlation/powerset',
        fn: 'powersetStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<PowersetResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<PowersetResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const stale = job.phase === 'running'
  const valueOf = useCallback((s: MethodScore) => s[metric], [metric])
  const kAt = run ? Math.max(1, Math.min(run.input.labels, Math.round(k))) : Math.round(k)

  const buildCounts = useCallback(
    (fig: Figure) => {
      const sizes = run ? run.sizes : []
      const curves: Curve[] = [
        {
          name: 'possible combinations $2^L$',
          x: sizes,
          y: sizes.map((L) => 2 ** L),
          colour: t.muted,
          dash: 'dashed',
        },
        {
          name: 'training rows $n$',
          x: sizes,
          y: sizes.map(() => (run ? run.input.n : 0)),
          colour: t.fg,
          dash: 'dotted',
        },
        {
          name: 'distinct combinations in the rows',
          x: sizes,
          y: run ? run.distinct : [],
          colour: t.tab0,
          width: 2,
          opacity: stale ? 0.4 : 1,
        },
        {
          name: 'combinations seen once',
          x: sizes,
          y: run ? run.singletons.map((v) => (v > 0 ? v : Number.NaN)) : [],
          colour: t.tab1,
          width: 2,
          opacity: stale ? 0.4 : 1,
        },
      ]
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'number of labels $L$', limits: [2, 20] },
        y: { label: 'count (log scale)', scale: 'log', limits: [1, 2e6] },
      })
    },
    [run, stale, t],
  )

  const buildMethods = useCallback(
    (fig: Figure) => {
      const L = run ? run.input.labels : labels
      const ks = Array.from({ length: L }, (_, i) => i + 1)
      const flat = (v: number | undefined) => (v === undefined ? [] : [v, v])
      const curves: Curve[] = [
        {
          name: 'binary relevance',
          x: run ? [1, L] : [],
          y: flat(run ? valueOf(run.br) : undefined),
          colour: t.tab0,
          dash: 'dashed',
        },
        {
          name: 'label powerset',
          x: run ? [1, L] : [],
          y: flat(run ? valueOf(run.lp) : undefined),
          colour: t.tab3,
          dash: 'dashed',
        },
        {
          name: 'RAkEL',
          x: run ? ks : [],
          y: run ? run.rakel.map(valueOf) : [],
          colour: t.tab2,
          width: 2,
          markers: true,
          opacity: stale ? 0.4 : 1,
        },
      ]
      const chosen = run?.rakel[kAt - 1]
      return cartesian(
        [
          lines(curves),
          ...(chosen
            ? [
                points([
                  {
                    name: `RAkEL, $k$ = ${kAt}`,
                    x: [kAt],
                    y: [valueOf(chosen)],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'RAkEL subset size $k$', limits: [1, Math.max(2, L)] },
          y: { label: METRICS.find((m) => m.value === metric)?.label ?? metric },
        },
      )
    },
    [run, labels, valueOf, kAt, metric, stale, t],
  )

  const chosen = run?.rakel[kAt - 1]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label combinations and the label powerset"
      caption={`Random multilabel data in the style of scikit-learn's make_multilabel_classification: each row draws a Poisson number of labels (mean ${formatNumber(meanLabels)}) from label frequencies of its own, and twenty word counts from those labels' word distributions. Left: among ${n} rows, the number of distinct label combinations (blue) and of combinations seen only once (orange) as the number of labels $L$ grows, against the $2^L$ possible combinations (dashed) and the number of rows (dotted). Beyond a few labels most combinations occur once or never, so a label powerset has many classes with one example each. Right: ${labels} labels, ${n} training rows and 1000 held-out rows. Binary relevance (dashed blue) and the label powerset (dashed amber) are flat lines; the green curve is RAkEL with ${labels} random subsets of $k$ labels each, every subset a label powerset and every label decided by the vote of the subsets that contain it. Drag the vertical line, or type a value, to choose $k$. RAkEL with $k = 1$ is binary relevance and with $k = L$ the label powerset; in between it reaches most of the powerset's subset accuracy with a lower Hamming loss than either end. Every classifier is multinomial naive Bayes.${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="RAkEL subset size $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={labels}
            integer
            ladder={[1, 3, labels]}
          />
          <Choice label="metric" value={metric} options={METRICS} onChange={(v) => set({ metric: v })} width="auto" />
          <NumberField
            label="labels $L$ (right)"
            value={labels}
            onChange={(v) => set({ labels: v, k: Math.min(k, v) })}
            min={3}
            max={10}
            integer
            ladder={[4, 8, 10]}
          />
          <NumberField
            label="training rows $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={800}
            integer
            ladder={[200, 400, 800]}
          />
          <NumberField
            label="mean labels per row"
            value={meanLabels}
            onChange={(v) => set({ meanLabels: v })}
            min={0.5}
            max={5}
            step={0.5}
            ladder={[1, 2, 4]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'label powerset classes', value: run ? String(run.classes) : '…' },
        {
          label: 'held-out rows with a combination unseen in training',
          value: run ? `${run.unseen} of 1000` : '…',
        },
        {
          label: 'binary relevance / RAkEL / label powerset',
          value: run
            ? `${fmt(valueOf(run.br))} / ${fmt(chosen ? valueOf(chosen) : undefined)} / ${fmt(valueOf(run.lp))}`
            : '…',
        },
      ]}
    >
      <div className="grid w-full gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildCounts} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.25}
          build={buildMethods}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={kAt}
              onChange={(x) => set({ k: Math.max(1, Math.min(labels, Math.round(x))) })}
              min={1}
              max={labels}
              step={1}
              label="subset size $k$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
