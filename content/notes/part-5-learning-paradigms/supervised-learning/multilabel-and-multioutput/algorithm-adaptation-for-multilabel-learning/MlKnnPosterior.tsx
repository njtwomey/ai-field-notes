import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { MlKnnInput, MlKnnResult } from './mlknn.stage'

const LABELS = ['label 1 (50%)', 'label 2 (30%)', 'label 3 (15%)', 'label 4 (rare)']
const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '…')

/**
 * The ML-kNN posterior of one label against the number of neighbours that carry it, next to the majority vote of
 * plain k-nearest neighbours, and the per-label F1 of both on held-out rows.
 */
export function MlKnnPosterior() {
  const t = useTokens()
  const { values, set } = useParams({ label: 3, k: 10, smoothing: 1, rare: 0.05, n: 500, seed: 1 })
  const { label, k, smoothing, rare, n, seed } = values
  const input = useMemo((): MlKnnInput => ({ k, smoothing, rare, n, seed }), [k, smoothing, rare, n, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, MlKnnResult>({
        name: 'fitting ML-kNN and k-nearest neighbours',
        module: 'algorithm-adaptation-for-multilabel-learning/mlknn',
        fn: 'mlKnnStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<MlKnnResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<MlKnnResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const stale = job.phase === 'running'
  const l = Math.max(0, Math.min(3, Math.round(label)))

  const buildPosterior = useCallback(
    (fig: Figure) => {
      const kk = run ? run.input.k : 0
      const counts = Array.from({ length: kk + 1 }, (_, c) => c)
      const post = run ? run.posterior[l] : []
      const curves: Curve[] = [
        {
          name: 'k-NN vote share c / k',
          // Both empty before the first result: lines throws when x and y differ in length.
          x: run ? counts : [],
          y: run ? counts.map((c) => (kk > 0 ? c / kk : 0)) : [],
          colour: t.tab0,
          dash: 'dashed',
        },
        {
          name: 'ML-kNN posterior',
          x: run ? counts : [],
          y: post,
          colour: t.tab1,
          width: 2,
          markers: true,
          opacity: stale ? 0.4 : 1,
        },
        { name: 'decision at 0.5', x: [0, Math.max(kk, 1)], y: [0.5, 0.5], colour: t.muted, dash: 'dotted' },
        {
          name: 'label prior',
          x: run ? [0, kk] : [],
          y: run ? [run.prior[l], run.prior[l]] : [],
          colour: t.tab2,
          dash: 'dashed',
        },
      ]
      const cut = run ? run.cut[l] : Number.POSITIVE_INFINITY
      return cartesian(
        [
          lines(curves),
          ...(run && Number.isFinite(cut)
            ? [
                points([
                  {
                    name: 'smallest count predicted present',
                    x: [cut],
                    y: [post[cut]],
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
          title: LABELS[l],
          x: { label: 'neighbours carrying the label, c', limits: [0, Math.max(kk, 1)] },
          y: { label: 'probability the label is present', limits: [0, 1] },
        },
      )
    },
    [run, l, stale, t],
  )

  const buildF1 = useCallback(
    (fig: Figure) => {
      const groups = run
        ? [
            { name: 'k-NN majority vote', values: run.brknn.perLabel, colour: t.tab0 },
            { name: 'ML-kNN', values: run.mlknn.perLabel, colour: t.tab1 },
          ]
        : []
      return cartesian(groups.length > 0 ? [bars(['1', '2', '3', '4'], groups)] : [], {
        figure: fig,
        title: 'held-out F1 per label',
        x: { label: 'label' },
        y: { label: 'F1', limits: [0, 1] },
      })
    },
    [run, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ML-kNN: a posterior per neighbour count"
      caption={`Four labels on four standard-normal features with prevalences 50%, 30%, 15% and ${formatNumber(100 * rare)}%; label 1 has a circular boundary and labels 2 to 4 straight ones. Left: for the chosen label, ML-kNN's estimate of the probability that the label is present when $c$ of a row's $k = ${k}$ nearest training rows carry it (orange), computed with Bayes' rule from the label's prior (green) and the counts observed on the training rows themselves. Plain k-nearest neighbours with binary relevance predicts the label when most of the k neighbours carry it; its vote share $c / k$ is the dashed blue line. The diamond marks the smallest count at which ML-kNN predicts the label. For a rare label ML-kNN predicts it from fewer neighbours than a majority, because a few neighbours carrying a rare label are already strong evidence. Where few training rows have a given count the estimate is noisy and need not rise with $c$; the smoothing count is added to every cell. Right: held-out F1 of each label for both methods, ${n} training rows and 2000 held-out rows.${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="label"
            value={String(l)}
            options={LABELS.map((name, i) => ({ value: String(i), label: name }))}
            onChange={(v) => set({ label: Number(v) })}
            width="auto"
          />
          <NumberField
            label="neighbours k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={40}
            integer
            ladder={[5, 10, 20]}
          />
          <NumberField
            label="smoothing s"
            value={smoothing}
            onChange={(v) => set({ smoothing: v })}
            min={0}
            max={10}
            step={0.5}
            ladder={[0.5, 1, 5]}
          />
          <NumberField
            label="rarest label prevalence"
            value={rare}
            onChange={(v) => set({ rare: v })}
            min={0.01}
            max={0.3}
            step={0.01}
            ladder={[0.02, 0.05, 0.15]}
          />
          <NumberField
            label="training rows"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={4000}
            integer
            ladder={[250, 500, 2000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'training rows with / without the label, by count c',
          value: run ? `${run.withLabel[l].join(' ')}  /  ${run.withoutLabel[l].join(' ')}` : '…',
        },
        {
          label: 'subset accuracy (k-NN / ML-kNN)',
          value: run ? `${fmt(run.brknn.subset)} / ${fmt(run.mlknn.subset)}` : '…',
        },
        { label: 'Hamming loss', value: run ? `${fmt(run.brknn.hamming)} / ${fmt(run.mlknn.hamming)}` : '…' },
        { label: 'macro F1', value: run ? `${fmt(run.brknn.macro)} / ${fmt(run.mlknn.macro)}` : '…' },
      ]}
    >
      <div className="grid w-full gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildPosterior} />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildF1} />
      </div>
    </FigureFrame>
  )
}
