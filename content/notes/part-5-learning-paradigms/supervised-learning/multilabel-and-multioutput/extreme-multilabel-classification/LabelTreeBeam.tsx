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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { BEAMS, QUERIES, TOPIC_SIZE, type TreeInput, type TreeResult } from './tree.stage'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '…')
/** The index of the beam width on the grid nearest to `b` on a log scale. */
const nearestBeam = (b: number) =>
  BEAMS.reduce((best, v, i) => (Math.abs(Math.log2(v / b)) < Math.abs(Math.log2(BEAMS[best] / b)) ? i : best), 0)

/**
 * Precision at 1 and 3 of beam search down a balanced label tree against scoring every label, and the number of
 * scores each needs, as the beam widens.
 */
export function LabelTreeBeam() {
  const t = useTokens()
  const { values, set } = useParams({ beam: 4, labels: 2048, leafSize: 16, noise: 0.15, seed: 1 })
  const { beam, labels, leafSize, noise, seed } = values
  const input = useMemo((): TreeInput => ({ labels, leafSize, noise, seed }), [labels, leafSize, noise, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, TreeResult>({
        name: 'building the label tree and searching it',
        module: 'extreme-multilabel-classification/tree',
        fn: 'treeStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<TreeResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<TreeResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const stale = job.phase === 'running'
  const b = nearestBeam(beam)
  const at = run?.beams[b]
  const xLimits: [number, number] = [BEAMS[0], BEAMS[BEAMS.length - 1]]

  const buildPrecision = useCallback(
    (fig: Figure) => {
      const xs = run ? BEAMS : []
      const curves: Curve[] = [
        {
          name: 'label tree, precision at 1',
          x: xs,
          y: run ? run.beams.map((p) => p.p1) : [],
          colour: t.tab0,
          width: 2,
          markers: true,
          opacity: stale ? 0.4 : 1,
        },
        {
          name: 'label tree, precision at 3',
          x: xs,
          y: run ? run.beams.map((p) => p.p3) : [],
          colour: t.tab1,
          width: 2,
          markers: true,
          opacity: stale ? 0.4 : 1,
        },
        {
          name: 'all labels scored, precision at 1',
          x: run ? xLimits : [],
          y: run ? [run.exhaustive.p1, run.exhaustive.p1] : [],
          colour: t.tab0,
          dash: 'dashed',
        },
        {
          name: 'all labels scored, precision at 3',
          x: run ? xLimits : [],
          y: run ? [run.exhaustive.p3, run.exhaustive.p3] : [],
          colour: t.tab1,
          dash: 'dashed',
        },
      ]
      return cartesian(
        [
          lines(curves),
          ...(at
            ? [
                points([
                  {
                    name: 'chosen beam',
                    x: [at.beam, at.beam],
                    y: [at.p1, at.p3],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'precision against the true labels',
          x: { label: 'beam width (log scale)', scale: 'log', limits: xLimits },
          y: { label: 'precision', limits: [0, 1] },
        },
      )
    },
    [run, at, stale, t],
  )

  const buildCost = useCallback(
    (fig: Figure) => {
      const L = run ? run.input.labels : labels
      const curves: Curve[] = [
        {
          name: 'label tree: node and label scores',
          x: run ? BEAMS : [],
          y: run ? run.beams.map((p) => p.scored) : [],
          colour: t.tab2,
          width: 2,
          markers: true,
          opacity: stale ? 0.4 : 1,
        },
        { name: 'all labels scored: L', x: xLimits, y: [L, L], colour: t.muted, dash: 'dashed' },
      ]
      return cartesian(
        [
          lines(curves),
          ...(at
            ? [
                points([
                  { name: 'chosen beam', x: [at.beam], y: [at.scored], colour: t.fg, symbol: 'diamond', size: 9 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'scores computed per query',
          x: { label: 'beam width (log scale)', scale: 'log', limits: xLimits },
          y: { label: 'scores (log scale)', scale: 'log', limits: [10, 4 * Math.max(L, 1000)] },
        },
      )
    },
    [run, at, labels, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Beam search in a label tree"
      caption={`${labels} labels, each a unit vector in 32 dimensions, in topics of ${TOPIC_SIZE} similar labels. Each of ${QUERIES} queries is the normalised sum of three labels of one topic plus noise of standard deviation ${formatNumber(noise)} per coordinate, and those three labels are its true labels. A label's score for a query is the inner product of their vectors. A balanced binary tree splits the labels in halves by 2-means on the label vectors until a leaf holds at most ${leafSize} labels; a query descends it keeping the best few nodes at each level (the beam) and scores only the labels in the leaves it reaches. Left: precision at 1 and at 3 of the tree (solid) and of scoring every label (dashed). Right: scores computed per query, against $L$ for scoring every label. Drag the vertical line, or type a width, to choose the beam. A beam of 1 follows a single path and misses true labels that sit in a sibling leaf; a beam of 8 recovers most of the exhaustive precision with about a tenth of the scores.${stale ? ` (Building: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="beam width"
            value={beam}
            onChange={(v) => set({ beam: BEAMS[nearestBeam(v)] })}
            min={1}
            max={64}
            integer
            ladder={[1, 4, 16, 64]}
          />
          <NumberField
            label="labels L"
            value={labels}
            onChange={(v) => set({ labels: v })}
            min={256}
            max={16384}
            integer
            ladder={[512, 2048, 8192]}
          />
          <NumberField
            label="labels per leaf"
            value={leafSize}
            onChange={(v) => set({ leafSize: v })}
            min={4}
            max={256}
            integer
            ladder={[8, 16, 64]}
          />
          <NumberField
            label="query noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.05}
            ladder={[0.1, 0.15, 0.3]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'tree nodes / depth / leaves', value: run ? `${run.nodes} / ${run.depth} / ${run.leaves}` : '…' },
        {
          label: `precision at 1, beam ${BEAMS[b]} / all labels`,
          value: `${fmt(at?.p1)} / ${fmt(run?.exhaustive.p1)}`,
        },
        { label: 'precision at 3', value: `${fmt(at?.p3)} / ${fmt(run?.exhaustive.p3)}` },
        {
          label: 'scores per query',
          value:
            run && at
              ? `${Math.round(at.scored)} of ${run.input.labels} (${formatNumber((100 * at.scored) / run.input.labels, { digits: 2 })}%)`
              : '…',
        },
        { label: 'share of the exhaustive top 3 recovered', value: fmt(at?.agreement) },
      ]}
    >
      <div className="grid w-full gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.25}
          build={buildPrecision}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={BEAMS[b]}
              onChange={(x) => set({ beam: BEAMS[nearestBeam(x)] })}
              min={1}
              max={64}
              label="beam width"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildCost} />
      </div>
    </FigureFrame>
  )
}
