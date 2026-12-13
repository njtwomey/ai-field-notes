import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bareChart, segmentsCurve, slotColour } from '../../_shared/graph-drawing'
import { circleLayout, drawingRange, graphLayers, useSlicedRun, type Drawing } from '../_shared/figure-helpers'
import { BLOCKS, DATA, linkPredictionRun, N, SIZE, type Features, type Setup } from './link-run'

/** Panels 280 px high at a half-page width. */
const ASPECT = 352 / 280
const SHOWN = 12

/** Each community on its own small circle, the three circles around a larger one. */
const DRAWING: Drawing = {
  pos: Array.from({ length: BLOCKS }, (_, b) => {
    const a = Math.PI / 2 - (2 * Math.PI * b) / BLOCKS
    return circleLayout(SIZE, 2.2 * Math.cos(a), 2.2 * Math.sin(a), 1)
  }).flat(),
  edges: DATA.trainEdges,
}
const RANGE = drawingRange([DRAWING], 0.3)
const COMMUNITY = Array.from({ length: N }, (_, v) => Math.floor(v / SIZE))

const FEATURES: { value: Features; label: string }[] = [
  { value: 'identity', label: 'one-hot node identity' },
  { value: 'constant', label: 'the same feature on every node' },
]

/** A graph autoencoder predicting held-out edges of a three-community graph, against two neighbourhood heuristics. */
export function GraphAutoencoderRun() {
  const { values: state, set } = useParams({ features: 'identity' as Features, steps: 200, rate: 0.02, seed: 1 })
  const { features, steps, rate, seed } = state
  const t = useTokens()
  const setup = useMemo<Setup>(() => ({ features, steps, rate, seed }), [features, steps, rate, seed])
  const result = useSlicedRun(setup, linkPredictionRun)
  const cps = result.checkpoints
  const last = cps.at(-1)

  // The highest-scoring test pairs: held-out edges (hits) and non-edges (false alarms).
  const top = useMemo(() => {
    if (!last) return { hits: [], misses: [], correct: 0 }
    const order = last.scores.map((s, i) => [s, i] as const).sort((a, b) => b[0] - a[0])
    const chosen = order.slice(0, SHOWN).map(([, i]) => i)
    const seg = (i: number) => ({ from: DRAWING.pos[DATA.pairs[i][0]], to: DRAWING.pos[DATA.pairs[i][1]] })
    const hits = chosen.filter((i) => DATA.labels[i] === 1).map(seg)
    const misses = chosen.filter((i) => DATA.labels[i] === 0).map(seg)
    return { hits, misses, correct: hits.length }
  }, [last])

  const buildGraph = useCallback(
    (fig: Figure) =>
      bareChart(
        fig,
        [
          ...graphLayers(DRAWING, t, {
            classes: COMMUNITY,
            classNames: ['community 1', 'community 2', 'community 3'],
            size: 7,
            edgeWidth: 0.8,
          }),
          ...(top.hits.length + top.misses.length > 0
            ? [
                lines([
                  ...(top.hits.length > 0
                    ? [{ name: 'held-out edge found', ...segmentsCurve(top.hits), colour: t.success, width: 2.5 }]
                    : []),
                  ...(top.misses.length > 0
                    ? [
                        {
                          name: 'non-edge predicted',
                          ...segmentsCurve(top.misses),
                          colour: t.danger,
                          width: 2,
                          dash: 'dashed' as const,
                        },
                      ]
                    : []),
                ]),
              ]
            : []),
        ],
        RANGE,
        { title: 'training graph and top-scoring held-out pairs', legend: true },
      ),
    [top, t],
  )
  const buildAuc = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(cps.length > 0
              ? [
                  {
                    name: 'graph autoencoder',
                    x: cps.map((c) => c.step),
                    y: cps.map((c) => c.auc),
                    colour: slotColour(t, 0),
                  },
                ]
              : []),
            {
              name: 'common neighbours',
              x: [0, steps],
              y: [DATA.commonNeighbours, DATA.commonNeighbours],
              colour: slotColour(t, 1),
              dash: 'dashed' as const,
            },
            {
              name: 'Adamic–Adar',
              x: [0, steps],
              y: [DATA.adamicAdar, DATA.adamicAdar],
              colour: slotColour(t, 2),
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'AUC on the held-out pairs',
          x: { label: 'Adam step', limits: [0, steps] },
          y: { label: 'test AUC', limits: [0.4, 1] },
        },
      ),
    [cps, steps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A graph autoencoder predicts held-out edges"
      controls={
        <>
          <Select label="node features" value={features} options={FEATURES} onChange={(v) => set({ features: v })} />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={3000}
            step={1}
            integer
            ladder={[50, 200, 1000]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0001}
            max={0.5}
            ladder={[0.005, 0.02, 0.1]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      caption={`A stochastic block model with three communities of ${SIZE} nodes (edge probability 0.3 inside a community, 0.02 between). ${DATA.split.testPositive.length} edges (15%) are held out with as many non-edges; the encoder, two graph convolution layers of widths 16 and 8, passes messages over the remaining ${DATA.trainEdges.length} edges only. The decoder scores a pair by the dot product of its two embeddings, and Adam minimises the binary cross-entropy of the training edges against a fresh draw of as many non-edges at every step. Right: the AUC on the held-out pairs during training, against the common-neighbour and Adamic–Adar heuristics computed on the training graph (dashed). Left: the training graph, with the ${SHOWN} highest-scoring held-out pairs at the end of training drawn as held-out edges found (solid) or non-edges predicted as edges (dashed). With the same feature on every node, the encoder can only tell nodes apart by their degrees and its embeddings collapse; one-hot identities give each node its own embedding.`}
      readouts={[
        { label: 'graph autoencoder AUC', value: last ? formatNumber(last.auc) : '…' },
        { label: 'common neighbours AUC', value: formatNumber(DATA.commonNeighbours) },
        { label: 'Adamic–Adar AUC', value: formatNumber(DATA.adamicAdar) },
        { label: `held-out edges among the top ${SHOWN}`, value: last ? `${top.correct} of ${SHOWN}` : '…' },
        { label: 'step', value: last ? `${last.step}${result.done ? '' : ', training…'}` : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildGraph} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildAuc} />
      </div>
    </FigureFrame>
  )
}
