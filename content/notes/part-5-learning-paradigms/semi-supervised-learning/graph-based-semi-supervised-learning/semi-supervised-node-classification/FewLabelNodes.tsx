import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { forceLayout } from 'omai-render/layout'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { karateClub, makeContextualSbm } from 'omai-engine/datasets'
import { harmonicLabels } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { labelPerClass } from '../_shared/graphs'
import type { GcnInput } from './gcn.stage'

const BLOCK = 40
const HIDDEN = 8
const GRAPHS = [
  { value: 'block', label: 'two-block model with features' },
  { value: 'karate', label: "Zachary's karate club (no features)" },
] as const
type GraphKey = (typeof GRAPHS)[number]['value']

/** The share of `rows` whose prediction matches the truth. */
const accuracyOf = (pred: ArrayLike<number>, y: ArrayLike<number>, rows: readonly number[]) =>
  rows.length ? rows.filter((i) => pred[i] === y[i]).length / rows.length : 0

/**
 * Semi-supervised node classification on one graph: harmonic label propagation (graph only), logistic regression on
 * the node features (features only) and a two-layer graph convolutional network trained on the labelled nodes (both),
 * on a two-block stochastic block model with noisy features or on Zachary's karate club.
 */
export function FewLabelNodes() {
  const { values: fig, set } = useParams({
    graph: 'block' as GraphKey,
    pIn: 0.12,
    pOut: 0.02,
    signal: 1,
    perClass: 3,
    steps: 200,
    stepSize: 0.02,
    seed: 1,
  })
  const { graph, pIn, pOut, signal, perClass, steps, stepSize, seed } = fig
  const t = useTokens()

  const data = useMemo(() => {
    if (graph === 'karate') {
      const g = karateClub().graphs[0]
      const n = g?.nNodes ?? 0
      const edges = g ? (toArray(g.edges) as [number, number][]) : []
      // No features: each member is its own one-hot vector.
      const x = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)))
      return { n, edges, x, y: g?.nodeLabels ? toFlat(g.nodeLabels) : [], hasFeatures: false }
    }
    // Two blocks of BLOCK nodes in order; 4 features, class c's mean μ along axis c, plus unit Gaussian noise.
    const g = makeContextualSbm(keyFromPath(0, seed), {
      sizes: [BLOCK, BLOCK],
      pIn,
      pOut,
      order: 'blocks',
      features: 4,
      mu: signal,
      meanDirection: 'axis',
    }).data.graphs[0]
    return {
      n: g?.nNodes ?? 0,
      edges: g ? (toArray(g.edges) as [number, number][]) : [],
      x: g?.nodeFeatures ? (toArray(g.nodeFeatures) as number[][]) : [],
      y: g?.nodeLabels ? toFlat(g.nodeLabels) : [],
      hasFeatures: true,
    }
  }, [graph, pIn, pOut, signal, seed])

  const homophily = useMemo(() => {
    const e = data.edges
    return e.length ? e.filter(([a, b]) => data.y[a] === data.y[b]).length / e.length : NaN
  }, [data])
  const layout = useMemo(() => {
    const l = forceLayout(
      {
        nodes: data.y.map((_, i) => ({ id: String(i), width: 1, height: 1 })),
        edges: data.edges.map(([a, b]) => ({ from: String(a), to: String(b) })),
      },
      { seed: 1 },
    )
    return data.y.map((_, i) => l.nodes[String(i)] ?? { x: 0, y: 0 })
  }, [data])
  const split = useMemo(() => labelPerClass(data.y, perClass, keyFromPath(0, seed, 'split')), [data, seed, perClass])
  const U = split.unlabelled

  // Harmonic propagation on the 0/1 adjacency of the graph.
  const propagated = useMemo(() => {
    const A = data.y.map(() => new Array<number>(data.n).fill(0))
    for (const [a, b] of data.edges) {
      A[a][b] = 1
      A[b][a] = 1
    }
    return harmonicLabels(A, split.labels).labels
  }, [data, split])
  // Logistic regression with the penalty ½‖w‖² on the summed log loss: omai's alpha is per row, so 1 / l.
  const featuresOnly = useMemo(() => {
    const model = linearModel({ family: 'binomial', alpha: 1 / split.labelled.length }).fit({
      x: split.labelled.map((i) => data.x[i]),
      y: split.labelled.map((i) => data.y[i]),
    })
    return toFlat(model.predict(data.x)).map((p) => (p > 0.5 ? 1 : 0))
  }, [data, split])

  // The GCN trains in the site's stage worker.
  const stages = useMemo(
    () => [
      contentStage<undefined, number[][]>({
        name: 'training',
        module: 'semi-supervised-node-classification/gcn',
        fn: 'trainGcn',
        input: (): GcnInput => ({
          edges: data.edges,
          x: data.x,
          train: split.labelled,
          y: data.y,
          hidden: HIDDEN,
          steps,
          stepSize,
          seed,
        }),
      }),
    ],
    [data, split, steps, stepSize, seed],
  )
  const job = useJob<number[][]>({ stages, inputs: [data, split, steps, stepSize, seed] })
  const finished = job.phase === 'done' && job.result !== undefined
  const gcn = useMemo(
    () => (finished && job.result ? job.result.map((z) => (z[1] > z[0] ? 1 : 0)) : null),
    [finished, job.result],
  )

  const panel = useCallback(
    (pred: readonly number[] | null, title: string, stale: boolean) => (f: Figure) => {
      const at = (rows: readonly number[]) => ({ x: rows.map((i) => layout[i].x), y: rows.map((i) => layout[i].y) })
      const wrong = pred ? U.filter((i) => pred[i] !== data.y[i]) : []
      return cartesian(
        [
          lines([
            {
              name: 'edge',
              x: data.edges.flatMap(([a, b]) => [layout[a].x, layout[b].x, NaN]),
              y: data.edges.flatMap(([a, b]) => [layout[a].y, layout[b].y, NaN]),
              colour: t.muted,
              width: 0.6,
              opacity: 0.7,
            },
          ]),
          points(
            [
              { name: 'wrong', ...at(wrong), colour: t.tab7, size: 15, opacity: stale ? 0.3 : 0.6 },
              ...(pred
                ? [0, 1].map((c) => ({
                    name: `predicted class ${c}`,
                    ...at(U.filter((i) => pred[i] === c)),
                    colour: c === 0 ? t.tab0 : t.tab1,
                    size: 8,
                    opacity: stale ? 0.35 : 1,
                  }))
                : []),
              { name: 'labelled', ...at(split.labelled), colour: t.fg, size: 10 },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: f,
          title,
          aspect: 'equal',
          x: { show: false, splitLine: false },
          y: { show: false, splitLine: false },
        },
      )
    },
    [data, layout, U, split, t],
  )
  const buildPropagated = useMemo(() => panel(propagated, 'label propagation (graph only)', false), [panel, propagated])
  const buildGcn = useMemo(
    () => panel(gcn, 'graph convolutional network (graph and features)', !finished),
    [panel, gcn, finished],
  )

  const failed = job.phase === 'error'
  const gcnAccuracy = gcn && finished ? formatNumber(accuracyOf(gcn, data.y, U)) : failed ? 'failed' : 'training…'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Graph, features, or both"
      caption={`Each panel draws the same graph, coloured by the predicted class of every unlabelled node; ink nodes are labelled, a red halo marks a mistake. Left: harmonic label propagation, which uses only the edges. Right: a two-layer graph convolutional network (${HIDDEN} hidden units, full-batch Adam on the labelled nodes' cross-entropy, trained in your browser's worker), which uses the edges and the node features. The block model has ${2 * BLOCK} nodes in two blocks; nodes of the same block are joined with the first probability and nodes of different blocks with the second, and each node has 4 features whose class mean is $\\mu$ along one axis plus unit Gaussian noise. With a homophilous graph and weak features the network beats both single sources; with equal edge probabilities the graph carries no class information and the network falls below the features alone. The karate club has no features, each member being its own one-hot vector, so the network can only use the graph.${failed ? ' (Training failed.)' : ''}`}
      controls={
        <>
          <Select label="graph" value={graph} options={GRAPHS} onChange={(v) => set({ graph: v })} />
          {graph === 'block' && (
            <>
              <NumberField
                label="edge probability within a block"
                value={pIn}
                onChange={(v) => set({ pIn: v })}
                min={0}
                max={0.4}
                step={0.01}
              />
              <NumberField
                label="edge probability across blocks"
                value={pOut}
                onChange={(v) => set({ pOut: v })}
                min={0}
                max={0.4}
                step={0.01}
              />
              <NumberField
                label="feature signal $\mu$"
                value={signal}
                onChange={(v) => set({ signal: v })}
                min={0}
                max={3}
                step={0.1}
              />
            </>
          )}
          <NumberField
            label="labelled nodes per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={15}
            step={1}
            integer
            ladder={[1, 3, 10]}
          />
          <NumberField
            label="training steps (Adam)"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={2000}
            step={1}
            integer
            ladder={[50, 200, 500]}
          />
          <NumberField
            label="learning rate"
            value={stepSize}
            onChange={(v) => set({ stepSize: v })}
            min={1e-4}
            max={1}
            log
            ladder={[0.005, 0.02, 0.05]}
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
      readouts={[
        { label: 'edge homophily', value: formatNumber(homophily) },
        { label: 'label propagation', value: formatNumber(accuracyOf(propagated, data.y, U)) },
        {
          label: 'features only (logistic)',
          value: data.hasFeatures ? formatNumber(accuracyOf(featuresOnly, data.y, U)) : 'no features',
        },
        { label: 'graph convolutional network', value: gcnAccuracy },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildPropagated} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildGcn} />
      </div>
    </FigureFrame>
  )
}
