import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { Method, PretrainInput, PretrainResult } from './pretrain.stage'

const METHODS: { value: Method; label: string }[] = [
  { value: 'dgi', label: 'DGI' },
  { value: 'grace', label: 'GRACE' },
  { value: 'graphmae', label: 'GraphMAE' },
]
const LOSS_NAMES: Record<Method, string> = {
  dgi: 'discriminator cross-entropy',
  grace: 'InfoNCE, both directions',
  graphmae: 'scaled cosine error',
}

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Three self-supervised objectives for a GCN encoder on a two-community graph with noisy features: the training loss,
 * the learned embeddings, and how well a linear probe with ten labels reads the communities from them.
 */
export function GraphPretraining() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'grace' as Method,
    mu: 1,
    pOut: 0.02,
    edgeDrop: 0.2,
    featureMask: 0.2,
    nodeMask: 0.5,
    steps: 200,
    learningRate: 0.01,
    seed: 1,
  })
  const { method, mu, pOut, edgeDrop, featureMask, nodeMask, steps, learningRate, seed } = values

  const stages = useMemo(() => {
    const input: PretrainInput = { method, mu, pOut, edgeDrop, featureMask, nodeMask, steps, learningRate, seed }
    return [
      contentStage<undefined, PretrainResult>({
        name: 'pre-training the encoder',
        module: 'self-supervised-learning-on-graphs/pretrain',
        fn: 'pretrainGraph',
        input: () => input,
      }),
    ]
  }, [method, mu, pOut, edgeDrop, featureMask, nodeMask, steps, learningRate, seed])
  const job = useJob<PretrainResult>({
    stages,
    inputs: [method, mu, pOut, edgeDrop, featureMask, nodeMask, steps, learningRate, seed],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        result && result.losses.length > 0
          ? [
              lines([
                {
                  name: 'loss',
                  x: result.losses.map((_, i) => i + 1),
                  y: result.losses,
                  colour: t.tab2,
                  opacity: stale ? 0.4 : 1,
                },
              ]),
            ]
          : [],
        { figure: fig, title: 'training loss', x: { label: 'step' }, y: { label: LOSS_NAMES[method] } },
      ),
    [result, stale, method, t],
  )
  const buildEmbedding = useCallback(
    (fig: Figure) => {
      const r = result
      const block = (c: number) => (r ? r.labels.map((l, i) => (l === c ? i : -1)).filter((i) => i >= 0) : [])
      return cartesian(
        r && r.plane.length > 0
          ? [
              points(
                [0, 1].map((c) => ({
                  name: `community ${c + 1}`,
                  x: block(c).map((i) => r.plane[i][0]),
                  y: block(c).map((i) => r.plane[i][1]),
                  colour: c === 0 ? t.tab0 : t.tab1,
                  size: 7,
                  opacity: stale ? 0.4 : 0.9,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'pre-trained embeddings, first two principal components',
          aspect: 'equal',
          x: { label: 'PC 1' },
          y: { label: 'PC 2' },
        },
      )
    },
    [result, stale, t],
  )

  const fmt = (v: number | undefined) => (v === undefined ? '—' : formatNumber(v, { digits: 3 }))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pre-training a graph encoder without labels"
      caption={`A graph of 100 nodes in two communities of 50, with edge probability 0.1 inside a community and $p_{\\mathrm{out}}$ across, and 32 noisy features per node whose class means differ by $\\mu$. A one-layer GCN encoder (16 dimensions) is pre-trained in the worker without labels by the chosen objective: DGI tells real node embeddings from those of a copy with shuffled features; GRACE matches each node across two views made by dropping edges and masking feature columns; GraphMAE hides the features of some nodes and reconstructs them. A logistic-regression probe then gets five labelled nodes per community and is scored on the rest, averaged over ten draws of the labelled nodes. Left: the loss. Right: the frozen embeddings, coloured by community, which the objective never saw. At the defaults, raw features give about 0.57, the untrained encoder 0.72 (the graph alone helps), and pre-training lifts it to 0.80–0.83. Raise $p_{\\mathrm{out}}$ to 0.06 and the graph stops carrying the communities: every encoder falls to 0.53–0.64.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="objective"
            value={method}
            options={METHODS}
            onChange={(v) => set({ method: v })}
            width="auto"
          />
          <NumberField
            label="feature signal $\mu$"
            value={mu}
            onChange={(v) => set({ mu: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="edge probability across communities"
            value={pOut}
            onChange={(v) => set({ pOut: v })}
            min={0}
            max={0.1}
            step={0.005}
          />
          {method === 'grace' && (
            <>
              <NumberField
                label="edges dropped per view"
                value={edgeDrop}
                onChange={(v) => set({ edgeDrop: v })}
                min={0}
                max={0.9}
                step={0.05}
              />
              <NumberField
                label="feature columns masked per view"
                value={featureMask}
                onChange={(v) => set({ featureMask: v })}
                min={0}
                max={0.9}
                step={0.05}
              />
            </>
          )}
          {method === 'graphmae' && (
            <NumberField
              label="nodes masked"
              value={nodeMask}
              onChange={(v) => set({ nodeMask: v })}
              min={0.05}
              max={0.95}
              step={0.05}
            />
          )}
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[50, 200, 500, 1000]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.001, 0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'probe accuracy, raw features', value: fmt(result?.probe.raw) },
        { label: 'probe accuracy, untrained encoder', value: fmt(result?.probe.random) },
        { label: 'probe accuracy, pre-trained encoder', value: fmt(result?.probe.pretrained) },
        { label: 'training time (s)', value: fmt(result?.seconds) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildLoss} />
        <ResponsiveChart className="min-w-0" square build={buildEmbedding} />
      </div>
    </FigureFrame>
  )
}
