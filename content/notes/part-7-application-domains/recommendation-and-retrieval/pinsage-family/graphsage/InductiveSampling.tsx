import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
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
import type { SageStudyInput, SageStudyResult } from './inductive.stage'

const BLOCK = 100
const FEATURES = 8
const HIDDEN = 16
const MAX_FANOUT = 16
/** Panels 260 px high at a half-page width. */
const ASPECT = 352 / 260

/** The last finished result of a job, kept on screen while the next one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Inductive GraphSAGE on a contextual block model: train a two-layer network with sampled neighbourhoods on one graph,
 * then classify the nodes of a second graph from the same model that training never saw, at each test-time fan-out.
 */
export function InductiveSampling() {
  const { values, set } = useParams({
    pIn: 0.08,
    pOut: 0.02,
    signal: 1,
    trainFanout: 5,
    steps: 150,
    stepSize: 0.02,
    seed: 1,
  })
  const { pIn, pOut, signal, trainFanout, steps, stepSize, seed } = values
  const t = useTokens()

  const stages = useMemo(() => {
    const input: SageStudyInput = {
      block: BLOCK,
      pIn,
      pOut,
      signal,
      features: FEATURES,
      hidden: HIDDEN,
      trainFanout,
      steps,
      stepSize,
      seed,
    }
    return [
      contentStage<undefined, SageStudyResult>({
        name: 'training GraphSAGE',
        module: 'graphsage/inductive',
        fn: 'runSageStudy',
        input: () => input,
      }),
    ]
  }, [pIn, pOut, signal, trainFanout, steps, stepSize, seed])
  const job = useJob<SageStudyResult>({ stages, inputs: [stages] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const opacity = stale ? 0.4 : 1

  const setFanout = (x: number) => set({ trainFanout: Math.max(1, Math.min(MAX_FANOUT, Math.round(x))) })

  const buildAccuracy = useCallback(
    (fig: Figure) => {
      const S = result?.fanouts ?? []
      const across = [0, MAX_FANOUT + 1]
      return cartesian(
        [
          ...(result
            ? [
                band([
                  {
                    name: 'lowest to highest of 8 draws',
                    x: S,
                    lower: result.lowest,
                    upper: result.highest,
                    colour: t.tab0,
                    opacity: stale ? 0.1 : 0.2,
                  },
                ]),
              ]
            : []),
          lines([
            {
              name: 'GraphSAGE, sampled',
              x: result ? S : [],
              y: result ? result.accuracy : [],
              colour: t.tab0,
              markers: true,
              opacity,
            },
            {
              name: 'GraphSAGE, every neighbour',
              x: result ? across : [],
              y: result ? [result.full, result.full] : [],
              colour: t.fg,
              dash: 'dashed',
              opacity,
            },
            {
              name: 'features only (perceptron)',
              x: result ? across : [],
              y: result ? [result.featuresOnly, result.featuresOnly] : [],
              colour: t.tab1,
              dash: 'dashed',
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy on the unseen graph',
          x: { label: 'neighbours sampled per node and layer, $S$', limits: [0, MAX_FANOUT + 1] },
          y: { label: 'test accuracy', limits: [0.5, 1] },
        },
      )
    },
    [result, stale, opacity, t],
  )

  const buildFlips = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'predictions that change between draws',
              x: result ? result.fanouts : [],
              y: result ? result.flips : [],
              colour: t.tab2,
              markers: true,
              opacity,
            },
          ]),
          ...(result
            ? [
                points([
                  {
                    name: 'mean degree',
                    x: [result.degree],
                    y: [0],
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
          title: 'sampling noise in the predictions',
          x: { label: 'neighbours sampled per node and layer, $S$', limits: [0, MAX_FANOUT + 1] },
          y: { label: 'share of nodes', limits: [0, 0.5] },
        },
      ),
    [result, opacity, t],
  )

  const failed = job.phase === 'error'
  const status = failed ? ' (Training failed.)' : stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''
  const at = (S: number) => {
    const i = result ? result.fanouts.indexOf(S) : -1
    return result && i >= 0 ? formatNumber(result.accuracy[i]) : '…'
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="GraphSAGE on a graph it never saw"
      caption={`Two graphs are drawn from the same contextual block model: two communities of ${BLOCK} nodes, an edge within a community with the first probability and across communities with the second, and ${FEATURES} node features whose community mean has length $\\mu$, plus unit Gaussian noise. A two-layer GraphSAGE network (mean aggregator, ${HIDDEN} hidden units, Adam on the cross-entropy of every node) trains on the first graph, drawing a fresh sample of $S$ neighbours per node and layer at every step, in your browser's worker. It then classifies the nodes of the second graph without retraining. Left: test accuracy as a function of the number of neighbours sampled at test time (mean and range over 8 draws), against the same network aggregating every neighbour and a perceptron of the same width on the features alone. Right: the share of test nodes whose predicted class changes from one draw to the next; the diamond marks the mean degree. Drag the vertical line to set the training fan-out. At the defaults the graph lifts accuracy from about 0.64 to 0.84, a test fan-out of 5 comes within 0.04 of the full neighbourhood, and one sampled neighbour flips about a third of the predictions. With equal edge probabilities the graph carries no class information and GraphSAGE falls to or below the perceptron's level.${status}`}
      controls={
        <>
          <NumberField
            label="edge probability within a community"
            value={pIn}
            onChange={(v) => set({ pIn: v })}
            min={0}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="edge probability across communities"
            value={pOut}
            onChange={(v) => set({ pOut: v })}
            min={0}
            max={0.3}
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
          <NumberField
            label="training fan-out $S$"
            value={trainFanout}
            onChange={(v) => set({ trainFanout: v })}
            min={1}
            max={MAX_FANOUT}
            step={1}
            integer
            ladder={[2, 5, 10]}
          />
          <NumberField
            label="training steps (Adam)"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={1000}
            step={1}
            integer
            ladder={[50, 150, 400]}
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
        { label: 'edge homophily (test graph)', value: result ? formatNumber(result.homophily) : '…' },
        { label: 'features only', value: result ? formatNumber(result.featuresOnly) : '…' },
        { label: 'S = 1 at test', value: at(1) },
        { label: 'S = 5 at test', value: at(5) },
        { label: 'every neighbour', value: result ? formatNumber(result.full) : '…' },
        { label: 'training graph, every neighbour', value: result ? formatNumber(result.train) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={ASPECT}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={trainFanout}
              onChange={setFanout}
              min={1}
              max={MAX_FANOUT}
              step={1}
              label="training S"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildFlips} />
      </div>
    </FigureFrame>
  )
}
