import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { pca } from 'omai-engine/decomposition'
import { tsne, tsneAlgorithm, tsneSetup } from 'omai-engine/manifold'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { groupedPoints } from '../../_shared/charts'
import { CLUSTER_NAMES, clusters } from './data'

const ITERATIONS = 500
const EVERY = 2
const PERPLEXITIES = [
  { value: '5', label: '5' },
  { value: '15', label: '15' },
  { value: '30', label: '30' },
  { value: '50', label: '50' },
] as const

type Perplexity = (typeof PERPLEXITIES)[number]['value']

/** Exact t-SNE from small random positions, 100 iterations of early exaggeration (12), every second iteration kept. */
function run(x: number[][], perplexity: number, seed: number) {
  const h = { ...tsne.hyper, perplexity, init: 'random' as const, method: 'exact' as const }
  const setup = tsneSetup(x, h, keyFromPath(0, 'tsne-explorer', seed))
  const algorithm = tsneAlgorithm(setup.p, setup.start, {
    learningRate: setup.learningRate,
    earlyExaggeration: 12,
    exaggerationIter: 100,
  })
  const kept = Array.from(iterate(algorithm, { maxSteps: ITERATIONS })).filter(({ t }) => t % EVERY === 0)
  return { snapshots: kept.map(({ state }) => state.y.map((r) => [r[0], r[1]])), kl: kept.map(({ state }) => state.kl) }
}

export function TsneExplorer() {
  const data = useMemo(() => {
    const { x, labels } = clusters()
    const projected = toArray(pca.with({ nComponents: 2 }).fit({ x }).transform(x)) as number[][]
    return { x, labels, pca: projected }
  }, [])
  const { values: state, set } = useParams({ perplexity: '30' as Perplexity, seed: 1 })
  const tk = useTokens()
  const result = useMemo(() => run(data.x, Number(state.perplexity), state.seed), [data, state.perplexity, state.seed])
  const playback = usePlayback(result.snapshots.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const at = Math.min(playback.frame, result.snapshots.length - 1)
  const y = result.snapshots[at]

  const xRange = useHeldRange(fitRange(y.map((v) => v[0])))
  const yRange = useHeldRange(fitRange(y.map((v) => v[1])))
  const buildTsne = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            groupedPoints(
              tk,
              y.map((v) => v[0]),
              y.map((v) => v[1]),
              data.labels,
              CLUSTER_NAMES,
            ),
          ),
        ],
        { figure: fig, x: { label: 't-SNE 1', limits: xRange }, y: { label: 't-SNE 2', limits: yRange } },
      ),
    [y, data, xRange, yRange, tk],
  )
  const buildPca = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            groupedPoints(
              tk,
              data.pca.map((v) => v[0]),
              data.pca.map((v) => v[1]),
              data.labels,
              CLUSTER_NAMES,
            ),
          ),
        ],
        { figure: fig, x: { label: 'PC 1' }, y: { label: 'PC 2' } },
      ),
    [data, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="t-SNE against PCA on four clusters in ten dimensions"
      playback={playback}
      controls={
        <>
          <Choice
            label="perplexity"
            value={state.perplexity}
            options={PERPLEXITIES}
            onChange={(perplexity) => set({ perplexity })}
          />
          <NumberField
            label="random seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `iteration ${f * EVERY}`} />
          </div>
        </>
      }
      caption="A and B are tight clusters 3 apart; C is four times as wide; D is tight and 12 away from the rest. PCA (right) keeps these proportions. t-SNE (left) separates every cluster but compresses C's extra width and shrinks the relative gap to D, and the picture changes with perplexity. Play to watch early exaggeration (the first 100 iterations) pull each cluster together before the layout spreads out."
      readouts={[{ label: '$\\mathrm{KL}(P \\parallel Q)$ at this iteration', value: formatNumber(result.kl[at]) }]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildTsne} />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildPca} />
      </div>
    </FigureFrame>
  )
}
