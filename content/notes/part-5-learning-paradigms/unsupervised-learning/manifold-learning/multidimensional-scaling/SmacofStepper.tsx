import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { keyFromPath, permutation } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { groupedPoints } from '../../_shared/charts'
import { irisDissimilarities, smacofTrace } from '../_shared/scaling'

type Start = 'random' | 'classical'

const START_OPTIONS: { value: Start; label: string }[] = [
  { value: 'random', label: 'random' },
  { value: 'classical', label: 'classical MDS' },
]
const SPECIES = ['setosa', 'versicolor', 'virginica']
const MAX_STEPS = 300
/** Pairs drawn in the Shepard diagram: a fixed random subset of the 11 175. */
const SHEPARD_PAIRS = 800

export function SmacofStepper() {
  const tk = useTokens()
  const { values: state, set } = useParams({ start: 'random' as Start, seed: 1 })
  const data = useMemo(() => {
    const { delta, species } = irisDissimilarities()
    const n = delta.length
    const all: [number, number][] = []
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) all.push([i, j])
    const order = toFlat(permutation(keyFromPath(0, 3), all.length))
    const pairs = order.slice(0, SHEPARD_PAIRS).map((p) => all[p])
    let total = 0
    for (const [i, j] of all) total += delta[i][j] ** 2
    return { delta, species, pairs, total }
  }, [])
  const trace = useMemo(
    () => smacofTrace(data.delta, state.start, state.seed, MAX_STEPS),
    [data, state.start, state.seed],
  )

  const walk = usePlayback(trace.stress.length, { fps: 60 })
  const { pause, seek } = walk
  // A new run opens at its start.
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const step = Math.min(walk.frame, trace.stress.length - 1)
  const y = trace.configurations[step]
  const stress = trace.stress[step]
  const normalised = Math.sqrt(stress / data.total)

  const runKey = `${state.start}:${state.seed}`
  const last = trace.configurations[trace.configurations.length - 1]
  const xRange = useHeldRange(fitRange([...y.map((r) => r[0]), ...last.map((r) => r[0])]), runKey)
  const yRange = useHeldRange(fitRange([...y.map((r) => r[1]), ...last.map((r) => r[1])]), runKey)

  const shepard = useMemo(() => {
    const dist = (i: number, j: number) => Math.hypot(y[i][0] - y[j][0], y[i][1] - y[j][1])
    return { x: data.pairs.map(([i, j]) => data.delta[i][j]), y: data.pairs.map(([i, j]) => dist(i, j)) }
  }, [data, y])
  const steps = useMemo(() => trace.stress.map((_, i) => i), [trace])
  const normalisedStress = useMemo(() => trace.stress.map((s) => Math.sqrt(s / data.total)), [trace, data])

  const buildConfiguration = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            groupedPoints(
              tk,
              y.map((r) => r[0]),
              y.map((r) => r[1]),
              data.species,
              SPECIES,
              { size: 6 },
            ),
          ),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$y_1$', limits: xRange }, y: { label: '$y_2$', limits: yRange } },
      ),
    [y, data, xRange, yRange, tk],
  )
  const buildShepard = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'perfect fit', x: [0, 8], y: [0, 8], colour: tk.muted, dash: 'dashed' }]),
          points([{ name: 'pairs', x: shepard.x, y: shepard.y, colour: tk.tab0, size: 4, opacity: 0.5 }]),
        ],
        {
          figure: fig,
          x: { label: 'dissimilarity $\\delta_{ij}$', limits: [0, 8] },
          y: { label: 'embedded distance', limits: [0, 8] },
        },
      ),
    [shepard, tk],
  )
  const buildStress = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'normalised stress', x: steps, y: normalisedStress, colour: tk.tab0 }]),
          points([{ name: 'this step', x: [step], y: [normalised], colour: tk.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'Guttman transform', limits: [0, MAX_STEPS] },
          y: { label: 'normalised stress', scale: 'log', limits: [0.02, 1] },
        },
      ),
    [steps, normalisedStress, step, normalised, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SMACOF lowers the stress of an iris map, one Guttman transform at a time"
      playback={walk}
      controls={
        <>
          <Choice label="start" value={state.start} options={START_OPTIONS} onChange={(start) => set({ start })} />
          {state.start === 'random' && (
            <NumberField
              label="random seed"
              value={state.seed}
              onChange={(seed) => set({ seed })}
              min={1}
              max={20}
              step={1}
              integer
            />
          )}
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `step ${i}`} />
          </div>
        </>
      }
      caption="Metric MDS of the 150 iris flowers from the Euclidean distances between their four measurements (engine smacofAlgorithm). Left: the configuration after each Guttman transform, coloured by species; play to step through the transforms from the start. Top right: the Shepard diagram, embedded distance against dissimilarity for 800 of the 11 175 pairs (blue); a perfect map puts every pair on the dashed grey line. Bottom right: the normalised stress (blue, the current step an ink diamond), the square root of the stress over the sum of squared dissimilarities. From random seed 1 the stress falls from 0.86 to 0.033 in 300 steps; seed 2 stops in a worse local minimum at 0.043. The classical MDS start begins at 0.042 and reaches 0.033 in about 20 steps."
      readouts={[
        { label: 'step', value: String(step) },
        { label: 'stress', value: formatNumber(stress) },
        { label: 'normalised stress', value: formatNumber(normalised) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildConfiguration} />
        <div className="flex min-w-0 flex-col gap-4">
          <ResponsiveChart aspect={360 / 220} build={buildShepard} />
          <ResponsiveChart aspect={360 / 220} build={buildStress} />
        </div>
      </div>
    </FigureFrame>
  )
}
