import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { lloydAlgorithm } from 'omai-engine/cluster'
import { iterate } from 'omai-engine/trace'
import { contentStage } from '@/workers/stage'
import {
  RESTARTS,
  SEEDINGS,
  eightBlobs,
  seeds,
  type Seeding,
  type SeedingInput,
  type SeedingResult,
} from './seeding.stage'

const N = 400
const LIMITS: [number, number] = [-9, 9]
const EDGES = Array.from({ length: 21 }, (_, i) => 1 + i / 10)
const INPUT: SeedingInput = { n: N }

const LABEL: Record<Seeding, string> = { random: 'random points', 'kmeans++': 'k-means++', greedy: 'greedy k-means++' }
const colourOf = (t: Tokens, g: Seeding) => ({ random: t.tab0, 'kmeans++': t.tab1, greedy: t.tab2 })[g]

/** One restart of Lloyd's algorithm from a seeding: each centre's path and the final inertia (omai). */
function run(x: number[][], seeding: Seeding, seed: number) {
  const init = seeds(x, seeding, seed)
  const states = Array.from(iterate(lloydAlgorithm(x, init), { maxSteps: 100 }), (s) => s.state)
  const last = states[states.length - 1]
  const paths = init.map((_, j) => ({ x: states.map((s) => s.centres[j][0]), y: states.map((s) => s.centres[j][1]) }))
  return { init, paths, centres: last.centres, inertia: last.inertia, rounds: states.length - 1 }
}

/** One run on the data: the seeds, the paths of the centres and the final centres. */
function runChart(fig: Figure, t: Tokens, x: number[][], r: ReturnType<typeof run>, colour: string) {
  return cartesian(
    [
      points([{ name: 'data', x: x.map((p) => p[0]), y: x.map((p) => p[1]), colour: t.muted, size: 4, opacity: 0.6 }]),
      lines(
        r.paths.map((p) => ({
          name: 'centre paths',
          x: p.x,
          y: p.y,
          colour,
          width: 1.5,
        })),
      ),
      points([
        { name: 'seeds', x: r.init.map((c) => c[0]), y: r.init.map((c) => c[1]), colour, size: 9 },
        {
          name: 'final centres',
          x: r.centres.map((c) => c[0]),
          y: r.centres.map((c) => c[1]),
          colour: t.fg,
          symbol: 'diamond',
          size: 13,
        },
      ]),
    ],
    // No legend: the caption names the marks, and a legend would take the height of a third-width panel.
    {
      figure: fig,
      aspect: 'equal',
      legend: false,
      x: { label: '$x_1$', limits: LIMITS },
      y: { label: '$x_2$', limits: LIMITS },
    },
  )
}

/** k-means on eight blobs from random and from k-means++ seeds, and the final inertia of 100 restarts of each. */
export function SeedingRestarts() {
  const t = useTokens()
  const { values, set } = useParams({ seed: 0 })
  const { seed } = values
  const x = useMemo(() => eightBlobs(N), [])
  const shown = useMemo(() => ({ random: run(x, 'random', seed), 'kmeans++': run(x, 'kmeans++', seed) }), [x, seed])

  const stages = useMemo(
    () => [
      contentStage<undefined, SeedingResult>({
        name: '100 restarts per seeding',
        module: 'k-means-initialisation-and-variants/seeding',
        fn: 'restarts',
        input: () => INPUT,
      }),
    ],
    [],
  )
  const job = useJob<SeedingResult>({ stages, inputs: [INPUT] })
  const [last, setLast] = useState<SeedingResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const study = finished ?? last
  const best = study?.best ?? NaN

  const buildRandom = useCallback((fig: Figure) => runChart(fig, t, x, shown.random, t.tab0), [shown, x, t])
  const buildPlusPlus = useCallback((fig: Figure) => runChart(fig, t, x, shown['kmeans++'], t.tab1), [shown, x, t])

  const buildHistogram = useCallback(
    (fig: Figure) =>
      cartesian(
        study
          ? [
              ...SEEDINGS.map((g) =>
                histogram(
                  study.inertia[g].map((v) => Math.min(v / study.best, 2.999)),
                  { bins: EDGES, name: LABEL[g], colour: colourOf(t, g), opacity: 0.45 },
                ),
              ),
              points([
                {
                  name: 'this restart',
                  x: [shown.random.inertia / study.best, shown['kmeans++'].inertia / study.best],
                  y: [0, 0],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 12,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'final inertia / lowest found', limits: [1, 3] },
          y: { label: `restarts (of ${RESTARTS})`, limits: [0, 70] },
        },
      ),
    [study, shown, t],
  )

  const ratio = (v: number) => (Number.isFinite(best) ? formatNumber(v / best) : '…')
  const within = (g: Seeding) => (study ? study.inertia[g].filter((v) => v < 1.01 * study.best).length : NaN)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random seeds against k-means++ seeds"
      caption={`Four hundred points in eight Gaussian blobs, clustered with $k = 8$. Left: Lloyd's algorithm from 8 random data points (blue); middle: from k-means++ seeds (orange). Faint grey dots are the data, coloured dots the seeds, coloured lines the paths of the centres, ink diamonds the final centres. Change the restart seed to see other runs: random seeds often put two seeds in one blob and leave a blob with none, and Lloyd's algorithm cannot move a centre across the empty space between blobs. Right: final inertia over ${RESTARTS} restarts of each seeding (random blue, k-means++ orange, greedy k-means++ green), divided by the lowest inertia any run found, with this restart's two runs marked by ink diamonds on the axis. Greedy k-means++ draws several candidates per pick and keeps the one that lowers the inertia most.`}
      controls={
        <NumberField
          label="restart seed"
          value={seed}
          onChange={(v) => set({ seed: v })}
          min={0}
          max={RESTARTS - 1}
          integer
        />
      }
      readouts={[
        { label: 'random: inertia ratio', value: ratio(shown.random.inertia) },
        { label: 'k-means++: inertia ratio', value: ratio(shown['kmeans++'].inertia) },
        {
          label: 'within 1% of best (random / ++ / greedy)',
          value: study ? SEEDINGS.map(within).join(' / ') : '…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildRandom} />
        <ResponsiveChart className="min-w-0" square build={buildPlusPlus} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildHistogram} />
      </div>
    </FigureFrame>
  )
}
