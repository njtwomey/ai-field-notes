import { useCallback, useMemo, useState } from 'react'
import { cartesian, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { Sources, SourcesInput } from '../_shared/sources-of-variance.stage'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const FRESH = 3000
const TRUTH_SETS = 20
const ROWS = ['seed', 'split', 'both'] as const
/** Vertical offsets within a row, so that runs with equal accuracy (multiples of 1/test size) do not hide each other. */
const JITTER = [-0.24, -0.12, 0, 0.12, 0.24]

/** The last result a job finished with, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * The test accuracy of a random forest on one benchmark data set, re-run with a new seed, a new train–test split, or
 * both, beside the algorithm's expected accuracy on the population (computed in the stage worker).
 */
export function SourcesOfVariance() {
  const tk = useTokens()
  const [n, setN] = useState(450)
  const [trees, setTrees] = useState(15)
  const [runs, setRuns] = useState(30)
  const stages = useMemo(
    () => [
      contentStage<undefined, Sources>({
        name: 'fitting forests',
        module: 'comparing-learning-algorithms/_shared/sources-of-variance',
        fn: 'sourcesOfVariance',
        input: (): SourcesInput => ({ n, trees, runs, truthSets: TRUTH_SETS, fresh: FRESH }),
      }),
    ],
    [n, trees, runs],
  )
  const job = useJob<Sources>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const build = useCallback(
    (fig: Figure) => {
      const colours = [tk.tab0, tk.tab1, tk.tab2]
      return cartesian(
        study === undefined
          ? []
          : [
              points(
                study.series.map((s, row) => ({
                  name: ROWS[row],
                  x: s,
                  y: s.map((_, r) => row + JITTER[r % JITTER.length]),
                  colour: colours[row],
                  size: 5,
                  opacity: stale ? 0.4 : 1,
                })),
              ),
              referenceLines({ x: [{ value: study.truth, label: 'truth' }] }, { colour: tk.fg, dash: 'solid' }),
            ],
        {
          figure: fig,
          x: { label: 'test accuracy' },
          y: {
            limits: [-0.5, ROWS.length - 0.5],
            inverse: true,
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (ROWS[v] ?? '') : ''),
          },
        },
      )
    },
    [study, stale, tk],
  )
  const status = job.phase === 'running' ? ` (Fitting forests: ${Math.round(100 * job.progress)}%.)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Seeds, splits and the spread of a benchmark score"
      caption={`One benchmark data set of n rows (five standard-normal inputs; the class depends on the radius in the first two). A random forest is trained on two thirds and tested on the remaining third. Each dot is one run, spread vertically within its row so that equal accuracies stay visible. The row seed re-runs with new random seeds for the forest on a fixed split; split keeps the seed and draws a new split; both changes both, as an honest re-run would. The vertical line is the forest's expected accuracy on the population, estimated from ${TRUTH_SETS} fresh training sets scored on ${FRESH} fresh rows: the quantity every run is trying to measure.${status}`}
      controls={
        <>
          <NumberField
            label="rows in the benchmark n"
            value={n}
            onChange={setN}
            min={90}
            max={1500}
            integer
            ladder={[150, 450, 1200]}
            slider={false}
          />
          <NumberField
            label="trees"
            value={trees}
            onChange={setTrees}
            min={1}
            max={100}
            integer
            ladder={[1, 15, 50]}
            slider={false}
          />
          <NumberField
            label="runs per source"
            value={runs}
            onChange={setRuns}
            min={5}
            max={100}
            integer
            ladder={[10, 30, 60]}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'standard deviation over runs: seed only', value: study ? fmt(study.sds[0]) : '—' },
        { label: 'split only', value: study ? fmt(study.sds[1]) : '—' },
        { label: 'seed and split', value: study ? fmt(study.sds[2]) : '—' },
        { label: `binomial, ${study?.testSize ?? '—'} test rows`, value: study ? fmt(study.binomial) : '—' },
        {
          label: 'two runs of the same algorithm: 95th percentile of their gap',
          value: study ? fmt(study.gap95) : '—',
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
