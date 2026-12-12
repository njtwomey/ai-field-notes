import { useCallback, useMemo, useState } from 'react'
import { cartesian, polygons, referenceLines, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { TESTS, type TypeIReplicate } from '../_shared/equalLearners'
import type { ReplicatesInput } from '../_shared/type-i-replicates.stage'

const ALPHA = 0.05
const BAR = 0.3
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/** The last result a job finished with, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** The six tests' p-values on one simulated data set, beside the true difference between the learners. */
export function AllTests() {
  const t = useTokens()
  const [n, setN] = useState(200)
  const [handicap, setHandicap] = useState(0)
  const [seed, setSeed] = useState(3)
  const stages = useMemo(
    () => [
      contentStage<undefined, TypeIReplicate[]>({
        name: 'testing',
        module: 'comparing-learning-algorithms/_shared/type-i-replicates',
        fn: 'replicates',
        input: (): ReplicatesInput => ({
          root: 'comparing/type-i',
          n,
          handicap,
          repeats: 10,
          from: seed,
          to: seed + 1,
          done: [],
        }),
      }),
    ],
    [n, handicap, seed],
  )
  const job = useJob<TypeIReplicate[]>({ stages, inputs: [stages] })
  const result = useLastResult(job.phase === 'done' ? job.result?.[0] : undefined)
  const stale = job.phase === 'running'
  const view = useMemo(() => {
    if (result === undefined) return null
    const ps = TESTS.map((test) => Math.max(result.p[test.key], 1e-6))
    const index = TESTS.map((_, i) => i)
    return { reject: index.filter((i) => ps[i] <= ALPHA), keep: index.filter((i) => ps[i] > ALPHA), ps }
  }, [result])
  const build = useCallback(
    (fig: Figure) => {
      // Bars hang from p = 1 down to each p-value on the log axis.
      const bars = (index: number[], name: string, colour: string): Polygon[] =>
        view === null
          ? []
          : index.map((i) => ({
              name,
              colour,
              opacity: stale ? 0.35 : 0.8,
              edges: false,
              points: [
                [i - BAR, 1],
                [i + BAR, 1],
                [i + BAR, view.ps[i]],
                [i - BAR, view.ps[i]],
              ],
            }))
      const shapes =
        view === null ? [] : [...bars(view.reject, 'rejects', t.tab1), ...bars(view.keep, 'does not reject', t.tab0)]
      return cartesian(
        [
          ...(shapes.length === 0 ? [] : [polygons(shapes)]),
          referenceLines({ y: [{ value: ALPHA, label: 'α = 0.05' }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: {
            limits: [-0.5, TESTS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (TESTS[v]?.axis ?? '') : ''),
          },
          y: { label: 'p-value (log scale)', scale: 'log', limits: [1e-6, 1] },
        },
      )
    },
    [view, stale, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Six tests, one data set"
      caption="One simulated data set from the circle problem: learner A is a depth-4 decision tree on the inputs, B the same tree on the inputs rotated by 45°, with optional noise on B's inputs. Each bar is one test's p-value for the hypothesis that A and B are equally accurate, on a log scale; bars that reach below the dashed line reject at 5%. The resampled tests use 10 repeats of 10-fold cross-validation. Step through data sets with no noise: the learners are then equally good, and the naive paired t-test on the 100 resampled differences rejects on most of them."
      controls={
        <>
          <NumberField
            label="rows n"
            value={n}
            onChange={setN}
            min={60}
            max={600}
            integer
            ladder={[100, 200, 400]}
            slider={false}
          />
          <NumberField
            label="noise on B's inputs"
            value={handicap}
            onChange={setHandicap}
            min={0}
            max={1}
            ladder={[0, 0.3, 0.6]}
            slider={false}
          />
          <NumberField label="data set" value={seed} onChange={setSeed} min={0} max={999} integer slider={false} />
        </>
      }
      readouts={[
        {
          label: 'A minus B on fresh data (models fitted to all n rows)',
          value: result === undefined ? '—' : fmt(result.trueDifference),
        },
        {
          label: 'tests rejecting at 5%',
          value: view === null ? (stale ? 'running' : '—') : `${view.reject.length} of ${TESTS.length}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
