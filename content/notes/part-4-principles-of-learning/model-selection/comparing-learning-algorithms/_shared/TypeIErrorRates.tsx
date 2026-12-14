import { useCallback, useMemo, useState } from 'react'
import { cartesian, columns, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useTokens, type JobStage } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { proportionConfint } from 'omai-engine/stats/tests'
import { contentStage } from '@/workers/stage'
import { TESTS, TYPE_I_TESTS, type TypeIReplicate, type TypeITest } from './equalLearners'
import type { ReplicatesInput } from './type-i-replicates.stage'

const ALPHA = 0.05
const ROOT = 'comparing/type-i'
/** The study runs in this many blocks of data sets, one stage-worker run each, so the bars fill in as it goes. */
const BLOCKS = 8
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const position = (key: TypeITest) => TESTS.findIndex((t) => t.key === key)
const NO_ROWS: TypeIReplicate[] = []
const BAR = 0.3

type Props = {
  /** The tests drawn in the emphasis colour; the others are muted. */
  highlight?: readonly TypeITest[]
  /** Add a second panel: the rejection rate of the naive and corrected tests against the number of repeats. */
  byRepeats?: boolean
}

/** Each test's rejection rate over the data sets run so far, and the naive and corrected rates by repeats. */
function summarise(rows: readonly TypeIReplicate[], repeats: number) {
  const count = rows.length
  const rejections = Object.fromEntries(
    TYPE_I_TESTS.map((t) => [t, rows.filter((r) => r.p[t] <= ALPHA).length]),
  ) as Record<TypeITest, number>
  const rs = Array.from({ length: repeats }, (_, i) => i + 1)
  const share = (of: (r: TypeIReplicate) => number) => rows.filter((r) => of(r) <= ALPHA).length / count
  return {
    count,
    rejections,
    rs,
    naive: rs.map((r) => share((row) => row.naiveByRepeats[r - 1])),
    corrected: rs.map((r) => share((row) => row.correctedByRepeats[r - 1])),
    trueDifference: rows.reduce((a, r) => a + r.trueDifference, 0) / count,
  }
}

/**
 * How often six tests reject the null hypothesis at the 5% level when comparing two learners on simulated data sets
 * (`typeIErrorReplicate`, run in the stage worker a block of data sets at a time). With no handicap the learners are
 * equally good, so every rejection is a false positive.
 */
export function TypeIErrorRates({ highlight = [], byRepeats = false }: Props) {
  const t = useTokens()
  const [n, setN] = useState(100)
  const [repeats, setRepeats] = useState(10)
  const [handicap, setHandicap] = useState(0)
  const [replicates, setReplicates] = useState(40)
  // The data sets done so far, of the study they were run for.
  const [shown, setShown] = useState<{ repeats: number; rows: TypeIReplicate[] }>({ repeats, rows: NO_ROWS })
  const stages = useMemo(() => {
    const size = Math.ceil(replicates / BLOCKS)
    const blocks: [number, number][] = []
    for (let from = 0; from < replicates; from += size) blocks.push([from, Math.min(replicates, from + size)])
    return blocks.map(([from, to]): JobStage => {
      const block = contentStage<TypeIReplicate[] | undefined, TypeIReplicate[]>({
        name: 'simulating',
        module: 'comparing-learning-algorithms/_shared/type-i-replicates',
        fn: 'replicates',
        weight: to - from,
        input: (prev): ReplicatesInput => ({ root: ROOT, n, repeats, handicap, from, to, done: prev ?? [] }),
      })
      return {
        name: block.name,
        weight: to - from,
        run: async (prev: TypeIReplicate[] | undefined, ctx) => {
          const rows = await block.run(prev, ctx)
          if (!ctx.cancelled()) setShown({ repeats, rows })
          return rows
        },
      }
    })
  }, [n, repeats, handicap, replicates])
  const job = useJob<TypeIReplicate[]>({ stages, inputs: [stages] })
  const running = job.phase === 'running'
  const study = useMemo(() => (shown.rows.length === 0 ? null : summarise(shown.rows, shown.repeats)), [shown])
  const tests = useMemo(
    () =>
      study === null
        ? []
        : TESTS.map((test) => {
            // The 95% Wilson interval of the rejection rate.
            const k = study.rejections[test.key]
            const [lower, upper] = proportionConfint(k, study.count).interval ?? [NaN, NaN]
            return { ...test, rate: k / study.count, lower, upper }
          }),
    [study],
  )
  const emphasised = useCallback((key: TypeITest) => highlight.length === 0 || highlight.includes(key), [highlight])
  const on = tests.filter((test) => emphasised(test.key))
  const buildTests = useCallback(
    (fig: Figure) => {
      const off = tests.filter((test) => !emphasised(test.key))
      const bars = (set: typeof tests, name: string, colour: string, opacity: number) =>
        set.length === 0
          ? []
          : [
              columns([
                {
                  x: set.map((test) => position(test.key)),
                  height: set.map((test) => test.rate),
                  width: 2 * BAR,
                  name,
                  colour,
                  opacity,
                },
              ]),
            ]
      return cartesian(
        [
          ...bars(on, 'rejection rate', t.tab0, running ? 0.4 : 0.85),
          ...bars(off, 'other tests', t.muted, 0.6),
          ...(tests.length === 0
            ? []
            : [
                lines([
                  {
                    name: '95% interval (Wilson)',
                    x: tests.flatMap((test) => [position(test.key), position(test.key), NaN]),
                    y: tests.flatMap((test) => [test.lower, test.upper, NaN]),
                    colour: t.muted,
                    width: 2,
                  },
                ]),
              ]),
          referenceLines({ y: [{ value: ALPHA, label: 'nominal 5%' }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: {
            limits: [-0.5, TESTS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (TESTS[v]?.axis ?? '') : ''),
          },
          y: { label: 'rejection rate at α = 0.05', limits: [0, 1] },
        },
      )
    },
    [tests, on, emphasised, running, t],
  )
  const buildRepeats = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(study === null
            ? []
            : [
                lines([
                  {
                    name: 'paired t (naive)',
                    x: study.rs,
                    y: study.naive,
                    colour: t.tab1,
                    markers: true,
                    opacity: running ? 0.4 : 1,
                  },
                  {
                    name: 'corrected resampled t',
                    x: study.rs,
                    y: study.corrected,
                    colour: t.tab0,
                    markers: true,
                    opacity: running ? 0.4 : 1,
                  },
                ]),
              ]),
          referenceLines({ y: [{ value: ALPHA, label: 'nominal 5%' }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: 'repeats r of 10-fold CV (J = 10r splits)', limits: [1, 10], ticks: { interval: 1 } },
          y: { label: 'rejection rate at α = 0.05', limits: [0, 1] },
        },
      ),
    [study, running, t],
  )
  const progress =
    study === null ? (running ? 'running' : '—') : `${study.count} of ${replicates}${running ? ', running' : ''}`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="False positives when comparing two learners"
      caption={`Each simulated data set has $n$ rows of two standard-normal inputs, labelled 1 when the radius plus noise exceeds its median, so the class boundary is a circle. Learner A is a depth-4 decision tree on the inputs; learner B is the same tree on the inputs rotated by 45°. A circle looks the same after rotation, so the two learners have equal expected accuracy and every rejection is a false positive. The tests are McNemar's test on a random hold-out third; the paired t-test on one 10-fold cross-validation and on $r$ repeats of it ($r \\times 10$-fold); the corrected resampled t-test on the $r$ repeats; and Dietterich's 5×2cv t-test and Alpaydın's combined F test. Each bar is the share of data sets on which a test rejects at the 5% level (blue; grey for the other tests when a note highlights some), with a 95% Wilson interval for that share (grey line); a valid test sits at or below the ink dashed line. The simulation runs in the background and the bars fill in a few data sets at a time. ${byRepeats ? 'The second panel repeats 10-fold cross-validation $r$ times and tests the $J = 10r$ differences: the naive paired t-test (orange) rejects more often the more splits it is given, while the corrected test (blue) stays put. ' : ''}Adding noise to B's inputs makes B worse, so the bars then measure power.`}
      controls={
        <>
          <NumberField
            label="rows per data set n"
            value={n}
            onChange={setN}
            min={40}
            max={400}
            integer
            ladder={[60, 100, 200, 300]}
          />
          <NumberField
            label="repeats r of 10-fold CV"
            value={repeats}
            onChange={setRepeats}
            min={1}
            max={10}
            integer
            ladder={[1, 5, 10]}
          />
          <NumberField
            label="noise on B's inputs"
            value={handicap}
            onChange={setHandicap}
            min={0}
            max={1}
            ladder={[0, 0.3, 0.6]}
          />
          <NumberField
            label="simulated data sets"
            value={replicates}
            onChange={setReplicates}
            min={20}
            max={1000}
            integer
            ladder={[40, 100, 300]}
          />
        </>
      }
      readouts={[
        { label: 'simulated data sets done', value: progress },
        {
          label: 'expected accuracy, A minus B (average over data sets, on fresh data)',
          value: study === null ? '—' : fmt(study.trueDifference),
        },
        ...on.map((test) => ({ label: `rejection rate, ${test.label}`, value: fmt(test.rate) })),
      ]}
    >
      {byRepeats ? (
        // Stacked at full width: side by side, the six two-line test names did not fit under a half-width chart and
        // the axis hid two of them.
        <div className="flex flex-col gap-4">
          <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildTests} />
          <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildRepeats} />
        </div>
      ) : (
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildTests} />
      )}
    </FigureFrame>
  )
}
