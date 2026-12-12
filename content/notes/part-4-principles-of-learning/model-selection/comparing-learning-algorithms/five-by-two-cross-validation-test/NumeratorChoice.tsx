import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fiveByTwoCvFTest, fiveByTwoCvTTest, kFold, repeated } from 'omai-engine/learn/model-selection'
import { stdtrit } from 'omai-engine/numerics/special'
import { keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { differences, drawPair } from '../_shared/equalLearners'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const LABELS = [1, 2, 3, 4, 5].flatMap((i) => [`${i}.1`, `${i}.2`])
const INDEX = LABELS.map((_, c) => c)

/** The value once it has stopped changing for `ms` milliseconds: heavy work runs once a control is released. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * Dietterich's 5×2cv t statistic for each of the ten fold differences in the numerator, on one simulated data set,
 * beside Alpaydın's combined F, which uses all ten.
 */
export function NumeratorChoice() {
  const tk = useTokens()
  const [n, setN] = useState(200)
  const [handicap, setHandicap] = useState(0.3)
  const [seed, setSeed] = useState(6)
  const latest = useMemo(() => ({ n, handicap, seed }), [n, handicap, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const { dietterich, ts, combined } = useMemo(() => {
    const root = `comparing/five-by-two/${settled.seed}`
    const pair = drawPair(keyFromPath(0, root, 'data'), settled.n, settled.handicap)
    const f = differences(pair, repeated(kFold(2, { shuffle: true }), 5), keyFromPath(0, root, '5x2'))
    const m = [0, 1, 2, 3, 4].map((i) => [f[2 * i], f[2 * i + 1]])
    // Reordering replications and folds puts each difference in Dietterich's numerator in turn.
    const all = LABELS.map((_, c) => {
      const i = Math.floor(c / 2)
      const first = c % 2 === 0 ? m[i] : [m[i][1], m[i][0]]
      return fiveByTwoCvTTest([first, ...m.filter((_, k) => k !== i)].flat())
    })
    return { dietterich: all[0], ts: all, combined: fiveByTwoCvFTest(f) }
  }, [settled])
  const view = useMemo(() => {
    // The two-sided 5% critical value of Student's t with 5 degrees of freedom.
    const critical = item(stdtrit(5, 0.975))
    const t = ts.map((r) => r.statistic)
    const rejects = t.filter((v) => Math.abs(v) >= critical).length
    return { critical, t, rejects }
  }, [ts])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 't with this numerator', x: INDEX, y: view.t, colour: tk.tab0, size: 7, opacity: stale ? 0.4 : 1 },
            { name: "Dietterich's choice", x: [0], y: [view.t[0]], colour: tk.fg, size: 9 },
          ]),
          referenceLines(
            {
              y: [
                { value: view.critical, label: 'reject above' },
                { value: -view.critical, label: 'reject below' },
              ],
            },
            { colour: tk.fg, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          x: {
            label: 'difference in the numerator (replication.fold)',
            limits: [-0.5, LABELS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (LABELS[v] ?? '') : ''),
          },
          y: { label: 't statistic' },
        },
      ),
    [view, stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ten numerators, ten verdicts"
      caption={`One simulated data set of n rows from the circle problem (learner A a depth-4 tree on the inputs, B the same tree on rotated inputs with added noise). Five replications of 2-fold cross-validation give ten differences in accuracy. Dietterich's statistic puts the first of them, 1.1, over a denominator built from all ten; each point puts a different difference in the numerator, which is the same test after relabelling the replications and folds. The dashed lines are the two-sided 5% critical values of t with 5 degrees of freedom, ±${fmt(view.critical)}. The combined F test sums all ten squared differences, so it gives one verdict.`}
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
            ladder={[0, 0.3, 0.5]}
            slider={false}
          />
          <NumberField label="data set" value={seed} onChange={setSeed} min={1} max={999} integer slider={false} />
        </>
      }
      readouts={[
        { label: "Dietterich's t (numerator 1.1)", value: fmt(dietterich.statistic) },
        { label: "Dietterich's p", value: fmt(dietterich.pValue) },
        { label: 'all ten numerators: reject at 5%', value: `${view.rejects} of 10` },
        { label: 'combined F (10, 5)', value: fmt(combined.statistic) },
        { label: 'combined F: p', value: fmt(combined.pValue) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
