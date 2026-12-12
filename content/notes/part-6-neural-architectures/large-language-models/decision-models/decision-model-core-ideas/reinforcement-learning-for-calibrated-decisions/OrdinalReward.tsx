import { useCallback, useMemo } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { brierScoreLoss, logLoss } from 'omai-engine/metrics'
import { barBins } from '../../../../_shared/axis-helpers'

const L = 5
const LEVELS = [1, 2, 3, 4, 5]

/** The model puts probability c on level a and spreads the rest evenly over the other levels. */
function prediction(a: number, c: number): number[] {
  return LEVELS.map((l) => (l === a ? c : (1 - c) / (L - 1)))
}

/** Penalties (lower is better) for a prediction q when the true level is y. */
function penalties(q: number[], y: number) {
  const log = logLoss([y], [q], { labels: LEVELS }).estimate.value
  const brier = brierScoreLoss([y], [q], { labels: LEVELS }).estimate.value
  // The ranked probability score: the Brier score of each cumulative question "is the rating at most l?".
  let F = 0
  let rps = 0
  for (let l = 1; l < L; l++) {
    F += q[l - 1]
    rps += (F - (y <= l ? 1 : 0)) ** 2
  }
  return { log, brier, rps }
}

export function OrdinalReward() {
  const t = useTokens()
  const { values: state, set } = useParams({ y: 2, a: 4, c: 0.7 })
  const { y, a, c } = state
  const q = useMemo(() => prediction(a, c), [a, c])
  const now = penalties(q, y)

  // Each penalty for every level the model could favour, relative to its worst case, so the shapes can be compared.
  const sweep = useMemo(() => {
    const rows = LEVELS.map((l) => penalties(prediction(l, c), y))
    const rel = (k: 'log' | 'brier' | 'rps') => {
      const m = Math.max(...rows.map((r) => r[k]))
      return rows.map((r) => r[k] / m)
    }
    return { log: rel('log'), brier: rel('brier'), rps: rel('rps') }
  }, [c, y])

  const buildPrediction = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(LEVELS, { ...barBins(LEVELS, q, 0.4), name: 'prediction', colour: t.tab0, opacity: 1 }),
          points([{ name: 'true rating', x: [y], y: [q[y - 1]], colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'rating', limits: [0.5, 5.5], ticks: { interval: 1 } },
          y: { label: 'predicted probability', limits: [0, 1] },
        },
      ),
    [q, y, t],
  )
  const buildSweep = useCallback(
    (fig: Figure) => {
      const left = LEVELS.map((l) => l - 0.27)
      const right = LEVELS.map((l) => l + 0.27)
      return cartesian(
        [
          histogram(left, { ...barBins(left, sweep.log, 0.125), name: 'log loss', colour: t.tab1, opacity: 1 }),
          histogram(LEVELS, { ...barBins(LEVELS, sweep.brier, 0.125), name: 'Brier', colour: t.tab2, opacity: 1 }),
          histogram(right, {
            ...barBins(right, sweep.rps, 0.125),
            name: 'ranked probability score',
            colour: t.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: { label: 'level the model favours', limits: [0.5, 5.5], ticks: { interval: 1 } },
          y: { label: 'penalty, relative to the worst level', limits: [0, 1.05] },
        },
      )
    },
    [sweep, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Order-blind and order-aware rewards on a rating scale"
      controls={
        <>
          <NumberField
            label="true rating y"
            value={y}
            onChange={(v) => set({ y: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <NumberField
            label="probability on that level"
            value={c}
            onChange={(v) => set({ c: v })}
            min={0.21}
            max={0.99}
            step={0.01}
            ladder={[0.5, 0.7, 0.9]}
            slider={false}
          />
        </>
      }
      caption="Left: a prediction on a 1 to 5 scale that favours one level (drag it) and spreads the rest evenly; the dot marks the true rating. Right: each penalty for every level the model could favour, scaled to its worst case. Log loss and the Brier score charge every wrong level the same, so a near miss earns no credit. The ranked probability score, the sum of Brier scores over the four questions 'is the rating above ℓ?', grows with the distance from the truth."
      readouts={[
        { label: 'log loss', value: formatNumber(now.log) },
        { label: 'Brier', value: formatNumber(now.brier) },
        { label: 'ranked probability score', value: formatNumber(now.rps) },
        { label: 'expected level', value: formatNumber(q.reduce((s, p, i) => s + p * (i + 1), 0)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={360 / 260}
          narrowAspect={1.3}
          build={buildPrediction}
          overlay={
            <DraggableLine
              axis="x"
              value={a}
              onChange={(v) => set({ a: v })}
              min={1}
              max={5}
              step={1}
              label="favoured level"
            />
          }
        />
        <ResponsiveChart aspect={360 / 260} narrowAspect={1.3} build={buildSweep} />
      </div>
    </FigureFrame>
  )
}
