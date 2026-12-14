import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cumulativeIncidence } from 'omai-engine/survival'
import { naiveIncidence, simulateCompeting, trueIncidence } from '../_shared/competing'

const FOLLOW_UP = 10
const RATE_1 = 0.1
const GRID = Array.from({ length: 101 }, (_, k) => (FOLLOW_UP * k) / 100)

/** Right-continuous steps from (0, 0) through (time, value) points, ending at `end`. */
function steps(time: readonly number[], value: readonly number[], end: number) {
  const x: number[] = [0]
  const y: number[] = [0]
  let last = 0
  time.forEach((t, k) => {
    x.push(t, t)
    y.push(last, value[k] ?? last)
    last = value[k] ?? last
  })
  x.push(end)
  y.push(last)
  return { x, y }
}

/** The value of a step function at a time. */
const at = (time: readonly number[], value: readonly number[], t: number) => {
  let v = 0
  time.forEach((s, k) => {
    if (s <= t) v = value[k] ?? v
  })
  return v
}

/**
 * Cumulative incidence of cause 1 by the Aalen–Johansen estimator against one minus Kaplan–Meier with cause 2
 * treated as censoring, as the rate of the competing cause rises.
 */
export function CumulativeIncidence() {
  const t = useTokens()
  const { values, set } = useParams({ rate2: 0.2, censoringRate: 0.03, n: 500, seed: 1 })
  const r = useMemo(() => {
    const sample = simulateCompeting(values.n, RATE_1, values.rate2, values.censoringRate, FOLLOW_UP, values.seed)
    const aj = cumulativeIncidence(sample.time, sample.cause, { causes: 2 })
    const naive = naiveIncidence(sample, 1)
    const counts = [0, 1, 2].map((c) => sample.cause.filter((v) => v === c).length)
    return { aj, naive, counts }
  }, [values.n, values.rate2, values.censoringRate, values.seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'cause 1: one minus Kaplan–Meier (cause 2 censored)',
              ...steps(r.naive.time, r.naive.incidence, FOLLOW_UP),
              colour: t.tab7,
              width: 2,
            },
            {
              name: 'cause 1: Aalen–Johansen incidence',
              ...steps(r.aj.time, r.aj.incidence[0] ?? [], FOLLOW_UP),
              colour: t.tab0,
              width: 2.5,
            },
            {
              name: 'cause 2: Aalen–Johansen incidence',
              ...steps(r.aj.time, r.aj.incidence[1] ?? [], FOLLOW_UP),
              colour: t.tab1,
              width: 2.5,
            },
            {
              name: 'true incidence of cause 1',
              x: GRID,
              y: GRID.map((s) => trueIncidence(RATE_1, values.rate2, s)),
              colour: t.fg,
              dash: 'dotted',
              width: 1.5,
            },
            {
              name: 'cause 1 with no competing cause',
              x: GRID,
              y: GRID.map((s) => 1 - Math.exp(-RATE_1 * s)),
              colour: t.muted,
              dash: 'dashed',
              width: 1.5,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time $t$ (years)', limits: [0, FOLLOW_UP] },
          y: { label: 'probability of the event by $t$', limits: [0, 1] },
        },
      ),
    [r, values.rate2, t],
  )

  const horizon = 5
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cumulative incidence against one minus Kaplan–Meier"
      caption={`${values.n} simulated subjects with independent exponential latent times for cause 1 (rate ${RATE_1} per year) and cause 2 (rate ${formatNumber(values.rate2)} per year), exponential censoring at rate ${formatNumber(values.censoringRate)} and follow-up to ${FOLLOW_UP} years. The Aalen–Johansen curves (blue and orange) estimate the probability that each cause has happened by time $t$, and the dotted ink curve is the true incidence of cause 1; together with all-cause survival they add to one. One minus Kaplan–Meier with cause 2 treated as censoring (red) instead estimates the dashed grey curve, the probability of cause 1 in a world where cause 2 never happens, and overstates cause 1 more as cause 2 grows. With no competing cause the two estimates agree.`}
      controls={
        <>
          <NumberField
            label="cause-2 rate (per year)"
            value={values.rate2}
            onChange={(v) => set({ rate2: v })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0, 0.1, 0.3, 0.6]}
          />
          <NumberField
            label="censoring rate"
            value={values.censoringRate}
            onChange={(v) => set({ censoringRate: v })}
            min={0}
            max={0.5}
            step={0.01}
            ladder={[0, 0.03, 0.1]}
          />
          <NumberField
            label="subjects"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={3000}
            integer
            ladder={[200, 500, 2000]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'censored / cause 1 / cause 2', value: r.counts.join(' / ') },
        {
          label: `cause 1 by ${horizon} years: Aalen–Johansen / naive / true`,
          value: `${formatNumber(at(r.aj.time, r.aj.incidence[0] ?? [], horizon), { digits: 3 })} / ${formatNumber(at(r.naive.time, r.naive.incidence, horizon), { digits: 3 })} / ${formatNumber(trueIncidence(RATE_1, values.rate2, horizon), { digits: 3 })}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
