import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eventTable, logRank, median, stepPath } from './survival'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 60
const T_MAX = 24
/** Control-group hazard per month: median survival log 2 / 0.08 ≈ 8.7 months. */
const BASE_HAZARD = 0.08
const GRID = toFlat(linspace(0, T_MAX, 97))

type Group = { t: number[]; d: number[] }

export function KaplanMeierExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({ censorRate: 0.05, hr: 0.6, showNaive: true as boolean, seed: 3 })

  const groups = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const draw = (hazard: number): Group => {
      const t: number[] = []
      const d: number[] = []
      for (let i = 0; i < N; i++) {
        const event = -Math.log(Math.max(item(r.uniform([])), 1e-12)) / hazard
        // Random dropout (exponential with the chosen rate) and administrative censoring at the end of the study.
        // The uniform is drawn even at rate 0, so moving the slider changes censoring but never the event times.
        const u = Math.max(item(r.uniform([])), 1e-12)
        const dropout = values.censorRate > 0 ? -Math.log(u) / values.censorRate : Infinity
        const c = Math.min(dropout, T_MAX)
        t.push(Math.min(event, c))
        d.push(event <= c ? 1 : 0)
      }
      return { t, d }
    }
    return [draw(BASE_HAZARD), draw(BASE_HAZARD * values.hr)] as const
  }, [values.seed, values.censorRate, values.hr])

  const result = useMemo(() => {
    const km = groups.map((g) => eventTable(g.t, g.d).map((s) => ({ time: s.time, value: s.surv })))
    // "Drop the censored rows": the empirical survival curve of the observed event times alone.
    const naive = groups.map((g) => {
      const ev = g.t.filter((_, i) => g.d[i] === 1).sort((a, b) => a - b)
      return ev.map((time, i) => ({ time, value: 1 - (i + 1) / ev.length }))
    })
    const all = { t: [...groups[0].t, ...groups[1].t], d: [...groups[0].d, ...groups[1].d] }
    const test = logRank(all.t, all.d, [...Array<number>(N).fill(0), ...Array<number>(N).fill(1)])
    const p = test.pValue
    const censored = 1 - all.d.reduce((a, b) => a + b, 0) / (2 * N)
    return { km, naive, test, p, censored }
  }, [groups])

  const build = useCallback(
    (fig: Figure) => {
      const names = ['control', 'treated']
      const slots = [tokens.tab0, tokens.tab1]
      // True survival curves exp(−λt) as thin muted lines, without legend entries.
      const truth = [BASE_HAZARD, BASE_HAZARD * values.hr].map((h) => ({
        x: GRID,
        y: GRID.map((g) => Math.exp(-h * g)),
        colour: tokens.muted,
        width: 1,
      }))
      const curves = [0, 1].flatMap((j) => [
        { name: `Kaplan–Meier, ${names[j]}`, ...stepPath(result.km[j], T_MAX), colour: slots[j] },
        ...(values.showNaive
          ? [
              {
                name: `drop censored, ${names[j]}`,
                ...stepPath(result.naive[j], T_MAX),
                colour: slots[j],
                dash: 'dashed' as const,
              },
            ]
          : []),
      ])
      return cartesian([lines([...curves, ...truth])], {
        figure: fig,
        x: { label: 'months', limits: [0, T_MAX] },
        y: { label: 'S(t)', limits: [0, 1] },
      })
    },
    [result, values.hr, values.showNaive, tokens],
  )

  const fmtMedian = (v: number | null) => (v === null ? `> ${T_MAX}` : formatNumber(v))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kaplan–Meier under censoring"
      caption={
        <>
          Sixty patients per arm with exponential event times; the treated arm's hazard is the control hazard times the
          hazard ratio. Follow-up ends at 24 months, and patients also drop out at random at the chosen rate. Solid
          steps are Kaplan–Meier estimates; the thin grey curves are the true survival functions. The dashed steps drop
          the censored patients and treat the rest as a complete sample. They fall too fast, and the error grows with
          the censoring rate. The log-rank test uses the censored patients while they are at risk.
        </>
      }
      controls={
        <>
          <NumberField
            label="dropout rate per month"
            value={values.censorRate}
            onChange={(v) => set({ censorRate: v })}
            min={0}
            max={0.2}
            step={0.01}
          />
          <NumberField
            label="hazard ratio"
            value={values.hr}
            onChange={(v) => set({ hr: v })}
            min={0.3}
            max={1.5}
            step={0.05}
          />
          <Toggle
            label="show drop-censored estimate"
            value={values.showNaive}
            onChange={(v) => set({ showNaive: v })}
          />
          <SeedInput value={values.seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'censored', value: `${Math.round(result.censored * 100)}%` },
        {
          label: 'KM median, control / treated',
          value: `${fmtMedian(median(result.km[0]))} / ${fmtMedian(median(result.km[1]))}`,
        },
        {
          label: 'true median',
          value: `${formatNumber(Math.LN2 / BASE_HAZARD)} / ${formatNumber(Math.LN2 / (BASE_HAZARD * values.hr))}`,
        },
        { label: 'log-rank χ²', value: formatNumber(result.test.chi2) },
        { label: 'p-value', value: formatNumber(result.p) },
      ]}
    >
      <ResponsiveChart aspect={1.6} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
