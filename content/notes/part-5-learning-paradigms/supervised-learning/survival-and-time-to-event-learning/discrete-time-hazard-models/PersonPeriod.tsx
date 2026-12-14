import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  coxData,
  coxPh,
  discreteHazard,
  type HazardLink,
  hazardAndSurvival,
  kaplanMeier,
  personPeriod,
} from 'omai-engine/survival'
import { simulateCohort } from '../_shared/cohorts'

/** The four subjects of the worked example: follow-up time, event flag and treatment group. */
const EXAMPLE = [
  { name: 'A', time: 2.5, event: 1, group: 1 },
  { name: 'B', time: 1.2, event: 0, group: 0 },
  { name: 'C', time: 3.7, event: 1, group: 0 },
  { name: 'D', time: 3.6, event: 0, group: 1 },
]
const LINKS = [
  { value: 'logit' as HazardLink, label: 'logit' },
  { value: 'cloglog' as HazardLink, label: 'complementary log-log' },
]
const HORIZON = 12

/** Right-continuous steps through (0, 1) and the given (time, value) points, ending at `end`. */
function steps(time: readonly number[], value: readonly number[], end: number) {
  const x: number[] = [0]
  const y: number[] = [1]
  let last = 1
  time.forEach((t, k) => {
    if (t > end) return
    x.push(t, t)
    y.push(last, value[k] ?? last)
    last = value[k] ?? last
  })
  x.push(end)
  y.push(last)
  return { x, y }
}

/**
 * The person-period expansion of four subjects at a chosen interval width, and the survival of each treatment group
 * from a discrete-time hazard model fitted to the expanded rows of a simulated cohort, against Kaplan–Meier.
 */
export function PersonPeriod() {
  const t = useTokens()
  const { values, set } = useParams({ width: 1, link: 'logit' as HazardLink, n: 400, seed: 1 })
  const breaks = useMemo(
    () => Array.from({ length: Math.floor(HORIZON / values.width) + 1 }, (_, k) => k * values.width),
    [values.width],
  )
  const table = useMemo(
    () =>
      personPeriod(
        EXAMPLE.map((s) => s.time),
        EXAMPLE.map((s) => s.event),
        EXAMPLE.map((s) => [s.group]),
        breaks,
      ),
    [breaks],
  )
  const cohort = useMemo(() => {
    const c = simulateCohort({ n: values.n, scenario: 'proportional', censoringRate: 0.05, seed: values.seed })
    // The treatment group is x1 > 0; its true log hazard ratio is about 1.0 times the gap in x1 means (1.0).
    const group = c.x.map((r) => ((r[0] ?? 0) > 0 ? 1 : 0))
    const km = [0, 1].map((g) => {
      const idx = group.map((v, i) => (v === g ? i : -1)).filter((i) => i >= 0)
      return kaplanMeier(
        idx.map((i) => c.time[i] ?? 0),
        idx.map((i) => c.event[i] ?? 0),
      )
    })
    const cox = coxPh(
      coxData(
        c.time,
        c.event,
        group.map((g) => [g]),
      ),
    )
    return { ...c, group, km, coxBeta: cox.beta[0] ?? 0 }
  }, [values.n, values.seed])
  const fitted = useMemo(() => {
    const rows = personPeriod(
      cohort.time,
      cohort.event,
      cohort.group.map((g) => [g]),
      breaks,
    )
    const fit = discreteHazard(rows, { link: values.link, intervals: breaks.length - 1 })
    return { rows: rows.length, fit, curves: [0, 1].map((g) => hazardAndSurvival(fit, [g])) }
  }, [cohort, breaks, values.link])

  const build = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1]
      const ends = breaks.slice(1)
      return cartesian(
        [
          lines([
            ...cohort.km.map((km, g) => ({
              name: 'Kaplan–Meier',
              ...steps(km.time, km.survival, HORIZON),
              colour: colours[g],
              width: 1,
              dash: 'dashed' as const,
            })),
            ...fitted.curves.map((c, g) => ({
              name: g === 1 ? 'model, treated' : 'model, control',
              ...steps(ends, c.survival, HORIZON),
              colour: colours[g],
              width: 2.5,
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time $t$ (years)', limits: [0, HORIZON] },
          y: { label: 'survival $S(t)$', limits: [0, 1] },
        },
      )
    },
    [cohort, fitted, breaks, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Person-period rows and a discrete-time hazard model"
      caption={`Top: the four subjects of the worked example (A and D treated) expanded into one row per interval of width ${formatNumber(values.width)} that each enters; the target $y$ is 1 only in the interval of an observed event, and a censored subject keeps the row of the interval it is censored in. Bottom: ${values.n} simulated subjects (Weibull shape 1.5, treatment group $x_1 > 0$, exponential censoring) expanded the same way and fitted with one ${values.link === 'logit' ? 'logit' : 'complementary log-log'} hazard per interval plus a treatment coefficient; the steps are the fitted survival per group (blue control, orange treated), the dashed curves Kaplan–Meier. Widen the intervals to see the logit coefficient drift away from the Cox log hazard ratio while the complementary log-log coefficient stays near it.`}
      controls={
        <>
          <NumberField
            label="interval width (years)"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={0.5}
            max={4}
            step={0.25}
            ladder={[0.5, 1, 2, 3]}
          />
          <Choice label="link" value={values.link} options={LINKS} onChange={(v) => set({ link: v })} width="auto" />
          <NumberField
            label="subjects"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={1000}
            integer
            ladder={[200, 400, 800]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'person-period rows (cohort)', value: String(fitted.rows) },
        {
          label: `treatment coefficient (${values.link})`,
          value: formatNumber(fitted.fit.beta[0] ?? 0, { digits: 3 }),
        },
        { label: 'Cox log hazard ratio', value: formatNumber(cohort.coxBeta, { digits: 3 }) },
      ]}
    >
      {/* The chart has its own row: beside the table it was drawn as a thumbnail. */}
      <div className="flex flex-col gap-4">
        <div className="h-[240px] min-w-0 overflow-auto rounded border text-sm">
          <table className="w-full text-left tabular-nums">
            <thead className="sticky top-0 bg-background">
              <tr>
                <th className="px-2 py-1">subject</th>
                <th className="px-2 py-1">interval</th>
                <th className="px-2 py-1">treated</th>
                <th className="px-2 py-1">y</th>
              </tr>
            </thead>
            <tbody>
              {table.map((row) => {
                const lo = breaks[row.interval] ?? 0
                const hi = breaks[row.interval + 1] ?? lo
                return (
                  <tr key={`${row.subject}-${row.interval}`} className={row.y === 1 ? 'font-semibold' : ''}>
                    <td className="px-2 py-0.5">{EXAMPLE[row.subject]?.name}</td>
                    <td className="px-2 py-0.5">
                      [{formatNumber(lo)}, {formatNumber(hi)})
                    </td>
                    <td className="px-2 py-0.5">{row.x[0]}</td>
                    <td className="px-2 py-0.5">{row.y}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1.3} build={build} />
      </div>
    </FigureFrame>
  )
}
