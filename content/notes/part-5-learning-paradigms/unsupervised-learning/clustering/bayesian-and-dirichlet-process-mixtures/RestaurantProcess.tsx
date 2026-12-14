import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { expectedTableCurve, seating } from '../_shared/bayesian-mixture'

/** Customers seated in the walk-through. */
const CUSTOMERS = 400

/**
 * The Chinese restaurant process, one customer per frame. Left: the occupancy of every table so far, in order of
 * opening. Right: the number of occupied tables against the number of customers, with its expectation.
 */
export function RestaurantProcess() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 2, seed: 1 })
  const tables = useMemo(() => seating(values.alpha, CUSTOMERS, values.seed), [values.alpha, values.seed])
  const expected = useMemo(() => expectedTableCurve(values.alpha, CUSTOMERS), [values.alpha])
  // Occupied tables after each customer.
  const count = useMemo(() => {
    let top = -1
    return tables.map((k) => (top = Math.max(top, k)) + 1)
  }, [tables])

  const pb = usePlayback(CUSTOMERS, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [tables, pause, seek])
  const seated = Math.min(pb.frame, CUSTOMERS - 1) + 1
  const sizes = useMemo(() => {
    const s = new Array<number>(count[seated - 1]).fill(0)
    for (let i = 0; i < seated; i++) s[tables[i]] += 1
    return s
  }, [tables, count, seated])
  const xs = sizes.map((_, k) => k + 1)
  const pNew = values.alpha / (seated + values.alpha)

  const buildTables = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(xs, {
            bins: xs.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: sizes,
            name: 'customers at the table',
            colour: t.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'table, in order of opening', limits: [0.5, Math.max(10, count[CUSTOMERS - 1]) + 0.5] },
          y: { label: 'customers', limits: [0, Math.max(...sizes, 10) * 1.1] },
        },
      ),
    [xs, sizes, count, t],
  )

  const buildGrowth = useCallback(
    (fig: Figure) => {
      const n = Array.from({ length: CUSTOMERS }, (_, i) => i + 1)
      return cartesian(
        [
          lines([
            { name: 'expected tables', x: n, y: expected, colour: t.muted, width: 1.5, dash: 'dashed' },
            {
              name: 'tables in this draw',
              x: n.slice(0, seated),
              y: count.slice(0, seated),
              colour: t.tab1,
              width: 2,
              step: 'end',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'customers $n$', limits: [1, CUSTOMERS] },
          y: {
            label: 'occupied tables',
            limits: [0, Math.max(count[CUSTOMERS - 1], expected[CUSTOMERS - 1]) * 1.15 + 1],
          },
        },
      )
    },
    [expected, count, seated, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="The Chinese restaurant process"
      caption="Customers arrive one at a time. Customer $n + 1$ joins an occupied table with probability proportional to the number already seated there, or opens a new table with probability $\alpha/(n + \alpha)$. Play to seat 400 customers. Left: customers per table (blue bars). Right: the number of occupied tables in this draw (orange). Early tables grow fastest because they are large, and new tables open ever more rarely. The number of tables grows like $\alpha \log(1 + n/\alpha)$, the dashed grey curve. A larger concentration $\alpha$ opens more tables."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="concentration $\alpha$"
              value={values.alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.1}
              max={50}
              step={0.1}
              ladder={[0.5, 1, 2, 5, 20]}
            />
            <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
          </div>
          <Player controller={pb} stamp={(f) => `customer ${Math.min(f, CUSTOMERS - 1) + 1} of ${CUSTOMERS}`} />
        </div>
      }
      readouts={[
        { label: 'customers', value: String(seated) },
        { label: 'tables', value: String(count[seated - 1]) },
        { label: 'expected tables', value: formatNumber(expected[seated - 1]) },
        { label: 'P(next opens a table)', value: formatNumber(pNew) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildTables} />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildGrowth} />
      </div>
    </FigureFrame>
  )
}
