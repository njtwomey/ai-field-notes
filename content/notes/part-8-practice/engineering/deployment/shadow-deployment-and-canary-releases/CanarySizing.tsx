import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../../_shared/figure-helpers'
import { ndtri } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const FRACTIONS = Array.from(toFlat(linspace(0.005, 0.5, 100)))
// Two-sided 5% test with 80% power.
const Z = item(ndtri(0.975)) + item(ndtri(0.8))

/** Smallest absolute increase in error rate detectable when a fraction f of N requests goes to the canary. */
const mde = (p: number, n: number, f: number) => Z * Math.sqrt((p * (1 - p)) / (n * f * (1 - f)))

export function CanarySizing() {
  const t = useTokens()
  const { values, set } = useParams({ base: 1, thousands: 1000, frac: 0.05 })
  const p = values.base / 100
  const n = values.thousands * 1000

  const curve = useMemo(() => FRACTIONS.map((f) => 100 * mde(p, n, f)), [p, n])
  const d = mde(p, n, values.frac)
  const yRange = useHeldRange(zeroRange(curve))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines([{ name: 'detectable increase (percentage points)', x: FRACTIONS, y: curve, colour: t.tab0 }])],
        {
          figure: fig,
          x: { label: 'canary share $f$', limits: [0, 0.5] },
          y: { label: 'detectable increase (pp)', limits: yRange },
        },
      ),
    [curve, t, yRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How large a canary must be"
      purpose="Change the baseline error rate, the traffic and the canary share to see the smallest increase in error rate a canary detects."
      controls={
        <>
          <NumberField
            label="baseline error rate (%)"
            value={values.base}
            onChange={(v) => set({ base: v })}
            min={0.1}
            max={10}
            step={0.1}
          />
          <NumberField
            label="requests in window (thousands)"
            value={values.thousands}
            onChange={(v) => set({ thousands: v })}
            min={10}
            max={5000}
            step={10}
            integer
          />
          <NumberField
            label="canary share $f$"
            value={values.frac}
            onChange={(v) => set({ frac: v })}
            min={0.005}
            max={0.5}
            step={0.005}
          />
        </>
      }
      readouts={[
        { label: 'detectable increase', value: `${formatNumber(100 * d)} pp` },
        { label: 'canary error rate detectable', value: `${formatNumber(100 * (p + d))}%` },
        { label: 'requests on the canary', value: formatNumber(values.frac * n) },
      ]}
      caption="The smallest increase in error rate that a two-sided 5% test detects with 80% power, when a fraction $f$ of the requests in the evaluation window goes to the canary and the rest to the control. Precision improves quickly up to a few per cent of traffic and slowly after that, while the number of requests exposed to a bad release grows in proportion to $f$. Drag the vertical line to change $f$."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.6}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={values.frac}
            onChange={(v) => set({ frac: v })}
            min={0.005}
            max={0.5}
            step={0.005}
            label="canary share"
          />
        }
      />
    </FigureFrame>
  )
}
