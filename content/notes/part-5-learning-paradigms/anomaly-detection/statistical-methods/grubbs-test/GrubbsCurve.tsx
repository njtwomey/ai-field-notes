import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { studentT } from 'omai-engine/dists'
import { generalisedEsd, grubbsTest } from 'omai-engine/stats/tests'
import { item } from 'omai-engine/tensor'
import { zCeiling } from '../_shared/statistical-outliers'

/** The ten clean measurements of the worked example. */
const CLEAN = [9.8, 10.1, 10.0, 9.9, 10.2, 10.0, 9.7, 10.3, 10.1, 9.9]
const X_RANGE: [number, number] = [9, 30]
/** Values of the suspect at which the curve G(v) is drawn. */
const V = Array.from({ length: 241 }, (_, i) => 10.5 + (i * (X_RANGE[1] - 10.5)) / 240)

/**
 * Grubbs' statistic as the suspect value is dragged, against its critical value and the ceiling (n − 1)/√n, with the
 * second outlier of the worked example present or removed.
 */
export function GrubbsCurve() {
  const t = useTokens()
  const { values, set } = useParams({ suspect: 15, other: 14, alpha: 0.05, second: true as boolean })
  const { suspect, other, alpha, second } = values

  const result = useMemo(() => {
    const base = second ? [...CLEAN, other] : CLEAN
    const sample = [...base, suspect]
    const n = sample.length
    const { statistic: g, index, critical } = grubbsTest(sample, { alpha })
    /** The Student t quantile t_{1 − α/(2n), n − 2} the critical value comes from. */
    const tq = item(studentT(n - 2).ppf(1 - alpha / (2 * n)))
    const curve = V.map((v) => grubbsTest([...base, v]).statistic)
    const esd = second ? generalisedEsd(sample, { maxOutliers: 2, alpha }) : null
    /** The first suspect value beyond the second outlier (or the bulk) at which G passes the critical value. */
    const from = second ? other : Math.max(...CLEAN)
    const crossing = V.find((v, i) => v > from && curve[i] > critical) ?? NaN
    return { n, tq, critical, g, extreme: sample[index], curve, esd, crossing }
  }, [suspect, other, alpha, second])

  const buildStrip = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'clean', x: CLEAN, y: CLEAN.map(() => 0), colour: t.muted, size: 7 },
            {
              name: second ? 'suspects' : 'suspect',
              x: second ? [suspect, other] : [suspect],
              y: second ? [0, 0] : [0],
              colour: t.tab3,
              size: 14,
            },
            { name: 'most extreme', x: [result.extreme], y: [0], colour: t.fg, size: 10, symbol: 'diamond' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'measurement', limits: X_RANGE },
          y: { limits: [-1, 1], show: false, splitLine: false },
        },
      ),
    [t, result, suspect, other, second],
  )

  const buildCurve = useCallback(
    (fig: Figure) => {
      const ceiling = zCeiling(result.n)
      return cartesian(
        [
          lines([
            { name: 'G as the suspect moves', x: V, y: result.curve, colour: t.tab0, width: 2.5 },
            {
              name: `critical value at α = ${formatNumber(alpha)}`,
              x: X_RANGE,
              y: [result.critical, result.critical],
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
            },
            {
              name: 'ceiling (n − 1)/√n',
              x: X_RANGE,
              y: [ceiling, ceiling],
              colour: t.muted,
              width: 1.5,
              dash: 'dotted',
            },
          ]),
          points([
            {
              name: 'this sample',
              x: [suspect],
              y: [result.g],
              colour: t.fg,
              size: 12,
              symbol: 'diamond',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'value of the suspect', limits: X_RANGE },
          y: { label: 'G = max |xᵢ − x̄| / s', limits: [0, Math.ceil(ceiling + 0.3)] },
        },
      )
    },
    [t, result, suspect, alpha],
  )

  const handles: [number, number][] = second
    ? [
        [suspect, 0],
        [other, 0],
      ]
    : [[suspect, 0]]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A second outlier holds G below its critical value"
      caption={`Top: ten clean measurements and ${second ? 'two suspects' : 'one suspect'} (amber, draggable); the ink diamond on top of one is the value farthest from the mean, the one Grubbs' test examines. Bottom: $G$ as the first suspect moves along the axis with everything else fixed (blue), the critical value for $n = ${result.n}$ at level $\\alpha$ (orange) and the ceiling $(n - 1)/\\sqrt{n}$ (grey dotted); the ink diamond is this sample. ${second ? `$G$ is smallest where the suspect sits on the second outlier, because the two inflate $s$ together and mask each other. Near the bulk the second outlier stands alone and is rejected; in the tail the suspect is rejected once it passes about ${formatNumber(result.crossing)}.` : `$G$ grows with the suspect and levels off below the ceiling, because the suspect inflates $s$ as it moves; it passes the critical value at about ${formatNumber(result.crossing)}.`}`}
      controls={
        <>
          <NumberField
            label="significance level α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.001}
            max={0.2}
            step={0.001}
            ladder={[0.01, 0.05, 0.1]}
          />
          <Toggle label="second outlier" value={second} onChange={(v) => set({ second: v })} />
        </>
      }
      readouts={[
        { label: 'n', value: String(result.n) },
        { label: 'G', value: formatNumber(result.g) },
        { label: 't quantile', value: formatNumber(result.tq) },
        { label: 'critical value', value: formatNumber(result.critical) },
        { label: 'decision', value: result.g > result.critical ? 'reject H₀: outlier' : 'do not reject H₀' },
        ...(result.esd
          ? [
              {
                label: 'generalised ESD (r = 2): R₁ vs λ₁, R₂ vs λ₂',
                value: `${formatNumber(result.esd.statistics[0])} vs ${formatNumber(result.esd.criticals[0])}, ${formatNumber(result.esd.statistics[1])} vs ${formatNumber(result.esd.criticals[1])}: ${result.esd.outliers.length} outlier${result.esd.outliers.length === 1 ? '' : 's'}`,
              },
            ]
          : []),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 110}
        build={buildStrip}
        overlay={
          <DraggablePoints
            points={handles}
            onChange={(ps) => {
              if (second) set({ suspect: ps[0]?.[0] ?? suspect, other: ps[1]?.[0] ?? other })
              else set({ suspect: ps[0]?.[0] ?? suspect })
            }}
            constrain={chain(alongAxis('y', 0), inBox([10.5, 29.5], [-1, 1]))}
            // Transparent handles over the drawn suspects, so the ink diamond on the most extreme one shows.
            colour="transparent"
            radius={9}
            labels={second ? ['suspect', 'second outlier'] : ['suspect']}
          />
        }
      />
      <ResponsiveChart aspect={720 / 280} build={buildCurve} />
    </FigureFrame>
  )
}
