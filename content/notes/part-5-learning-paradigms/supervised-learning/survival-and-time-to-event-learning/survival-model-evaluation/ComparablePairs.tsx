import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { concordanceIndex, unoConcordance } from 'omai-engine/survival'
import { comparablePairs } from '../_shared/metrics'

type Vec2 = [number, number]

/** The six subjects of the worked example: event flags and risk scores are fixed, follow-up times can be dragged. */
const EVENT = [1, 0, 1, 1, 0, 1]
const RISK = [1.2, 1.5, 1.8, 0.4, 0.9, 0.2]
const START: Vec2[] = [
  [1, 1],
  [2, 2],
  [3, 3],
  [4, 4],
  [5, 5],
  [6, 6],
]
const T_LIMITS: [number, number] = [0, 7.5]

/** Six subjects on a timeline with Harrell's comparable pairs drawn between them, concordant or discordant. */
export function ComparablePairs() {
  const t = useTokens()
  const [ends, setEnds] = useState<Vec2[]>(START)
  const time = useMemo(() => ends.map((p) => Math.round(p[0] * 10) / 10), [ends])
  const r = useMemo(() => {
    const pairs = comparablePairs(time, EVENT)
    const c = concordanceIndex(time, EVENT, RISK)
    return { pairs, c, uno: unoConcordance(time, EVENT, RISK).concordance }
  }, [time])

  const build = useCallback(
    (fig: Figure) => {
      const good = r.pairs.filter(([i, j]) => (RISK[i] ?? 0) > (RISK[j] ?? 0))
      const bad = r.pairs.filter(([i, j]) => (RISK[i] ?? 0) <= (RISK[j] ?? 0))
      // Each pair is a vertical segment at the earlier subject's event time, from its row to the later subject's row.
      const segment = (pairs: [number, number][], name: string, colour: string) =>
        pairs.map(([i, j], k) => ({
          name: k === 0 ? name : undefined,
          x: [time[i] ?? 0, time[i] ?? 0],
          y: [i + 1, j + 1],
          colour,
          width: 1.5,
        }))
      const events = time.map((v, i) => ({ v, i })).filter(({ i }) => EVENT[i] === 1)
      const censored = time.map((v, i) => ({ v, i })).filter(({ i }) => EVENT[i] !== 1)
      return cartesian(
        [
          lines([
            ...time.map((v, i) => ({
              name: i === 0 ? 'follow-up' : undefined,
              x: [0, v],
              y: [i + 1, i + 1],
              colour: t.muted,
              width: 3,
            })),
            ...segment(good, 'concordant pair', t.tab2),
            ...segment(bad, 'discordant pair', t.tab7),
          ]),
          points([
            {
              name: 'event',
              x: events.map((e) => e.v),
              y: events.map((e) => e.i + 1),
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
            {
              name: 'censored',
              x: censored.map((e) => e.v),
              y: censored.map((e) => e.i + 1),
              colour: t.fg,
              symbol: 'cross',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'follow-up time', limits: T_LIMITS },
          // The subjects and their risks are the tick labels (drawn as a label layer, they printed over the axis's
          // own numbers and under its title).
          y: {
            label: 'subject',
            limits: [0.3, 6.7],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) && v >= 1 && v <= RISK.length ? `${v}: r = ${RISK[v - 1]}` : ''),
          },
        },
      )
    },
    [r, time, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Comparable pairs for Harrell's C"
      caption="Six subjects with fixed risk scores $r$: diamonds are events, crosses are censored follow-up. A pair is comparable when the subject with the shorter time had an event; each comparable pair is drawn at that event time, green when the earlier failure has the higher risk and red otherwise. Drag the end of any follow-up line along its row: moving a censored time below an event removes pairs, and moving an event past another subject reverses which of the two must fail first."
      readouts={[
        { label: 'comparable pairs', value: String(r.c.comparable) },
        { label: 'concordant / discordant / tied', value: `${r.c.concordant} / ${r.c.discordant} / ${r.c.tied}` },
        { label: "Harrell's C", value: formatNumber(r.c.concordance, { digits: 3 }) },
        { label: "Uno's C (no truncation)", value: formatNumber(r.uno, { digits: 3 }) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggablePoints
            points={ends}
            constrainEach={(i) => inBox([0.2, 7], [i + 1, i + 1])}
            onChange={(pts) => setEnds(pts.map((p) => [p[0], p[1]] as Vec2))}
            // Transparent and wider than the markers: the event diamonds and censoring crosses show through.
            colour="transparent"
            radius={9}
            labels={ends.map((_, i) => `end of follow-up of subject ${i + 1}`)}
          />
        }
      />
    </FigureFrame>
  )
}
