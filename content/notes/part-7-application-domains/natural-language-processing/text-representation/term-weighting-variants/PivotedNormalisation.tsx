import { useCallback } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const Z = Array.from({ length: 101 }, (_, i) => i * 4)
const SHORT = 40
const LONG = 320

/** The pivoted normaliser (1 − s)p + sZ against the old normaliser Z: a rotation of the identity line about (p, p). */
export function PivotedNormalisation() {
  const tk = useTokens()
  const { values, set } = useParams({ slope: 0.3, pivot: 120 })
  const { slope: s, pivot: p } = values

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'old normaliser Z', x: Z, y: Z, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'pivoted $(1 - s)p + sZ$', x: Z, y: Z.map((z) => (1 - s) * p + s * z), colour: tk.tab0, width: 2 },
          ]),
          points([{ name: 'pivot $(p, p)$', x: [p], y: [p], colour: tk.fg, symbol: 'diamond', size: 16 }]),
        ],
        {
          figure: fig,
          x: { label: 'old normalisation factor $Z$ (document length)', limits: [0, 400] },
          y: { label: 'normaliser', limits: [0, 400] },
        },
      ),
    [s, p, tk],
  )

  // A document's score is proportional to 1/normaliser, so the change in its score is Z / Z'.
  const boost = (z: number) => z / ((1 - s) * p + s * z)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pivoted length normalisation"
      caption="The dashed line is the old normalisation factor $Z$ (cosine length or number of distinct terms). The pivoted factor is a line through the pivot $(p, p)$ (diamond) with slope $s$. Documents longer than the pivot get a smaller divisor, so their scores rise; shorter documents get a larger one. Drag the vertical line to move the pivot."
      controls={
        <>
          <NumberField label="slope $s$" value={s} onChange={(v) => set({ slope: v })} min={0.05} max={1} step={0.05} />
          <NumberField
            label="pivot $p$"
            value={p}
            onChange={(v) => set({ pivot: v })}
            min={20}
            max={380}
            step={1}
            integer
            format={(v) => v.toFixed(0)}
          />
        </>
      }
      readouts={[
        { label: `score change, Z = ${SHORT}`, value: `× ${formatNumber(boost(SHORT))}` },
        { label: `score change, Z = ${LONG}`, value: `× ${formatNumber(boost(LONG))}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab1}
            axis="x"
            value={p}
            onChange={(v) => set({ pivot: v })}
            min={20}
            max={380}
            step={1}
            label="pivot"
          />
        }
      />
    </FigureFrame>
  )
}
