import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { scoreMatrix, type Scheme } from '../_shared/position-scores'

const M1 = 256
const MAX_R = 128
const DISTANCES = Array.from({ length: MAX_R + 1 }, (_, r) => r)
const GRID = 32
const POSITIONS = Array.from({ length: GRID }, (_, i) => i)

const SCHEMES: { value: Scheme; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'sinusoid', label: 'sinusoid' },
  { value: 'shaw', label: 'Shaw' },
  { value: 't5', label: 'T5' },
  { value: 'rope', label: 'RoPE' },
  { value: 'xpos', label: 'xPos' },
  { value: 'alibi', label: 'ALiBi' },
]
const CAUSAL: Record<Scheme, boolean> = {
  none: false,
  sinusoid: false,
  shaw: false,
  t5: false,
  rope: false,
  xpos: true,
  alibi: true,
}

/** Score against a fixed key under several schemes: pick one, move the query, and see whether only the offset matters. */
export function PositionExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ scheme: 'rope' as Scheme, m2: 1500, head: 3 })
  const { scheme, m2 } = values
  const slope = 2 ** -values.head
  const causal = CAUSAL[scheme]

  const r = useMemo(() => {
    const a = scoreMatrix(
      scheme,
      [M1],
      DISTANCES.map((d) => M1 - d),
      slope,
    )[0]
    const b = scoreMatrix(
      scheme,
      [m2],
      DISTANCES.map((d) => m2 - d),
      slope,
    )[0]
    const gap = Math.max(...a.map((v, i) => Math.abs(v - b[i])))
    const grid = scoreMatrix(scheme, POSITIONS, POSITIONS, slope).map((row, i) =>
      row.map((v, j) => (causal && j > i ? NaN : v)),
    )
    const finite = grid.flat().filter((v) => !Number.isNaN(v))
    const lo = Math.min(...finite)
    const hi = Math.max(...finite)
    // Masked cells (key after query) are drawn at the bottom of the colour scale: their weight is 0.
    const z = grid.map((row) => row.map((v) => (Number.isNaN(v) ? lo : v)))
    return { a, b, gap, z, lo, hi: hi > lo ? hi : lo + 1 }
  }, [scheme, m2, slope, causal])

  const xRange = useHeldRange(fitRange(DISTANCES, [0, 1], 0.02))
  const yRange = useHeldRange(fitRange([...r.a, ...r.b], [0, 1], 0.02))
  const curves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `query at position ${M1}`, x: DISTANCES, y: r.a, colour: tk.tab0 },
            { name: `query at position ${m2}`, x: DISTANCES, y: r.b, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'distance $r = m - n$', limits: xRange },
          y: { label: 'logit', limits: yRange },
        },
      ),
    [r, m2, xRange, yRange, tk],
  )
  const matrix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(r.z, {
            x: POSITIONS,
            y: POSITIONS,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [r.lo, r.hi],
            label: 'logit',
          }),
        ],
        {
          figure: fig,
          x: { label: 'key position $j$', limits: [-0.5, GRID - 0.5] },
          y: { label: 'query position $i$', limits: [-0.5, GRID - 0.5] },
        },
      ),
    [r],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Position scheme explorer"
      caption="A fixed query and a fixed, similar key ($d = 64$) are placed at positions $m$ and $n = m - r$, and each chart shows their attention logit. Top: logit against the distance $r$, for two absolute query positions; the curves coincide exactly when the scheme is relative. Bottom: the logit for every query position $i$ and key position $j$ from 0 to 31. A relative scheme gives a matrix that is constant along each diagonal. Shaw's offset vectors and T5's bucket biases are learned in practice; here they are fixed illustrative values. ALiBi and xPos are causal: cells with $j > i$ are masked and drawn at the bottom of the scale."
      controls={
        <>
          <Select label="scheme" value={scheme} options={SCHEMES} onChange={(v) => set({ scheme: v })} />
          <NumberField
            label="second query position $m$"
            value={m2}
            onChange={(v) => set({ m2: v })}
            min={M1}
            max={4000}
            step={10}
            integer
            ladder={[512, 1500, 4000]}
          />
          {scheme === 'alibi' ? (
            <NumberField
              label="ALiBi head $h$ of 8"
              value={values.head}
              onChange={(v) => set({ head: v })}
              min={1}
              max={8}
              step={1}
              integer
              format={(v) => `${v} (slope 1/${2 ** v})`}
            />
          ) : null}
        </>
      }
      readouts={[
        { label: 'largest gap between the two curves', value: formatNumber(r.gap) },
        { label: 'depends on', value: r.gap < 1e-6 ? 'offset only' : 'absolute positions too' },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={curves} />
        <ResponsiveChart aspect={720 / 320} narrowAspect={1.1} build={matrix} />
      </div>
    </FigureFrame>
  )
}
