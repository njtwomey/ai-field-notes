import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const FS = 10
const F_MAX = 3 * FS
const FREQS = toFlat(linspace(0, F_MAX, 601))
const TIMES = toFlat(linspace(0, 1, 801))
/** f folded into [0, f_s/2]: the frequency a real sinusoid appears to have after sampling at f_s. */
const fold = (f: number) => Math.abs(f - FS * Math.round(f / FS))
const FOLDED = FREQS.map(fold)
const F_FIELD = { min: 0, max: F_MAX, step: 0.25 }

/**
 * Left: the folding map from true to apparent frequency, a triangle wave with period f_s. Right: a sinusoid above
 * f_s/2 and its alias pass through the same samples.
 */
export function FoldingDiagram() {
  const tk = useTokens()
  const { values, set } = useParams({ f: 13 })
  const { f } = values
  const apparent = fold(f)

  const buildLeft = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'apparent frequency', x: FREQS, y: FOLDED, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: 'true frequency (Hz)', limits: [0, F_MAX] },
        y: { label: 'apparent frequency (Hz)', limits: [0, FS / 2 + 0.5] },
      }),
    [tk],
  )

  const right = useMemo(() => {
    const n = Array.from({ length: FS + 1 }, (_, i) => i / FS)
    // The alias has the same samples; for a cosine with zero phase, cos(2π f t) and cos(2π f_a t) agree at t = n/f_s.
    return {
      truth: TIMES.map((t) => Math.cos(2 * Math.PI * f * t)),
      alias: TIMES.map((t) => Math.cos(2 * Math.PI * apparent * t)),
      n,
      samples: n.map((t) => Math.cos(2 * Math.PI * f * t)),
    }
  }, [f, apparent])

  const buildRight = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `true: ${formatNumber(f)} Hz`, x: TIMES, y: right.truth, colour: tk.tab0 },
            { name: `alias: ${formatNumber(apparent)} Hz`, x: TIMES, y: right.alias, colour: tk.tab1, dash: 'dashed' },
          ]),
          points([{ name: 'samples', x: right.n, y: right.samples, colour: tk.fg }]),
        ],
        { figure: fig, x: { label: '$t$ (s)', limits: [0, 1] }, y: { label: '$x(t)$', limits: [-1.4, 1.4] } },
      ),
    [f, apparent, right, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Frequencies fold back"
      caption="Sampling at $f_s = 10$ Hz maps every frequency onto $[0, f_s/2]$: the map folds back and forth like a triangle wave. Drag the line on the left or use the slider. On the right, the true cosine and its alias at the folded frequency pass through exactly the same samples, so after sampling they cannot be told apart."
      controls={<NumberField label="true frequency $f$ (Hz)" value={f} onChange={(v) => set({ f: v })} {...F_FIELD} />}
      readouts={[
        { label: 'true $f$', value: `${formatNumber(f)} Hz` },
        { label: 'apparent', value: `${formatNumber(apparent)} Hz` },
        { label: 'nearest multiple of $f_s$', value: `${FS * Math.round(f / FS)} Hz` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.3}
          build={buildLeft}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={f}
              onChange={(v) => set({ f: v })}
              label="$f$"
              {...F_FIELD}
            />
          }
        />
        <ResponsiveChart aspect={1.3} build={buildRight} />
      </div>
    </FigureFrame>
  )
}
