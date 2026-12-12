import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal, studentT } from 'omai-engine/dists'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const GAUSSIAN = normal(0, 1)
const GRID = linspace(-8, 8, 401)
const XS = toFlat(GRID)
const GAUSSIAN_DENSITY = toFlat(GAUSSIAN.prob(GRID))

/** Student t with ν degrees of freedom against the standard normal, with an optional log scale to show the tails. */
export function TailsExplorer() {
  const tk = useTokens()
  const { values: state, set } = useParams({ nu: 2, cut: 3, log: true as boolean })

  const t = useMemo(() => studentT(state.nu), [state.nu])
  const density = useMemo(() => toFlat(t.prob(GRID)), [t])

  // Two-sided tails from the survival function, which keeps its accuracy far out.
  const tailT = 2 * item(t.sf(state.cut))
  const tailZ = 2 * item(GAUSSIAN.sf(state.cut))

  const linearTop = useHeldRange(niceRange([0, Math.max(...density, ...GAUSSIAN_DENSITY) * 1.04]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `t, ν = ${state.nu}`, x: XS, y: density, colour: tk.tab0 },
            { name: 'standard normal', x: XS, y: GAUSSIAN_DENSITY, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [-8, 8] },
          y: state.log
            ? { label: 'density (log scale)', scale: 'log', limits: [1e-16, 1] }
            : { label: 'density', limits: linearTop },
        },
      ),
    [density, state.nu, state.log, linearTop, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Heavy tails"
      caption="On a log scale the Gaussian density is a downward parabola and the t density falls far more slowly, because its tails decay as a power of x. Small ν gives far more mass beyond a few units. As ν grows the two curves merge. Drag the vertical line to move the threshold c."
      controls={
        <>
          <NumberField
            label="degrees of freedom ν"
            value={state.nu}
            onChange={(nu) => set({ nu })}
            min={0.5}
            max={50}
            step={0.5}
          />
          <NumberField
            label="threshold c"
            value={state.cut}
            onChange={(cut) => set({ cut })}
            min={1}
            max={6}
            step={0.5}
          />
          <Toggle label="log density" value={state.log} onChange={(log) => set({ log })} />
        </>
      }
      readouts={[
        { label: 'P(|T| > c)', value: formatNumber(tailT) },
        { label: 'P(|Z| > c)', value: formatNumber(tailZ) },
        { label: 'ratio', value: formatNumber(tailT / tailZ) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={state.cut}
            onChange={(cut) => set({ cut })}
            min={1}
            max={6}
            step={0.5}
            label="threshold c"
          />
        }
      />
    </FigureFrame>
  )
}
