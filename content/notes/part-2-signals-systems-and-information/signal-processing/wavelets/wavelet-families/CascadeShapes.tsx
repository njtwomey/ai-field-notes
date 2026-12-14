import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { FILTERS, VANISHING_MOMENTS, cascade, type Family } from '../_shared/wavelets'

const FAMILIES: { value: Family; label: string }[] = [
  { value: 'haar', label: 'Haar (db1)' },
  { value: 'db2', label: 'db2' },
  { value: 'db3', label: 'db3' },
  { value: 'db4', label: 'db4' },
]

/**
 * Scaling function φ and wavelet ψ of the Haar and Daubechies families, computed by the cascade algorithm: iterating
 * the two-scale equation from a unit impulse.
 */
export function CascadeShapes() {
  const tokens = useTokens()
  const { values, set } = useParams({ family: 'db2' as Family, iterations: 7 })

  const r = useMemo(() => cascade(FILTERS[values.family], values.iterations), [values.family, values.iterations])
  const L = FILTERS[values.family].length

  const tRange = useHeldRange(extentOf(r.t) ?? [0, 1])
  const phiRange = useHeldRange(padRange(extentOf(r.phi) ?? [0, 1], 0.05))
  const psiRange = useHeldRange(padRange(extentOf(r.psi) ?? [-1, 1], 0.05))

  const buildPhi = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$\\phi$ (scaling function)', x: r.t, y: r.phi, colour: tokens.tab0 }])], {
        figure: fig,
        x: { label: '$t$', limits: tRange },
        y: { label: '$\\phi(t)$', limits: phiRange },
      }),
    [r, tRange, phiRange, tokens],
  )
  const buildPsi = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$\\psi$ (wavelet)', x: r.t, y: r.psi, colour: tokens.tab1 }])], {
        figure: fig,
        x: { label: '$t$', limits: tRange },
        y: { label: '$\\psi(t)$', limits: psiRange },
      }),
    [r, tRange, psiRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Daubechies scaling functions and wavelets"
      caption="The scaling function $\phi$ and wavelet $\psi$, drawn by the cascade algorithm: start from a single impulse and repeatedly upsample and filter with $\sqrt{2}\,h$, which iterates the two-scale equation. After a few iterations the samples settle on the limit functions, supported on $[0, L - 1]$ for a filter of length $L$. Haar gives boxes. Daubechies wavelets with more vanishing moments are longer and smoother, but none of them is symmetric. The db2 functions are continuous but have no continuous derivative: their Hölder exponent is about 0.55."
      controls={
        <>
          <Select label="family" value={values.family} onChange={(v) => set({ family: v })} options={FAMILIES} />
          <NumberField
            label="cascade iterations"
            value={values.iterations}
            onChange={(v) => set({ iterations: v })}
            min={1}
            max={9}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'filter length L', value: L },
        { label: 'support', value: `[0, ${L - 1}]` },
        { label: 'vanishing moments', value: VANISHING_MOMENTS[values.family] },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildPhi} />
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildPsi} />
      </div>
    </FigureFrame>
  )
}
