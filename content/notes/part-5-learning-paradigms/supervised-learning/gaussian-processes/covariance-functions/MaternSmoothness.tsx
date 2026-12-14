import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { maternKernel, maternSpectralDensity, rbfKernel, type Kernel } from 'omai-engine/kernels'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { priorDraws, priorFactor } from '../_shared/kernels'

const GRID = toFlat(linspace(0, 10, 201))
const X_RANGE: [number, number] = [0, 10]
const Y_RANGE: [number, number] = [-3.5, 3.5]
const FREQS = toFlat(linspace(-2, 1.5, 120)).map((e) => 10 ** e)
const S_RANGE: [number, number] = [1e-9, 10]
const ELL_RANGE: [number, number] = [-0.7, 0.5]

type Smoothness = { nu: number; label: string; kernel: (ell: number) => Kernel }
const FAMILY: Smoothness[] = [
  { nu: 0.5, label: 'Matérn 1/2', kernel: (ell) => maternKernel({ nu: 0.5, lengthScale: ell }) },
  { nu: 1.5, label: 'Matérn 3/2', kernel: (ell) => maternKernel({ nu: 1.5, lengthScale: ell }) },
  { nu: 2.5, label: 'Matérn 5/2', kernel: (ell) => maternKernel({ nu: 2.5, lengthScale: ell }) },
  { nu: Infinity, label: 'squared exponential', kernel: (ell) => rbfKernel({ lengthScale: ell }) },
]

/** One sample path per Matérn smoothness from the same random numbers, beside the spectral densities. */
export function MaternSmoothness() {
  const t = useTokens()
  const { values: state, set } = useParams({ logEll: 0, seed: 1 })
  const ell = 10 ** state.logEll
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3], [t])

  const normals = useMemo(() => {
    const g = new Generator(keyFromPath(0, 4100, state.seed))
    return [toFlat(g.normal([GRID.length]))]
  }, [state.seed])
  const r = useMemo(
    () =>
      FAMILY.map((m) => {
        const k = m.kernel(ell)
        return {
          path: priorDraws(priorFactor(k, GRID), normals)[0],
          spectrum: Array.from(toFlat(maternSpectralDensity(FREQS, { nu: m.nu, lengthScale: ell }))),
          // The correlation one length-scale apart, k(ℓ)/k(0).
          atEll: item(k.k([0], [ell])),
        }
      }),
    [ell, normals],
  )

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(FAMILY.map((m, i) => ({ name: m.label, x: GRID, y: r[i].path, colour: colours[i], width: 1.5 })))],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'f(x)', limits: Y_RANGE } },
      ),
    [r, colours],
  )
  const buildSpectra = useCallback(
    (fig: Figure) =>
      cartesian([lines(FAMILY.map((m, i) => ({ name: m.label, x: FREQS, y: r[i].spectrum, colour: colours[i] })))], {
        figure: fig,
        x: { label: 'frequency s (cycles per unit)', scale: 'log', limits: [FREQS[0], FREQS[FREQS.length - 1]] },
        y: { label: 'spectral density S(s)', scale: 'log', limits: S_RANGE },
      }),
    [r, colours],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Matérn smoothness: sample paths and spectra"
      caption="Left: one draw from each zero-mean GP prior, all made from the same standard normals, so the four paths follow the same broad course and differ only in roughness. Matérn 1/2 is continuous but jagged at every scale; Matérn 3/2 and 5/2 have one and two derivatives; the squared exponential is infinitely smooth. Right: the spectral densities on log–log axes. A Matérn spectrum falls off as a power $s^{-(2\nu+1)}$, slopes $-2$, $-4$ and $-6$, so it keeps power at high frequency; the squared exponential's Gaussian spectrum has almost none, which is why its paths are so smooth. The readouts give each kernel's correlation one length-scale apart."
      controls={
        <>
          <NumberField
            label="length-scale ℓ"
            value={ell}
            onChange={(v) =>
              set({ logEll: Math.min(ELL_RANGE[1], Math.max(ELL_RANGE[0], Math.round(Math.log10(v) * 100) / 100)) })
            }
            min={10 ** ELL_RANGE[0]}
            max={10 ** ELL_RANGE[1]}
            log
          />
          <NumberField
            label="draw seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={FAMILY.map((m, i) => ({
        label: `${m.label}: k(ℓ)`,
        value: formatNumber(Number(r[i].atEll.toFixed(3))),
      }))}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart className="min-w-0" aspect={440 / 300} build={buildPaths} />
        <ResponsiveChart className="min-w-0" aspect={300 / 300} narrowAspect={1.4} build={buildSpectra} />
      </div>
    </FigureFrame>
  )
}
