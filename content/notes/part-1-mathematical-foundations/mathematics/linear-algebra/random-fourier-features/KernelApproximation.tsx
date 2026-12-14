import { useCallback, useMemo } from 'react'
import { keyFromPath } from 'omai-engine/random'
import { crossGram, randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { linspace, matmul, toFlat, transpose } from 'omai-engine/tensor'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const GRID = toFlat(linspace(-4, 4, 201))
const ROWS = GRID.map((x) => [x])
/** Capped because each draw costs D × 201 cosines, recomputed while D is dragged. */
const MAX_DRAWS = 20

/** k(0, x) for the Gaussian kernel against its estimate z(0)ᵀz(x) from D random Fourier features. */
export function KernelApproximation() {
  const tk = useTokens()
  const { values: state, set } = useParams({ D: 32, width: 1, count: 5, seed: 1 })
  const D = state.D

  const r = useMemo(() => {
    const kernel = rbfKernel({ lengthScale: state.width })
    const exact = toFlat(crossGram(kernel, [[0]], ROWS))
    // Draw k uses its own key, so raising the count adds curves without changing the earlier ones. The engine draws
    // the frequencies from the kernel's spectral density, N(0, 1/ℓ²), and the phases uniformly on [0, 2π).
    const approxes = Array.from({ length: state.count }, (_, k) => {
      const map = randomFourierFeatures({ inputDim: 1, nComponents: D, kernel, key: keyFromPath(0, state.seed, k) })
      return toFlat(matmul(map.transform(ROWS), transpose(map.transform([[0]]))))
    })
    const maxErr =
      approxes.reduce((acc, a) => acc + Math.max(...a.map((v, i) => Math.abs(v - exact[i]))), 0) / approxes.length
    const many = approxes.length > 1
    const curves: Curve[] = [
      ...approxes.map((y): Curve => ({
        name: many ? 'random-feature estimates z(0)ᵀz(x)' : 'random-feature estimate z(0)ᵀz(x)',
        x: GRID,
        y,
        colour: tk.tab1,
        ...(many ? { width: 1, opacity: 0.6 } : {}),
      })),
      { name: 'exact k(0, x)', x: GRID, y: exact, colour: tk.tab0 },
    ]
    return { curves, maxErr }
  }, [D, state.width, state.seed, state.count, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(r.curves)], {
        figure: fig,
        x: { label: 'x', limits: [-4, 4] },
        y: { label: 'k(0, x)', limits: [-0.6, 1.4] },
      }),
    [r],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Approximating a Gaussian kernel with random features"
      controls={
        <>
          <NumberField
            label="number of features D"
            value={D}
            onChange={(v) => set({ D: v })}
            min={1}
            max={3162}
            integer
            log
          />
          <NumberField
            label="kernel width ℓ"
            value={state.width}
            onChange={(width) => set({ width })}
            min={0.3}
            max={2}
            step={0.05}
          />
          <NumberField
            label="draws"
            value={state.count}
            onChange={(count) => set({ count })}
            min={1}
            max={MAX_DRAWS}
            step={1}
            integer
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={1} max={20} integer />
        </>
      }
      caption="The exact curve is the Gaussian kernel $k(0, x)$. Each light curve is one estimate $z(0)^\top z(x)$, built from its own independent draw of $D$ random cosine features; the draws slider sets how many. The estimates scatter evenly about the exact curve because each is unbiased, and their spread shrinks like $1/\sqrt{D}$: a tenfold increase in $D$ cuts the error by about a factor of three. Change the seed to see a different set of draws."
      readouts={[{ label: 'largest error on the plot (mean over draws)', value: formatNumber(r.maxErr) }]}
    >
      <ResponsiveChart aspect={2.2} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
