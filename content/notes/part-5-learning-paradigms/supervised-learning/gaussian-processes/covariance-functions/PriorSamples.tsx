import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { priorFactor, priorDraws, priorKernel, type PriorKernelName } from '../_shared/kernels'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type KernelName = PriorKernelName

const OPTIONS = [
  { value: 'se' as const, label: 'squared exponential' },
  { value: 'matern12' as const, label: 'Matérn 1/2' },
  { value: 'matern32' as const, label: 'Matérn 3/2' },
  { value: 'matern52' as const, label: 'Matérn 5/2' },
  { value: 'rq' as const, label: 'rational quadratic (α = 0.5)' },
  { value: 'periodic' as const, label: 'periodic (p = 2)' },
  { value: 'linear' as const, label: 'linear' },
  { value: 'se-x-periodic' as const, label: 'SE × periodic' },
  { value: 'se-plus-linear' as const, label: 'SE + linear' },
]

const GRID = toFlat(linspace(-5, 5, 151))
const X_RANGE: [number, number] = [-5, 5]
const Y_RANGE: [number, number] = [-4, 4]
const ELL_RANGE: [number, number] = [-1, 0.7]
const REF = 1
const MAX_SAMPLES = 30
/** Draw k has its own stream of standard normals, shared by every kernel, so raising the count only adds draws. */
const NORMALS = Array.from({ length: MAX_SAMPLES }, (_, k) => {
  const g = new Generator(keyFromPath(0, 5 * 1000 + k))
  return GRID.map(() => item(g.normal([])))
})

/** The draws as one curve, joined with breaks, so the legend has one entry for them. */
function joined(draws: number[][]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  draws.forEach((d, k) => {
    if (k > 0) {
      x.push(NaN)
      y.push(NaN)
    }
    x.push(...GRID)
    y.push(...d)
  })
  return { x, y }
}

/** Draws from a zero-mean GP prior for each covariance function, beside the kernel as a function of x. */
export function PriorSamples() {
  const t = useTokens()
  const { values: state, set } = useParams({ kernel: 'se' as KernelName, logEll: 0, count: 3 })
  const kernel = state.kernel
  const ell = 10 ** state.logEll
  const count = state.count

  // The Cholesky factor depends only on the kernel; changing the number of draws reuses it.
  const r = useMemo(() => {
    const k = priorKernel(kernel, ell)
    return {
      factor: priorFactor(k, GRID),
      shape: toFlat(
        k.k(
          [REF],
          GRID.map((x) => [x]),
        ),
      ),
    }
  }, [kernel, ell])

  const draws = useMemo(() => priorDraws(r.factor, NORMALS.slice(0, count)), [r, count])
  const usesEll = kernel !== 'linear'

  const buildSamples = useCallback(
    (fig: Figure) => {
      const many = draws.length > 1
      return cartesian(
        [
          lines([
            {
              name: many ? 'prior samples' : 'prior sample',
              ...joined(draws),
              colour: t.tab1,
              ...(many ? { width: 1, opacity: 0.45 } : {}),
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'f(x)', limits: Y_RANGE } },
      )
    },
    [draws, t],
  )
  const buildKernel = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: `k(${REF}, x)`, x: GRID, y: r.shape, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'x', limits: X_RANGE },
        y: { label: `k(${REF}, x)` },
      }),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Samples from Gaussian process priors"
      caption="Left: functions drawn from a zero-mean GP prior with the chosen covariance, as light lines, using the same random numbers for every kernel. The draws field sets how many; a single draw is drawn at full weight. Right: the covariance between $f(1)$ and $f(x)$. The squared exponential gives infinitely smooth samples. Matérn 1/2 samples are continuous but jagged, and Matérn 3/2 and 5/2 are once and twice differentiable. The rational quadratic mixes length-scales, so its samples vary on several scales at once. The periodic kernel repeats exactly every 2 units; multiplying it by a squared exponential lets the repeating shape drift. The linear kernel gives straight lines, and adding it to a squared exponential gives wiggles about a trend."
      controls={
        <>
          <Select
            label="covariance function"
            value={state.kernel}
            options={OPTIONS}
            onChange={(v) => set({ kernel: v })}
          />
          {usesEll && (
            <NumberField
              label="length-scale ℓ"
              value={ell}
              onChange={(v) =>
                set({
                  logEll: Math.min(
                    ELL_RANGE[1],
                    Math.max(ELL_RANGE[0], Number((Math.round(Math.log10(v) / 0.02) * 0.02).toFixed(2))),
                  ),
                })
              }
              min={10 ** ELL_RANGE[0]}
              max={10 ** ELL_RANGE[1]}
              log
            />
          )}
          <NumberField
            label="draws"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_SAMPLES}
            step={1}
            integer
            ladder={[1, 3, 10, MAX_SAMPLES]}
          />
        </>
      }
      readouts={[{ label: 'length-scale ℓ', value: usesEll ? formatNumber(ell) : 'not used' }]}
    >
      <div className="grid gap-4 md:grid-cols-[2fr_1fr]">
        <ResponsiveChart className="min-w-0" aspect={480 / 340} build={buildSamples} />
        <ResponsiveChart className="min-w-0" aspect={240 / 340} narrowAspect={1.4} build={buildKernel} />
      </div>
    </FigureFrame>
  )
}
