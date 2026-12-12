import { useCallback, useMemo } from 'react'
import {
  crossGram,
  gram,
  linearKernel,
  maternKernel,
  periodicKernel,
  polynomialKernel,
  rationalQuadraticKernel,
  rbfKernel,
  scaleKernel,
  type Kernel,
} from 'omai-engine/kernels'
import { choleskyJitter } from 'omai-engine/numerics/linalg'
import { keyFromPath, normal } from 'omai-engine/random'
import { matmul, tensor, toArray, toFlat, transpose } from 'omai-engine/tensor'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

const KERNELS = {
  rbf: { label: 'RBF', ell: true },
  matern12: { label: 'Matérn ½', ell: true },
  matern32: { label: 'Matérn 3⁄2', ell: true },
  matern52: { label: 'Matérn 5⁄2', ell: true },
  rq: { label: 'rational quadratic', ell: true },
  periodic: { label: 'periodic', ell: true },
  linear: { label: 'linear', ell: false },
  cubic: { label: 'cubic', ell: false },
} as const
type KernelKey = keyof typeof KERNELS
const KERNEL_OPTIONS = (Object.keys(KERNELS) as KernelKey[]).map((value) => ({ value, label: KERNELS[value].label }))

type Chosen = { key: KernelKey; variance: number; ell: number; alpha: number; period: number }

/** The chosen kernel with signal variance σ² (the linear kernel's bias is 0.1, the cubic's (σ² xx′ + 1)³). */
function make(k: Chosen): Kernel {
  const { variance, ell: lengthScale } = k
  switch (k.key) {
    case 'rbf':
      return scaleKernel(rbfKernel({ lengthScale }), variance)
    case 'matern12':
      return scaleKernel(maternKernel({ nu: 0.5, lengthScale }), variance)
    case 'matern32':
      return scaleKernel(maternKernel({ nu: 1.5, lengthScale }), variance)
    case 'matern52':
      return scaleKernel(maternKernel({ nu: 2.5, lengthScale }), variance)
    case 'rq':
      return scaleKernel(rationalQuadraticKernel({ lengthScale, alpha: k.alpha }), variance)
    case 'periodic':
      return scaleKernel(periodicKernel({ lengthScale, period: k.period }), variance)
    case 'linear':
      return linearKernel({ variance, sigma0: Math.sqrt(0.1) })
    default:
      return polynomialKernel({ degree: 3, gamma: variance, coef0: 1 })
  }
}

const GRID_X = Array.from({ length: 241 }, (_, i) => -3 + (6 * i) / 240)
const GRID = tensor(GRID_X.map((v) => [v]))
const GRAM_AXIS = Array.from({ length: 41 }, (_, i) => -3 + (6 * i) / 40)
const GRAM_GRID = tensor(GRAM_AXIS.map((v) => [v]))
/** Fixed standard normals for the draws, so they deform continuously as the kernel changes. */
const MAX_DRAWS = 40
const NORMALS = normal(keyFromPath(0, 'kernel-gallery'), [GRID_X.length, MAX_DRAWS])
const DRAW_COUNTS = [4, 12, 40] as const

const fit = (values: readonly number[]) => niceRange(padRange(extentOf(values.filter(Number.isFinite)) ?? [0, 1], 0.04))

/** One kernel at a time: its covariance with a reference point, the functions it draws, and its Gram matrix. */
export function KernelGallery() {
  const t = useTokens()
  const { values, set } = useParams({
    kernel: 'matern32' as KernelKey,
    ell: 0.7,
    alpha: 1.5,
    period: 1.5,
    variance: 1,
    draws: 4 as number,
    anchor: 0,
  })
  const { anchor, draws: count } = values
  const kernel = useMemo(
    () =>
      make({
        key: values.kernel,
        variance: values.variance,
        ell: values.ell,
        alpha: values.alpha,
        period: values.period,
      }),
    [values.kernel, values.variance, values.ell, values.alpha, values.period],
  )
  const covRow = useMemo(() => toFlat(crossGram(kernel, GRID, tensor([[anchor]]))), [kernel, anchor])
  const kAtAnchor = useMemo(() => toFlat(gram(kernel, tensor([[anchor]])))[0] ?? Number.NaN, [kernel, anchor])
  // Prior draws L z, with K + jitter I = L Lᵀ and z the fixed normals.
  const prior = useMemo(() => {
    const { l, jitter } = choleskyJitter(gram(kernel, GRID))
    return { draws: toArray(transpose(matmul(l, NORMALS))) as number[][], jitter }
  }, [kernel])
  const drawRows = useMemo(() => prior.draws.slice(0, count), [prior, count])
  const K = useMemo(() => toArray(gram(kernel, GRAM_GRID)) as number[][], [kernel])
  const kRange = useHeldRange(fit(covRow), values.kernel)
  const fRange = useHeldRange(fit(drawRows.flat()), values.kernel)
  const many = count > 4
  const buildCov = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: `k(x, ${formatValue(anchor)})`, x: GRID_X, y: covRow, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'x', limits: [-3, 3] },
        y: { label: 'k(x, x₀)', limits: kRange },
      }),
    [anchor, covRow, kRange, t],
  )
  const buildDraws = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            drawRows.map((y, i) =>
              many
                ? { x: GRID_X, y, colour: t.tab0, width: 1, opacity: 0.6 }
                : { name: `draw ${i + 1}`, x: GRID_X, y, colour: slot(t, i) },
            ),
          ),
        ],
        { figure: fig, legend: !many, x: { label: 'x', limits: [-3, 3] }, y: { label: 'f(x)', limits: fRange } },
      ),
    [drawRows, many, fRange, t],
  )
  const gramLayer = useMemo(() => heatmap(K, { x: GRAM_AXIS, y: GRAM_AXIS, ramp: 'blues', label: 'k(xᵢ, xⱼ)' }), [K])
  const buildGram = useCallback(
    (fig: Figure) =>
      cartesian([gramLayer], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'xⱼ', limits: [-3, 3] },
        y: { label: 'xᵢ', limits: [-3, 3] },
      }),
    [gramLayer],
  )
  const spec = KERNELS[values.kernel]
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Covariance with a point and the functions it implies"
        purpose="A kernel k(x, x′) is the covariance of a Gaussian process: its shape against one input sets how rough and how far-reaching the prior's draws are."
        controls={
          <div className="flex w-full flex-col gap-3">
            <div className="flex flex-wrap items-end gap-3">
              <Select
                label="1 · kernel"
                value={values.kernel}
                options={KERNEL_OPTIONS}
                onChange={(kernel) => set({ kernel })}
              />
              <NumberField
                label="variance σ²"
                value={values.variance}
                onChange={(v) => set({ variance: v })}
                min={0.1}
                max={3}
                step={0.01}
              />
              {spec.ell && (
                <NumberField
                  label="lengthscale ℓ"
                  value={values.ell}
                  onChange={(v) => set({ ell: v })}
                  min={0.05}
                  max={3}
                  step={0.05}
                />
              )}
              {values.kernel === 'rq' && (
                <NumberField
                  label="shape α"
                  value={values.alpha}
                  onChange={(v) => set({ alpha: v })}
                  min={0.2}
                  max={4}
                  step={0.01}
                />
              )}
              {values.kernel === 'periodic' && (
                <NumberField
                  label="period p"
                  value={values.period}
                  onChange={(v) => set({ period: v })}
                  min={0.2}
                  max={4}
                  step={0.01}
                />
              )}
            </div>
            <Choice
              label="2 · prior draws"
              value={count}
              options={DRAW_COUNTS.map((n) => ({ value: n, label: String(n) }))}
              onChange={(n) => set({ draws: n })}
            />
          </div>
        }
        readouts={[
          { label: 'stationary', value: String(kernel.stationary) },
          { label: 'k(x₀, x₀)', value: formatValue(kAtAnchor) },
          { label: 'jitter for the draws', value: formatValue(prior.jitter) },
        ]}
        caption="Drag the vertical line to move the reference point x₀. A stationary kernel's curve only slides with x₀; the linear and cubic kernels change shape. Matérn ½ draws are rough, the RBF's are infinitely smooth, and the periodic kernel repeats. The draws use fixed normals, so they deform continuously as ℓ changes."
      >
        <div className="flex flex-col gap-1">
          <ResponsiveChart
            aspect={720 / 200}
            narrowAspect={1.8}
            build={buildCov}
            overlay={
              <DraggableLine
                axis="x"
                value={anchor}
                onChange={(v) => set({ anchor: v })}
                min={-3}
                max={3}
                step={0.01}
                label="x₀"
              />
            }
          />
          <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildDraws} />
        </div>
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="The Gram matrix"
        purpose="k(xᵢ, xⱼ) on 41 evenly spaced inputs: a band for a short lengthscale, near rank one for a long one."
        caption="The same kernel as above. Stationary kernels give Toeplitz matrices (constant along diagonals)."
      >
        <div className="mx-auto w-full max-w-lg">
          <ResponsiveChart square build={buildGram} />
        </div>
      </FigureFrame>
    </>
  )
}
