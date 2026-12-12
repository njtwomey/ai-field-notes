import { useCallback, useMemo, useState } from 'react'
import { gpRegression, sparseGp, sparseBound, type SparseApproximation } from 'omai-engine/gp'
import { rbfKernel, gram, type Kernel } from 'omai-engine/kernels'
import { choleskyJitter, choleskyLogdet, choSolve } from 'omai-engine/numerics/linalg'
import { nelderMead } from 'omai-engine/optim'
import { Generator, keyFromPath, normal } from 'omai-engine/random'
import { add, eye, item, matmul, mul, tensor, toArray, toFlat, transpose, type Value } from 'omai-engine/tensor'
import { band, cartesian, lines, points } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure } from 'omai-render/figure'
import {
  chain,
  Choice,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

const GRID_X = Array.from({ length: 201 }, (_, i) => (5 * i) / 200)
const GRID = GRID_X.map((v) => [v])
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const column = (xs: readonly number[]) => xs.map((v) => [v])

/** The mean and the ± 2 sd edges of a Gaussian prediction on the grid. */
function bandOf(mean: number[], sd: number[]) {
  return { mean, upper: mean.map((m, i) => m + 2 * (sd[i] ?? 0)), lower: mean.map((m, i) => m - 2 * (sd[i] ?? 0)) }
}

/** An exact GP regression with the kernel and noise variance fixed (no hyperparameter search). */
const exactGp = (kernel: Kernel, x: readonly number[], y: readonly number[], noise: number) =>
  gpRegression.with({ kernel, alpha: noise, optimise: false, normalizeY: false }).fit({ x: column(x), y: [...y] })

/** The jitter a Cholesky of K + σ²I needed (0 when none). */
const jitterOf = (kernel: Kernel, x: readonly number[], noise: number) =>
  choleskyJitter(add(gram(kernel, column(x)), mul(eye(x.length), noise)), 1e-6).jitter

const START: [number, number][] = [
  [0.6, -0.4],
  [1.5, 0.9],
  [2.4, 0.3],
  [3.6, -1.1],
  [4.3, 0.2],
]
const MAX_DRAWS = 20
/** Fixed standard normals for the draws, so they move continuously with the data and the kernel. */
const NORMALS = normal(keyFromPath(0, 'gp-draws'), [GRID_X.length, MAX_DRAWS])
const DRAW_COUNTS = [3, 5, 10, 20] as const

/** Draws mean + L z on the grid, with the covariance factored with a jitter ladder. */
function drawsOf(mean: readonly number[] | null, covariance: Value, count: number) {
  const { l, jitter } = choleskyJitter(covariance)
  const rows = (toArray(transpose(matmul(l, NORMALS))) as number[][]).slice(0, count)
  return { rows: mean ? rows.map((r) => r.map((v, i) => v + (mean[i] ?? 0))) : rows, jitter }
}

/** GP regression: prior and posterior draws around observations the reader drags. */
export function PosteriorDraws() {
  const t = useTokens()
  const { values, set } = useParams({ lengthscale: 0.6, noise: 0.01, prior: false as boolean, count: 5 as number })
  const { lengthscale, noise, prior: showPrior, count } = values
  const [pts, setPts] = useState(START)
  const kernel = useMemo(() => rbfKernel({ lengthScale: lengthscale }), [lengthscale])
  const obs = useMemo(() => ({ x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }), [pts])
  const post = useMemo(() => exactGp(kernel, obs.x, obs.y, noise), [kernel, obs, noise])
  const prediction = useMemo(() => {
    const p = post.predictWithStd(GRID)
    return bandOf(toFlat(p.mean), toFlat(p.std))
  }, [post])
  const draws = useMemo(
    () =>
      showPrior
        ? drawsOf(null, gram(kernel, GRID), count)
        : drawsOf(prediction.mean, post.predictCovariance(GRID), count),
    [showPrior, kernel, post, prediction, count],
  )
  const fitJitter = useMemo(() => jitterOf(kernel, obs.x, noise), [kernel, obs, noise])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(showPrior
            ? []
            : [
                band([
                  {
                    name: '± 2 sd',
                    x: GRID_X,
                    lower: prediction.lower,
                    upper: prediction.upper,
                    colour: t.tab0,
                    opacity: 0.18,
                  },
                ]),
              ]),
          lines([
            ...draws.rows.map((y, i) => ({
              ...(i === 0 ? { name: 'draws' } : {}),
              x: GRID_X,
              y,
              colour: t.tab1,
              width: 1,
            })),
            ...(showPrior ? [] : [{ name: 'posterior mean', x: GRID_X, y: prediction.mean, colour: t.tab0 }]),
          ]),
          points([{ name: 'observations', x: obs.x, y: obs.y, colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 5] }, y: { label: 'f(x)', limits: [-3, 3] } },
      ),
    [showPrior, prediction, draws, obs, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Prior and posterior draws"
      purpose="Conditioning a GP on observations pins its draws near the data and leaves them free elsewhere; the band is the posterior mean ± 2 sd."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="lengthscale ℓ"
              value={lengthscale}
              onChange={(v) => set({ lengthscale: v })}
              min={0.1}
              max={2}
              step={0.01}
            />
            <NumberField
              label="noise variance σ²"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.5}
              step={0.005}
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <Toggle label="prior draws instead" value={showPrior} onChange={(v) => set({ prior: v })} />
            <Choice
              label="draws"
              value={count}
              options={DRAW_COUNTS.map((n) => ({ value: n, label: String(n) }))}
              onChange={(n) => set({ count: n })}
            />
          </div>
        </div>
      }
      readouts={[
        { label: 'log marginal likelihood', value: formatValue(post.logMarginalLikelihood) },
        { label: 'jitter added to K + σ²I', value: formatValue(fitJitter) },
        { label: 'jitter for the draws', value: formatValue(draws.jitter) },
      ]}
      caption="Drag the observations. With σ² = 0 the posterior interpolates and its variance collapses at the data; with noise the draws pass near them. A short ℓ lets the mean return to the prior (0) between points. The draws (thin lines) use the same normals throughout, so they move continuously."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggablePoints
            points={pts}
            constrain={chain(inBox([0, 5], [-3, 3]))}
            colour={t.fg}
            labels={pts.map((_, i) => `observation ${i + 1}`)}
            onChange={(next) => setPts(next.map((p): [number, number] => [clamp(p[0], 0, 5), clamp(p[1], -3, 3)]))}
          />
        }
      />
    </FigureFrame>
  )
}

/** Data for the evidence and sparse figures: a noisy sine on [0, 5]. */
function sineData(n: number, seed: string, sd: number) {
  const g = new Generator(keyFromPath(0, seed))
  const x = toFlat(g.uniform([n], 0, 5)).sort((a, b) => a - b)
  const e = toFlat(g.normal([n], 0, sd))
  return { x, y: x.map((v, i) => Math.sin(1.4 * v) + (e[i] ?? 0)) }
}

const LOG_ELL_X = Array.from({ length: 110 }, (_, i) => -1.7 + (2.7 * i) / 109)
const LOG_2PI = Math.log(2 * Math.PI)

/**
 * The log marginal likelihood split into its data-fit term −½ yᵀK⁻¹y and its complexity term −½ log|K| − (n/2) log 2π,
 * with K = k(X, X) + σ²I.
 */
function evidenceParts(kernel: Kernel, x: readonly number[], y: readonly number[], noise: number) {
  const { l } = choleskyJitter(add(gram(kernel, column(x)), mul(eye(x.length), noise)), 1e-6)
  const a = toFlat(choSolve(l, tensor(y.map((v) => [v]))))
  const fit = -0.5 * y.reduce((s, v, i) => s + v * (a[i] ?? 0), 0)
  const complexity = -0.5 * item(choleskyLogdet(l)) - (x.length / 2) * LOG_2PI
  return { value: fit + complexity, fit, complexity }
}

/** The log marginal likelihood against the lengthscale: data fit against complexity. */
export function EvidenceOverLengthscale() {
  const t = useTokens()
  const { values, set } = useParams({ logEll: -0.3, noise: 0.04 })
  const { logEll, noise } = values
  const data = useMemo(() => sineData(14, 'gp-evidence', 0.2), [])
  const curves = useMemo(() => {
    const parts = LOG_ELL_X.map((l) => evidenceParts(rbfKernel({ lengthScale: 10 ** l }), data.x, data.y, noise))
    const value = parts.map((p) => p.value)
    const best = value.reduce((b, v, i) => (v > (value[b] ?? -Infinity) ? i : b), 0)
    return { value, fit: parts.map((p) => p.fit), complexity: parts.map((p) => p.complexity), best }
  }, [data, noise])
  const post = useMemo(() => {
    const p = exactGp(rbfKernel({ lengthScale: 10 ** logEll }), data.x, data.y, noise).predictWithStd(GRID)
    return bandOf(toFlat(p.mean), toFlat(p.std))
  }, [logEll, data, noise])
  const lml = useMemo(
    () => evidenceParts(rbfKernel({ lengthScale: 10 ** logEll }), data.x, data.y, noise).value,
    [logEll, data, noise],
  )
  const natsRange = useHeldRange(
    niceRange(
      padRange(
        extentOf([...curves.value, ...curves.fit, ...curves.complexity].filter(Number.isFinite)) ?? [0, 1],
        0.04,
      ),
    ),
    String(noise),
  )
  const buildEvidence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log p(y | X, ℓ)', x: LOG_ELL_X, y: curves.value, colour: t.tab0 },
            { name: 'data fit −½ yᵀK⁻¹y', x: LOG_ELL_X, y: curves.fit, colour: t.tab1, dash: 'dashed' },
            {
              name: 'complexity −½ log|K| − (n/2) log 2π',
              x: LOG_ELL_X,
              y: curves.complexity,
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'maximum',
              x: [LOG_ELL_X[curves.best] ?? 0],
              y: [curves.value[curves.best] ?? 0],
              colour: t.fg,
              size: 9,
            },
          ]),
        ],
        { figure: fig, x: { label: 'log₁₀ ℓ', limits: [-1.7, 1] }, y: { label: 'nats', limits: natsRange } },
      ),
    [curves, natsRange, t],
  )
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ name: '± 2 sd', x: GRID_X, lower: post.lower, upper: post.upper, colour: t.tab0, opacity: 0.18 }]),
          lines([{ name: 'posterior mean', x: GRID_X, y: post.mean, colour: t.tab0 }]),
          points([{ name: 'data', x: data.x, y: data.y, colour: t.muted, size: 6 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 5] }, y: { label: 'f(x)', limits: [-2.5, 2.5] } },
      ),
    [post, data, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Evidence against the lengthscale"
      purpose="The log marginal likelihood trades a data-fit term, which rewards short lengthscales, against a complexity term, which penalises them; its maximum picks ℓ."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="noise variance σ²"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.005}
            max={0.5}
            step={0.005}
          />
        </div>
      }
      readouts={[
        { label: 'ℓ', value: formatValue(10 ** logEll) },
        { label: 'log p(y | X, ℓ)', value: formatValue(lml) },
        { label: 'best ℓ on the grid', value: formatValue(10 ** (LOG_ELL_X[curves.best] ?? 0)) },
      ]}
      caption="Drag the vertical line along log₁₀ ℓ and watch the fit below: at short ℓ the mean chases the noise, at long ℓ it flattens to a line. The marked point is the maximum over the grid. The signal variance is fixed at 1."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.4}
          build={buildEvidence}
          overlay={
            <DraggableLine
              axis="x"
              value={logEll}
              onChange={(v) => set({ logEll: v })}
              min={-1.7}
              max={1}
              step={0.01}
              label="ℓ"
            />
          }
        />
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={buildFit} />
      </div>
    </FigureFrame>
  )
}

const METHODS: SparseApproximation[] = ['vfe', 'fitc', 'dtc', 'sor']
const SPARSE_NOISE = 0.04
const EVEN_Z = [0.5, 1.5, 2.5, 3.5, 4.5]

/** Sparse GP regression with inducing inputs the reader drags. */
export function SparseInducingPoints() {
  const t = useTokens()
  const { values, set } = useParams({ method: 'vfe' as SparseApproximation, lengthscale: 0.5 })
  const { method, lengthscale } = values
  const [z, setZ] = useState<number[]>([0.3, 0.8, 1.3, 1.8, 2.3])
  const data = useMemo(() => sineData(60, 'gp-sparse', 0.2), [])
  const X = useMemo(() => column(data.x), [data])
  const kernel = useMemo(() => rbfKernel({ lengthScale: lengthscale }), [lengthscale])
  const exact = useMemo(() => exactGp(kernel, data.x, data.y, SPARSE_NOISE), [kernel, data])
  const exactMean = useMemo(() => toFlat(exact.predict(GRID)), [exact])
  const sparse = useMemo(
    () =>
      sparseGp
        .with({
          kernel,
          approximation: method,
          inducing: column(z),
          noise: SPARSE_NOISE,
          optimise: false,
          normalizeY: false,
        })
        .fit({ x: X, y: data.y }),
    [kernel, X, data, z, method],
  )
  const prediction = useMemo(() => {
    const p = sparse.predictWithStd(GRID)
    return bandOf(toFlat(p.mean), toFlat(p.std))
  }, [sparse])
  const atZ = useMemo(() => toFlat(sparse.predict(column(z))), [sparse, z])
  const bounds = useMemo(() => {
    const at = (a: SparseApproximation) => sparseBound(a, kernel, X, data.y, column(z), SPARSE_NOISE)
    const vfe = at('vfe')
    return { own: at(method), trace: at('dtc') - vfe }
  }, [kernel, X, data, z, method])
  // Z moved to maximise the bound with the kernel and noise held: Nelder–Mead on the engine's bound.
  const optimise = () => {
    const fit = nelderMead(
      (v: Value) => tensor(-sparseBound(method, kernel, X, data.y, column(toFlat(v)), SPARSE_NOISE)),
      z,
      {
        maxIterations: 400,
      },
    )
    setZ(toFlat(fit.x as Value).map((v) => clamp(v, 0, 5)))
  }
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.muted, size: 6 }]),
          band([
            {
              name: '± 2 sd',
              x: GRID_X,
              lower: prediction.lower,
              upper: prediction.upper,
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            { name: 'exact GP mean', x: GRID_X, y: exactMean, colour: t.tab2, dash: 'dashed' },
            { name: `${method.toUpperCase()} mean`, x: GRID_X, y: prediction.mean, colour: t.tab0 },
          ]),
          points([{ name: 'inducing inputs', x: z, y: atZ, colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 5] }, y: { label: 'f(x)', limits: [-2.5, 2.5] } },
      ),
    [data, prediction, exactMean, method, z, atZ, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Inducing points"
      purpose="A sparse GP summarises n observations through m inducing inputs; where they are decides where the approximation can follow the data."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Choice
              label="1 · method"
              value={method}
              options={METHODS.map((m) => ({ value: m, label: m }))}
              onChange={(m) => set({ method: m })}
            />
            <NumberField
              label="lengthscale ℓ"
              value={lengthscale}
              onChange={(v) => set({ lengthscale: v })}
              min={0.2}
              max={1.5}
              step={0.01}
            />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm text-muted-foreground">2 · inducing inputs</span>
            <button type="button" className="rounded-md border px-2.5 py-1 text-sm hover:bg-muted" onClick={optimise}>
              Optimise Z (Nelder–Mead on the bound)
            </button>
            <button
              type="button"
              className="rounded-md border px-2.5 py-1 text-sm hover:bg-muted"
              onClick={() => setZ(EVEN_Z)}
            >
              Spread evenly
            </button>
          </div>
        </div>
      }
      readouts={[
        { label: method === 'vfe' ? 'ELBO' : 'approximate log marginal', value: formatValue(bounds.own) },
        { label: 'exact log marginal', value: formatValue(exact.logMarginalLikelihood) },
        { label: 'VFE trace penalty', value: formatValue(bounds.trace) },
        { label: 'm / n', value: `${z.length} / ${data.x.length}` },
      ]}
      caption="Drag the vertical lines to move the five inducing inputs. Bunched on the left, the sparse mean cannot follow the data on the right, and for VFE the trace penalty shows the lost information; SoR's variance also shrinks to nothing far from Z, the others' does not. Optimise moves Z to maximise the bound, with the kernel and noise held."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <>
            {z.map((v, i) => (
              <DraggableLine
                key={i}
                axis="x"
                value={v}
                onChange={(u) => setZ((zs) => zs.map((w, j) => (j === i ? clamp(u, 0, 5) : w)))}
                min={0}
                max={5}
                label={`z${i + 1}`}
              />
            ))}
          </>
        }
      />
    </FigureFrame>
  )
}
