import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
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
import { generate } from 'omai-engine/data'
import { sineCurve } from 'omai-engine/datasets'
import { makeSmoothingSpline } from 'omai-engine/numerics/interpolate'
import { keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { silvermanKernel, splineBandwidth, stems, unitResponse } from '../_shared/linear-smoothers'

const GRID = Array.from(toFlat(linspace(0, 1, 201)))
const SWEEP = Array.from(toFlat(linspace(-8, 1, 91)))
const NOISE = 0.3
const truth = (x: number) => Math.sin(2 * Math.PI * x)

export function LambdaSweep() {
  const t = useTokens()
  const { values: p, set } = useParams({ logLambda: -3, x0: 0.5, n: 60, seed: 3, silverman: true as boolean })
  const lambda = 10 ** p.logLambda

  // omai's sineCurve dataset, sorted inputs: sin(2πx) plus Gaussian noise.
  const data = useMemo(() => {
    const g = generate(sineCurve, { key: keyFromPath(0, p.seed), knobs: { n: p.n, noise: NOISE, design: 'sorted' } })
    return { x: Array.from(toFlat(g.data.x)), y: Array.from(toFlat(g.data.y)) }
  }, [p.n, p.seed])

  // The sweep: GCV score and effective degrees of freedom over log₁₀ λ, each an O(n) Reinsch fit.
  const sweep = useMemo(() => {
    const fits = SWEEP.map((ll) => makeSmoothingSpline(data.x, data.y, { lam: 10 ** ll }))
    const gcv = fits.map((f) => f.gcv)
    const best = gcv.indexOf(Math.min(...gcv))
    return { gcv, df: fits.map((f) => f.degreesOfFreedom), best }
  }, [data])

  const fit = useMemo(() => makeSmoothingSpline(data.x, data.y, { lam: lambda }), [data, lambda])
  const curve = useMemo(() => Array.from(toFlat(fit.spline.evaluate(GRID))), [fit])

  // The equivalent kernel: the spline fitted to each unit response, evaluated at x₀, is the weight of yⱼ there.
  const unitSplines = useMemo(
    () => data.x.map((_, j) => makeSmoothingSpline(data.x, unitResponse(data.x.length, j), { lam: lambda }).spline),
    [data, lambda],
  )
  const weights = useMemo(() => unitSplines.map((s) => item(s.evaluate(p.x0))), [unitSplines, p.x0])
  const h = splineBandwidth(lambda, data.x.length)
  const approx = useMemo(
    () => GRID.map((x) => silvermanKernel((p.x0 - x) / h) / (data.x.length * h)),
    [p.x0, h, data.x.length],
  )
  const estimate = weights.reduce((s, w, j) => s + w * data.y[j], 0)

  const setX0 = (v: number) => set({ x0: Math.round(Math.min(1, Math.max(0, v)) * 200) / 200 })
  const setLog = (v: number) => set({ logLambda: Math.round(Math.min(1, Math.max(-8, v)) * 20) / 20 })

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.tab0, size: 5, opacity: 0.7 }]),
          lines([
            { name: 'true curve', x: GRID, y: GRID.map(truth), colour: t.muted, dash: 'dashed', width: 1 },
            { name: 'smoothing spline', x: GRID, y: curve, colour: t.tab1 },
          ]),
          points([{ name: 'estimate at $x_0$', x: [p.x0], y: [estimate], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-2, 2] } },
      ),
    [data, curve, estimate, p.x0, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'GCV', x: SWEEP, y: sweep.gcv, colour: t.tab2 }]),
          points([
            {
              name: 'GCV minimum',
              x: [SWEEP[sweep.best]],
              y: [sweep.gcv[sweep.best]],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: '$\\log_{10} \\lambda$', limits: [-8, 1] },
          y: { label: 'GCV($\\lambda$)' },
        },
      ),
    [sweep, t],
  )

  const buildKernel = useCallback(
    (fig: Figure) => {
      const s = stems(data.x, weights)
      return cartesian(
        [
          lines([
            { name: 'weight of $y_j$ at $x_0$', x: s.x, y: s.y, colour: t.tab1, width: 1.5 },
            ...(p.silverman
              ? [{ name: "Silverman's kernel", x: GRID, y: approx, colour: t.tab3, dash: 'dashed' as const }]
              : []),
          ]),
        ],
        { figure: fig, legend: false, x: { label: '$x_j$', limits: [0, 1] }, y: { label: 'weight' } },
      )
    },
    [data, weights, approx, p.silverman, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sweeping the smoothing parameter"
      caption="A cubic smoothing spline of noisy $\sin(2\pi x)$, computed exactly by Reinsch's algorithm. Drag the line in the lower left panel to change $\log_{10} \lambda$; the diamond there marks the generalised cross-validation (GCV) minimum. Drag the line in the upper panel to move the target $x_0$. The lower right panel shows the weight each response gets in the fitted value at $x_0$, a row of the smoother matrix. In the interior it follows Silverman's equivalent kernel (dashed), with negative side lobes and a width that grows as $\lambda^{1/4}$. At the ends of the data the weights become one-sided and taller."
      controls={
        <>
          <NumberField
            label="$\log_{10} \lambda$"
            value={p.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-8}
            max={1}
            step={0.05}
          />
          <NumberField label="$x_0$" value={p.x0} onChange={(v) => set({ x0: v })} min={0} max={1} step={0.005} />
          <NumberField
            label="points $n$"
            integer
            value={p.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={200}
            ladder={[30, 60, 120]}
          />
          <NumberField label="seed" integer value={p.seed} onChange={(v) => set({ seed: v })} min={0} />
          <Toggle label="Silverman's kernel" value={p.silverman} onChange={(v) => set({ silverman: v })} />
        </>
      }
      readouts={[
        { label: 'effective df', value: formatNumber(fit.degreesOfFreedom) },
        { label: 'GCV', value: formatNumber(fit.gcv) },
        { label: 'GCV choice $\\log_{10} \\lambda$', value: formatNumber(SWEEP[sweep.best]) },
        { label: 'df at the GCV choice', value: formatNumber(sweep.df[sweep.best]) },
        { label: 'equivalent bandwidth h', value: formatNumber(h) },
        { label: 'sum of weights at $x_0$', value: formatNumber(weights.reduce((s, w) => s + w, 0)) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.3}
          build={buildFit}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={p.x0}
              onChange={setX0}
              min={0}
              max={1}
              step={0.005}
              label="$x_0$"
            />
          }
        />
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <ResponsiveChart
            aspect={360 / 220}
            build={buildSweep}
            overlay={
              <DraggableLine
                colour={t.tab4}
                axis="x"
                value={p.logLambda}
                onChange={setLog}
                min={-8}
                max={1}
                step={0.05}
                label="$\lambda$"
              />
            }
          />
          <ResponsiveChart aspect={360 / 220} build={buildKernel} />
        </div>
      </div>
    </FigureFrame>
  )
}
