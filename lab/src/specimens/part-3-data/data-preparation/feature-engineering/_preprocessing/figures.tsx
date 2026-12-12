/**
 * Preprocessing specimens on omai-engine: power transforms with λ by maximum likelihood (`powerTransformer`, with the
 * profile log-likelihood from `boxcoxLlf` / `yeojohnsonLlf`) and B-spline features (`splineFeatures`).
 */
import { useCallback, useMemo } from 'react'
import { powerTransformer, splineFeatures } from 'omai-engine/learn/preprocessing'
import { keyFromPath, normal } from 'omai-engine/random'
import { boxcoxLlf, yeojohnsonLlf } from 'omai-engine/stats'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

const grid = (lo: number, hi: number, n: number) => toFlat(linspace(lo, hi, n))

type Method = 'box-cox' | 'yeo-johnson'
const METHODS: { value: Method; label: string }[] = [
  { value: 'box-cox', label: 'box-cox' },
  { value: 'yeo-johnson', label: 'yeo-johnson' },
]

/** 400 standard normal draws, fixed for the page. */
const Z = toFlat(normal(keyFromPath(0, 'lab/preprocessing/power'), [400]))

export function PowerTransformSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ sigma: 0.8, shift: 0, method: 'box-cox' as Method })
  const { sigma, shift, method } = values
  const x = useMemo(() => Z.map((z) => Math.exp(0.5 + sigma * z) + shift), [sigma, shift])
  const usable = method === 'yeo-johnson' || Math.min(...x) > 0
  const fitted = useMemo(
    () => (usable ? powerTransformer({ method }).fit({ x: x.map((v) => [v]) }) : null),
    [x, method, usable],
  )
  const lambdas = useMemo(() => grid(-1.5, 2, 141), [])
  // The profile log-likelihood the fit maximises (scipy's boxcox_llf / yeojohnson_llf).
  const profile = useMemo(
    () => (usable ? lambdas.map((l) => (method === 'box-cox' ? boxcoxLlf(l, x) : yeojohnsonLlf(l, x))) : []),
    [x, method, usable, lambdas],
  )
  const z = useMemo(() => (fitted ? toFlat(fitted.transform(x.map((v) => [v]))) : []), [fitted, x])
  const lambda = fitted?.params.lambdas[0] ?? Number.NaN
  const atLambda = usable ? (method === 'box-cox' ? boxcoxLlf(lambda, x) : yeojohnsonLlf(lambda, x)) : Number.NaN
  const best = profile.length ? Math.max(...profile) : 0
  const buildX = useCallback(
    (fig: Figure) =>
      cartesian([histogram(x, { name: 'x', bins: 30, density: true, colour: slot(t, 0), opacity: 0.6 })], {
        figure: fig,
        legend: false,
        x: { label: 'x' },
        y: { label: 'density' },
      }),
    [x, t],
  )
  const buildZ = useCallback(
    (fig: Figure) =>
      cartesian(
        z.length
          ? [histogram(z, { name: 'transformed', bins: 30, density: true, colour: slot(t, 1), opacity: 0.6 })]
          : [],
        {
          figure: fig,
          legend: false,
          x: { label: 'transformed, standardised', limits: [-4, 4] },
          y: { label: 'density', limits: [0, 0.6] },
        },
      ),
    [z, t],
  )
  const buildProfile = useCallback(
    (fig: Figure) => {
      const lo = best - 50
      const hi = best + 5
      return cartesian(
        [
          lines([{ name: 'profile log-likelihood', x: lambdas, y: profile, colour: slot(t, 2) }]),
          ...(usable
            ? [
                lines([{ name: 'maximum', x: [lambda, lambda], y: [lo, hi], colour: t.fg, dash: 'dashed', width: 1 }]),
                points([
                  { x: [lambda], y: [hi], symbol: 'none', labels: ['maximum'], labelOffset: [6, 8], colour: t.fg },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'λ', limits: [-1.5, 2] },
          y: { label: 'log-likelihood', limits: [lo, hi] },
        },
      )
    },
    [lambdas, profile, lambda, usable, best, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Power transforms with λ by maximum likelihood"
      purpose="A power transform with λ chosen by maximum likelihood makes skewed data look Gaussian: for log-normal data Box–Cox picks λ ≈ 0, the log."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={2}>
            <NumberField
              label="log-normal σ (skew)"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.05}
              max={1.5}
              step={0.01}
            />
            <NumberField label="shift" value={shift} onChange={(v) => set({ shift: v })} min={-3} max={3} step={0.01} />
          </ControlPanel>
          <ControlPanel title="2 · transform">
            <Choice label="method" value={method} options={METHODS} onChange={(m) => set({ method: m })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'λ', value: formatValue(lambda) },
        { label: 'log-likelihood at λ', value: formatValue(atLambda) },
        ...(usable ? [] : [{ label: 'Box–Cox', value: 'needs positive data: use Yeo–Johnson' }]),
      ]}
      caption="Top: 400 draws of exp(0.5 + σZ) + shift before and after the transform (standardised). Bottom: the profile log-likelihood over λ, with the maximum found by Brent's method (the vertical line). A negative shift makes Box–Cox inapplicable; Yeo–Johnson still applies."
    >
      <div className="flex flex-col gap-2">
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={360 / 220} build={buildX} />
          <ResponsiveChart aspect={360 / 220} build={buildZ} />
        </div>
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.4} build={buildProfile} />
      </div>
    </FigureFrame>
  )
}

type Extrapolation = 'constant' | 'continue'
const EXTRAPOLATIONS: { value: Extrapolation; label: string }[] = [
  { value: 'constant', label: 'constant' },
  { value: 'continue', label: 'continue' },
]
const XS = grid(-0.4, 1.4, 361)

export function SplineBasisSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ knots: 5, degree: 3, extrapolation: 'constant' as Extrapolation })
  const { knots, degree, extrapolation } = values
  const { columns, sum, model } = useMemo(() => {
    const model = splineFeatures({ nKnots: knots, degree, extrapolation }).fit({ x: [[0], [1]] })
    const B = toArray(model.transform(XS.map((v) => [v]))) as number[][]
    const k = B[0].length
    return {
      columns: Array.from({ length: k }, (_, j) => B.map((r) => r[j])),
      sum: B.map((r) => r.reduce((a, b) => a + b, 0)),
      model,
    }
  }, [knots, degree, extrapolation])
  const fit = useMemo(() => {
    const all = [...columns.flat(), ...sum]
    return [Math.min(0, ...all), Math.max(1, ...all) * 1.05] as const
  }, [columns, sum])
  const yRange = useHeldRange(fit, extrapolation)
  const build = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = columns.map((c, j) => ({ name: `B${j}`, x: XS, y: c, colour: slot(t, j % 8) }))
      curves.push({ name: 'Σ B', x: XS, y: sum, colour: t.fg, dash: 'dashed' })
      return cartesian([lines(curves)], {
        figure: fig,
        legend: false,
        x: { label: 'x', limits: [-0.4, 1.4] },
        y: { label: 'B(x)', limits: yRange },
      })
    },
    [columns, sum, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="B-spline features"
      purpose="B-spline features turn one column into knots + degree − 1 local bumps that sum to one on the training range, so a linear model on them fits a smooth curve."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · basis" columns={2}>
            <NumberField
              label="knots"
              value={knots}
              onChange={(v) => set({ knots: v })}
              min={2}
              max={12}
              step={1}
              integer
            />
            <NumberField
              label="degree"
              value={degree}
              onChange={(v) => set({ degree: v })}
              min={0}
              max={5}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · outside [0, 1]">
            <Choice
              label="extrapolation"
              value={extrapolation}
              options={EXTRAPOLATIONS}
              onChange={(e) => set({ extrapolation: e })}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'features per column', value: String(model.params.nSplines) },
        { label: 'knot vector', value: (model.params.knots[0] ?? []).map((v) => formatValue(v)).join(', ') },
      ]}
      caption="splineFeatures fitted on [0, 1]: each coloured curve is one feature Bⱼ(x); the dashed line is their sum. Outside the training range, 'constant' holds the boundary values and 'continue' extends the end polynomials."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
