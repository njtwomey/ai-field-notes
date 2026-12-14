import { useCallback, useMemo } from 'react'
import { cartesian, points, vectorField } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { multivariateNormal } from 'omai-engine/dists'
import { eigh } from 'omai-engine/numerics/linalg'
import { keyFromPath } from 'omai-engine/random'
import {
  div,
  item,
  matmul,
  mean,
  mul,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'

const N = 300
const PANEL = 260
/** Rows drawn in colour in every panel, so that each can be followed through the transforms. */
const MARKED = [0, 1, 2]

/** The mean squared distance between each centred input row and its whitened row. */
function distanceToInput(xc: Value, z: Value) {
  return item(mean(sum(square(sub(xc, z)), 1)))
}

type PanelProps = { title: string; rows: number[][]; x: [string, Range]; y: [string, Range]; axes?: number[][] }

function panel(fig: Figure, t: Tokens, { title, rows, x, y, axes }: PanelProps) {
  const xs = rows.map((r) => r[0] ?? NaN)
  const ys = rows.map((r) => r[1] ?? NaN)
  const marks = [t.tab0, t.tab1, t.tab2]
  return cartesian(
    [
      points([{ name: 'rows', x: xs, y: ys, colour: t.muted }]),
      ...(axes
        ? [
            vectorField(
              axes.map((a) => ({ from: [0, 0] as const, to: [a[0] ?? 0, a[1] ?? 0] as const, magnitude: 1 })),
              { colour: t.fg, head: 10, width: 2 },
            ),
            points([
              {
                x: axes.map((a) => (a[0] ?? 0) / 2),
                y: axes.map((a) => (a[1] ?? 0) / 2),
                labels: axes.map((_, k) => `axis ${k + 1}`),
                symbol: 'none',
                labelColour: t.fg,
              },
            ]),
          ]
        : []),
      ...MARKED.map((i, k) =>
        points([{ name: `row ${'ABC'[k]}`, x: [xs[i] ?? NaN], y: [ys[i] ?? NaN], colour: marks[k] ?? t.fg }]),
      ),
    ],
    { figure: fig, title, aspect: 'equal', x: { label: x[0], limits: x[1] }, y: { label: y[0], limits: y[1] } },
  )
}

/** Correlated rows, and the same rows after PCA whitening and after ZCA whitening. */
export function WhiteningPanels() {
  const { values, set } = useParams({ sd1: 2, sd2: 0.8, rho: 0.7, epsilon: 0 })
  const { sd1, sd2, rho, epsilon } = values
  const view = useMemo(() => {
    const c = rho * sd1 * sd2
    const covariance = [
      [sd1 * sd1, c],
      [c, sd2 * sd2],
    ]
    const x = multivariateNormal([0, 0], { covariance }).sample(keyFromPath(0, 'whitening/rows'), [N])
    // Centre the rows; the sample covariance (divisor n - 1) and its eigenpairs, largest variance first.
    const xc = sub(x, mean(x, 0))
    const { eigenvalues, eigenvectors } = eigh(div(matmul(transpose(xc), xc), N - 1))
    const variances = Array.from(toFlat(eigenvalues)).reverse()
    const v = (toArray(eigenvectors) as number[][]).map((row) => [...row].reverse())
    const V = tensor(v)
    // PCA whitening: z = xc V (Λ + εI)^(-1/2); ZCA whitening rotates back, z Vᵀ.
    const zp = mul(matmul(xc, V), tensor(variances.map((lambda) => 1 / Math.sqrt(lambda + epsilon))))
    const zz = matmul(zp, transpose(V))
    // The principal axes (the columns of V), each drawn two standard deviations long.
    const axes = variances.map((lambda, k) => [
      2 * Math.sqrt(lambda) * (v[0]?.[k] ?? 0),
      2 * Math.sqrt(lambda) * (v[1]?.[k] ?? 0),
    ])
    return {
      raw: toArray(xc) as number[][],
      pca: toArray(zp) as number[][],
      zca: toArray(zz) as number[][],
      axes,
      condition: (variances[0] ?? NaN) / (variances[variances.length - 1] ?? NaN),
      movedPca: distanceToInput(xc, zp),
      movedZca: distanceToInput(xc, zz),
    }
  }, [sd1, sd2, rho, epsilon])
  const t = useTokens()
  const buildRaw = useCallback(
    (fig: Figure) =>
      panel(fig, t, {
        title: 'centred rows',
        rows: view.raw,
        x: ['$x_1$', [-7, 7]],
        y: ['$x_2$', [-5, 5]],
        axes: view.axes,
      }),
    [view, t],
  )
  const buildPca = useCallback(
    (fig: Figure) =>
      panel(fig, t, { title: 'PCA-whitened', rows: view.pca, x: ['$z_1$', [-4, 4]], y: ['$z_2$', [-4, 4]] }),
    [view, t],
  )
  const buildZca = useCallback(
    (fig: Figure) =>
      panel(fig, t, { title: 'ZCA-whitened', rows: view.zca, x: ['$z_1$', [-4, 4]], y: ['$z_2$', [-4, 4]] }),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="PCA and ZCA whitening of the same rows"
      caption="Left: 300 rows from a two-dimensional normal distribution with the chosen standard deviations and correlation, centred, with the principal axes drawn two standard deviations long. Middle: PCA whitening rotates the rows onto the principal axes and divides each axis by its standard deviation. Right: ZCA whitening does the same and then rotates back to the original axes. Both clouds have identity covariance; the three coloured rows show that PCA whitening turns and may flip the picture while ZCA whitening keeps each row near where it started. A regulariser $\epsilon$ above 0 shrinks the low-variance axis less than full whitening would, so the whitened cloud stays elongated."
      controls={
        <>
          <NumberField
            label="standard deviation of $x_1$"
            value={sd1}
            onChange={(v) => set({ sd1: v })}
            min={0.3}
            max={3}
            step={0.1}
          />
          <NumberField
            label="standard deviation of $x_2$"
            value={sd2}
            onChange={(v) => set({ sd2: v })}
            min={0.3}
            max={3}
            step={0.1}
          />
          <NumberField
            label="correlation $\rho$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="regulariser $\epsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'condition number of the covariance', value: formatNumber(view.condition) },
        { label: 'mean squared move, PCA', value: formatNumber(view.movedPca) },
        { label: 'mean squared move, ZCA', value: formatNumber(view.movedZca) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={1} build={buildRaw} />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={1} build={buildPca} />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={1} build={buildZca} />
      </div>
    </FigureFrame>
  )
}
