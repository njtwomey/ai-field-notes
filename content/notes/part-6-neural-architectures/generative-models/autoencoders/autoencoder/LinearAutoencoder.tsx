import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { multivariateNormal } from 'omai-engine/dists'
import { eigh } from 'omai-engine/numerics/linalg'
import { keyFromPath } from 'omai-engine/random'
import { cov } from 'omai-engine/stats'
import { mean, sub, toArray, toFlat } from 'omai-engine/tensor'

const N = 80
const ARROW = 3

/** Points from N(0, [[3, 1], [1, 2]]), centred on their sample mean. */
function sample(seed: number): [number, number][] {
  const raw = multivariateNormal([0, 0], {
    covariance: [
      [3, 1],
      [1, 2],
    ],
  }).sample(keyFromPath(0, seed), [N])
  return toArray(sub(raw, mean(raw, 0))) as [number, number][]
}

/** Fold an angle in degrees into [-90, 90): the directions u and -u give the same autoencoder. */
const fold = (deg: number) => ((((deg + 90) % 180) + 180) % 180) - 90

export function LinearAutoencoder() {
  const tokens = useTokens()
  const { values, set } = useParams({ angle: -20 })
  const angle = values.angle

  const data = useMemo(() => {
    const pts = sample(11)
    // The covariance divided by N (the data are centred); omai's eigh is ascending with eigenvectors as columns, so
    // the first principal direction is the last column and the smallest possible MSE is the smallest eigenvalue.
    const { eigenvalues, eigenvectors } = eigh(cov(pts, undefined, { rowvar: false, ddof: 0 }))
    const v = (toArray(eigenvectors) as number[][]).map((row) => row[1])
    return { pts, pcaAngle: fold((Math.atan2(v[1], v[0]) * 180) / Math.PI), bestMse: toFlat(eigenvalues)[0] }
  }, [])

  const fit = useMemo(() => {
    const th = (angle * Math.PI) / 180
    const u: [number, number] = [Math.cos(th), Math.sin(th)]
    const recon = data.pts.map(([x, y]) => {
      const z = u[0] * x + u[1] * y
      return [u[0] * z, u[1] * z] as [number, number]
    })
    const mse = data.pts.reduce((s, [x, y], i) => s + (x - recon[i][0]) ** 2 + (y - recon[i][1]) ** 2, 0) / N
    // The residual segments as one curve broken by NaN.
    const residuals = {
      x: data.pts.flatMap((p, i) => [p[0], recon[i][0], NaN]),
      y: data.pts.flatMap((p, i) => [p[1], recon[i][1], NaN]),
    }
    return { u, recon, mse, residuals }
  }, [angle, data])

  const tip: [number, number] = [ARROW * fit.u[0], ARROW * fit.u[1]]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'code axis',
              x: [-8 * fit.u[0], 8 * fit.u[0]],
              y: [-8 * fit.u[1], 8 * fit.u[1]],
              colour: tokens.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
          points([
            { name: 'data $x$', x: data.pts.map((p) => p[0]), y: data.pts.map((p) => p[1]), colour: tokens.tab0 },
            {
              name: 'reconstruction $\\hat{x}$',
              x: fit.recon.map((p) => p[0]),
              y: fit.recon.map((p) => p[1]),
              colour: tokens.tab1,
            },
          ]),
          lines([{ ...fit.residuals, colour: tokens.muted, width: 1 }]),
          vectorField([{ from: [0, 0], to: [ARROW * fit.u[0], ARROW * fit.u[1]], magnitude: 1 }], {
            colour: tokens.fg,
            head: 10,
            width: 2,
          }),
          points([
            {
              x: [ARROW * fit.u[0]],
              y: [ARROW * fit.u[1]],
              symbol: 'none',
              labels: ['$u$'],
              labelOffset: [8, -10],
              labelColour: tokens.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-6, 6] },
          y: { label: '$x_2$', limits: [-5, 5] },
        },
      ),
    [data, fit, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A linear autoencoder with a one-dimensional code"
      caption="The encoder computes the code $z = u^\top x$ and the decoder returns $\hat{x} = u z$. Data are blue and reconstructions orange. Drag the tip of the arrow $u$, or use the slider. The grey segments are the reconstruction errors. The mean squared error is smallest when $u$ points along the first principal direction of the data."
      controls={
        <NumberField
          label="direction of $u$ (degrees)"
          value={angle}
          onChange={(v) => set({ angle: v })}
          min={-90}
          max={90}
          step={1}
          integer
          format={(v) => `${v}°`}
        />
      }
      readouts={[
        { label: 'reconstruction MSE', value: formatNumber(fit.mse) },
        { label: 'smallest possible MSE', value: formatNumber(data.bestMse) },
        { label: 'first principal direction', value: `${formatNumber(data.pcaAngle)}°` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.1}
        build={build}
        overlay={
          <DraggablePoints
            points={[tip]}
            labels={['u']}
            colour={tokens.tab2}
            constrain={onCircle([0, 0], ARROW)}
            onChange={(pts) => {
              const p = pts[0]
              if (p) set({ angle: Math.round(fold((Math.atan2(p[1], p[0]) * 180) / Math.PI)) })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
