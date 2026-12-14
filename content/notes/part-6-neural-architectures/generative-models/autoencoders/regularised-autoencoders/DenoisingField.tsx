import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pointCloud } from '../_shared/data'
import { optimalDenoiser } from '../_shared/denoising'

const DATA = pointCloud({ kind: 'moons', n: 200, noise: 0.05, path: 'dae-field' }).x
const SPREAD = 0.04
const DENOISER = optimalDenoiser(DATA, SPREAD)
const XR: [number, number] = [-1.6, 2.6]
const YR: [number, number] = [-1.7, 2.5]
const GRID = Array.from({ length: 15 * 15 }, (_, i) => [
  XR[0] + 0.15 + (i % 15) * 0.28,
  YR[0] + 0.15 + Math.floor(i / 15) * 0.28,
])
const RADIUS = 0.2
const RING = Array.from({ length: 61 }, (_, i) => (2 * Math.PI * i) / 60)

/**
 * The best possible denoising autoencoder of 200 two-moons points under Gaussian corruption of standard deviation σ:
 * E[x | x̃], with its residual field on a grid and its Jacobian at a draggable corrupted point.
 */
export function DenoisingField() {
  const t = useTokens()
  const { values, set } = useParams({ sigma: 0.25 })
  const sigma = values.sigma
  const [probe, setProbe] = useState<[number, number]>([0.3, 1.3])

  const field = useMemo(() => {
    const res = DENOISER.residuals(GRID, sigma)
    return GRID.map((g, i) => ({
      from: [g[0] ?? 0, g[1] ?? 0] as [number, number],
      to: [(g[0] ?? 0) + (res[i]?.[0] ?? 0), (g[1] ?? 0) + (res[i]?.[1] ?? 0)] as [number, number],
      magnitude: Math.hypot(res[i]?.[0] ?? 0, res[i]?.[1] ?? 0),
    }))
  }, [sigma])
  const here = useMemo(() => DENOISER.at(probe, sigma), [probe, sigma])

  const build = useCallback(
    (fig: Figure) => {
      const [j00, j01, j10, j11] = here.jacobian
      const ring = RING.map((a) => [RADIUS * Math.cos(a), RADIUS * Math.sin(a)] as const)
      return cartesian(
        [
          points([
            {
              name: 'training points',
              x: DATA.map((p) => p[0] ?? 0),
              y: DATA.map((p) => p[1] ?? 0),
              colour: t.muted,
              size: 3,
            },
          ]),
          vectorField(field, { colour: t.tab0, width: 1, head: 5 }),
          lines([
            {
              name: 'circle of radius 0.2 around $\\tilde{x}$',
              x: ring.map(([u]) => probe[0] + u),
              y: ring.map(([, v]) => probe[1] + v),
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
            {
              name: 'its image under the denoiser (linearised)',
              x: ring.map(([u, v]) => here.mean[0] + j00 * u + j01 * v),
              y: ring.map(([u, v]) => here.mean[1] + j10 * u + j11 * v),
              colour: t.tab1,
              width: 2,
            },
          ]),
          vectorField([{ from: probe, to: here.mean, magnitude: 1 }], { colour: t.fg, width: 2, head: 9 }),
          points([
            {
              name: '$\\mathbb{E}[x \\mid \\tilde{x}]$',
              x: [here.mean[0]],
              y: [here.mean[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: XR }, y: { label: '$x_2$', limits: YR } },
      )
    },
    [field, here, probe, t],
  )

  const [smallest, largest] = here.sensitivities
  const frob = here.jacobian.reduce((s, v) => s + v * v, 0)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The optimal denoising autoencoder of two moons"
      caption={`The data are 200 points on two moons. A clean point $x$ is corrupted to $\\tilde{x} = x + \\sigma\\varepsilon$ with $\\varepsilon \\sim \\mathcal{N}(0, I)$, and the best possible denoiser under squared error returns $\\mathbb{E}[x \\mid \\tilde{x}]$, computed here exactly by treating each training point as a narrow Gaussian (standard deviation ${SPREAD}). Blue arrows run from grid points $\\tilde{x}$ to $\\mathbb{E}[x \\mid \\tilde{x}]$; their length is $\\sigma^2$ times the score $\\nabla \\log p_\\sigma(\\tilde{x})$ of the noised data. Drag the green corrupted point $\\tilde{x}$: the ink arrow is its reconstruction, the dashed circle is a ball of radius ${RADIUS} around it, and the orange ellipse is that ball's image under the denoiser's Jacobian $\\mathrm{Cov}[x \\mid \\tilde{x}] / \\sigma^2$. The ellipse is flat across the moon and long along it: the reconstruction ignores perturbations off the data and follows those along the data, which is what a contractive autoencoder asks of its encoder. Between the moons, where $\\tilde{x}$ could have come from either, the Jacobian is large: a small move switches the moon the reconstruction lands on. Small $\\sigma$ moves only points near the data and snaps them onto it; large $\\sigma$ pulls everything towards the overall mean.`}
      controls={
        <NumberField
          label="noise $\sigma$"
          value={sigma}
          onChange={(v) => set({ sigma: Math.min(1, Math.max(0.05, v)) })}
          min={0.05}
          max={1}
          step={0.01}
          ladder={[0.1, 0.25, 0.5]}
        />
      }
      readouts={[
        {
          label: 'expected error of the identity map, $2\\sigma^2$',
          value: formatNumber(2 * sigma * sigma, { digits: 3 }),
        },
        {
          label: 'move $\\|\\mathbb{E}[x \\mid \\tilde{x}] - \\tilde{x}\\|$',
          value: formatNumber(Math.hypot(here.mean[0] - probe[0], here.mean[1] - probe[1]), { digits: 3 }),
        },
        {
          label: 'Jacobian eigenvalues (smallest, largest)',
          value: `${formatNumber(smallest, { digits: 2 })}, ${formatNumber(largest, { digits: 2 })}`,
        },
        { label: 'squared Frobenius norm $\\|J\\|_F^2$', value: formatNumber(frob, { digits: 3 }) },
      ]}
    >
      <ResponsiveChart
        square
        build={build}
        overlay={
          <DraggablePoints
            points={[probe]}
            constrain={inBox(XR, YR)}
            onChange={(pts) => {
              const p = pts[0]
              if (p) setProbe([p[0], p[1]])
            }}
            colour={t.tab2}
            labels={['corrupted point x̃']}
          />
        }
      />
    </FigureFrame>
  )
}
