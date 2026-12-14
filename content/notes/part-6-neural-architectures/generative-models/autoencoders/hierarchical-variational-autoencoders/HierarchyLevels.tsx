import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { levelTerms, twoLevelSamples } from '../_shared/two-level'

type Point = [number, number]
const BOX: Point = [-2.6, 2.6]
const HANDLE_RADIUS = 2.45
/** Short bar names, so a half-width chart shows all four (the caption spells out the reconstruction term). */
const TERMS = ['reconstruction', '−KL top', '−KL lower', 'ELBO']

/**
 * A two-level latent model on the plane: the top latent picks an angle around a ring, the lower latent the radial
 * offset. The reader drags an observation and sees the hierarchical ELBO split into its per-level terms under the exact
 * top-down posterior, and drags a handle on the outer circle to fix the top level and resample only the lower one.
 */
export function HierarchyLevels() {
  const t = useTokens()
  const { values, set } = useParams({ samples: 600, seed: 0 })
  const { samples, seed } = values
  const [x, setX] = useState<Point>([1.5, 0])
  const [angle, setAngle] = useState(Math.PI / 3)

  const draws = useMemo(() => twoLevelSamples(samples, angle, seed), [samples, angle, seed])
  const terms = useMemo(() => levelTerms(x), [x])
  const handle: Point = [HANDLE_RADIUS * Math.cos(angle), HANDLE_RADIUS * Math.sin(angle)]

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'samples: $z_2$, then $z_1$, then $x$',
              x: draws.full.map((p) => p[0] ?? 0),
              y: draws.full.map((p) => p[1] ?? 0),
              colour: t.tab0,
              size: 3,
            },
            {
              name: 'top level fixed, lower level resampled',
              x: draws.fixed.map((p) => p[0] ?? 0),
              y: draws.fixed.map((p) => p[1] ?? 0),
              colour: t.tab1,
              size: 4,
            },
          ]),
          lines([
            {
              name: 'top level alone ($z_1$ at its prior mean)',
              x: draws.coarse.map((p) => p[0]),
              y: draws.coarse.map((p) => p[1]),
              colour: t.fg,
              width: 1.5,
            },
            {
              name: 'fixed top level',
              x: [0, handle[0]],
              y: [0, handle[1]],
              colour: t.tab1,
              dash: 'dashed',
              width: 1,
            },
          ]),
          points([{ name: 'observation $x$', x: [x[0]], y: [x[1]], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: BOX }, y: { label: '$x_2$', limits: BOX } },
      ),
    [draws, handle, x, t],
  )
  const buildTerms = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(TERMS, [
            {
              name: 'contribution to the ELBO (nats)',
              values: [terms.reconstruction, -terms.klTop, -terms.klLower, terms.logEvidence],
              colour: t.tab0,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'ELBO terms at $x$ (exact posterior)',
          x: { label: 'term', ticks: { interval: 0 } },
          y: { label: 'nats' },
        },
      ),
    [terms, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two latent levels: where the information goes"
      caption="A two-level generative model on the plane. The top latent $z_2 \sim \mathcal{N}(0, 1)$ sets an angle $\varphi = 2\pi\Phi(z_2)$ around a ring of radius 1.5; the lower latent $z_1 \mid z_2 \sim \mathcal{N}(\sin 3\varphi, 0.35^2)$ sets the radial offset $0.35\, z_1$, so the ring wobbles with three lobes; $x$ adds noise of standard deviation 0.1. Blue: ancestral samples. Ink curve: where the top level alone puts the data, with $z_1$ at its prior mean. Drag the handle on the outer circle to fix the angle (dashed orange ray); the orange points redraw only $z_1$ and the noise, so they spread radially along one ray. Drag the ink diamond to move the observation $x$. The bars split the ELBO at $x$ into its reconstruction term $\mathbb{E} \log p(x \mid z_1, z_2)$ and the two KL terms (drawn negative), computed on a $1601 \times 161$ grid with the exact top-down posterior $q(z_2 \mid x)\, q(z_1 \mid z_2, x)$, so the ELBO equals $\log p(x)$. The top level carries the angle and pays most of the KL; the lower level pays for the radial position, more when $x$ sits off the ink curve."
      controls={
        <>
          <NumberField
            label="samples"
            value={samples}
            onChange={(v) => set({ samples: Math.min(3000, Math.max(100, Math.round(v))) })}
            min={100}
            max={3000}
            step={100}
            integer
            ladder={[300, 600, 1500, 3000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: '$\\log p(x)$', value: formatNumber(terms.logEvidence, { digits: 3 }) },
        { label: 'KL top', value: formatNumber(terms.klTop, { digits: 3 }) },
        { label: 'KL lower', value: formatNumber(terms.klLower, { digits: 3 }) },
        { label: 'ELBO with $q(z_2 \\mid x) = p(z_2)$', value: formatNumber(terms.collapsedTop, { digits: 4 }) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[x, handle]}
              constrain={inBox(BOX, BOX)}
              constrainEach={(i) => (i === 1 ? onCircle([0, 0], HANDLE_RADIUS) : undefined)}
              onChange={(pts) => {
                const p = pts[0]
                const h = pts[1]
                if (p && (p[0] !== x[0] || p[1] !== x[1])) setX([p[0], p[1]])
                if (h) {
                  const a = Math.atan2(h[1], h[0])
                  setAngle(a < 0 ? a + 2 * Math.PI : a)
                }
              }}
              // The observation's handle is transparent, so the ink diamond under it shows.
              colour={(i) => (i === 0 ? 'transparent' : t.tab1)}
              labels={['observation x', 'top-level angle']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildTerms} />
      </div>
    </FigureFrame>
  )
}
