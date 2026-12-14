import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { pairing, twoViews, type Vec2, viewDirections } from '../_shared/two-views'

/** The half-length of the drawn directions and the radius of the handle's circle. */
const R = 3.2
const LIMIT = 7

const unit = (degrees: number): Vec2 => [Math.cos((degrees * Math.PI) / 180), Math.sin((degrees * Math.PI) / 180)]
const degreesOf = (w: readonly number[]) => (Math.atan2(w[1] ?? 0, w[0] ?? 1) * 180) / Math.PI
const axisLine = (w: Vec2) => ({ x: [-R * w[0], R * w[0]], y: [-R * w[1], R * w[1]] })

/** Standardise a projection for display. */
function standardise(v: readonly number[]): number[] {
  const m = v.reduce((a, b) => a + b, 0) / Math.max(v.length, 1)
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(v.length - 1, 1)) || 1
  return v.map((x) => (x - m) / sd)
}

/**
 * Two views of the same items sharing one factor, each with a larger nuisance of its own. The reader drags a direction
 * in view 1; the figure finds the view-2 direction that agrees with it best, and compares the reader's direction with the
 * first principal and the first canonical direction.
 */
export function TwoViewCca() {
  const t = useTokens()
  const { values, set } = useParams({ nuisance: 2, noise: 0.3, n: 300, angle: 70 })
  const { nuisance, noise, n, angle } = values

  const views = useMemo(() => twoViews({ n, nuisance, noise, seed: 1 }), [n, nuisance, noise])
  const dirs = useMemo(() => viewDirections(views), [views])
  const w = useMemo(() => unit(angle), [angle])
  const pair = useMemo(() => pairing(views, w), [views, w])

  const viewChart = useCallback(
    (fig: Figure, x: Vec2[], pcaDir: Vec2, ccaDir: Vec2, mine: Vec2, mineName: string) =>
      cartesian(
        [
          points([
            {
              name: 'items, coloured by the shared factor $s$',
              x: x.map((r) => r[0]),
              y: x.map((r) => r[1]),
              values: views.s,
              size: 4,
              opacity: 0.75,
              outline: false,
            },
          ]),
          lines([
            { name: 'first principal direction', ...axisLine(pcaDir), colour: t.tab3, width: 2, dash: 'dashed' },
            { name: 'first canonical direction', ...axisLine(ccaDir), colour: t.tab0, width: 2 },
            { name: mineName, ...axisLine(mine), colour: t.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'feature 1', limits: [-LIMIT, LIMIT] },
          y: { label: 'feature 2', limits: [-LIMIT, LIMIT] },
          aspect: 'equal',
        },
      ),
    [views, t],
  )

  const buildView1 = useCallback(
    (fig: Figure) => viewChart(fig, views.x1, dirs.pca1, dirs.cca1, w, 'your direction $w$'),
    [viewChart, views, dirs, w],
  )
  const buildView2 = useCallback(
    (fig: Figure) => viewChart(fig, views.x2, dirs.pca2, dirs.cca2, pair.partner, 'best partner of $w$'),
    [viewChart, views, dirs, pair],
  )
  const buildPair = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'items',
              x: standardise(pair.u),
              y: standardise(pair.v),
              values: views.s,
              size: 4,
              opacity: 0.75,
              outline: false,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'view 1 along $w$ (standardised)', limits: [-3.5, 3.5] },
          y: { label: 'view 2 along its partner', limits: [-3.5, 3.5] },
          aspect: 'equal',
        },
      ),
    [pair, views],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Agreement between views finds the shared factor"
      caption={`${n} items, each seen twice. A shared standard normal factor $s$ moves view 1 along the direction at 70° and view 2 along the direction at −30°. Each view also has a nuisance factor of its own, with standard deviation ${formatNumber(nuisance)}, moving view 1 along 20° and view 2 along 30°, and isotropic noise of standard deviation ${formatNumber(noise)}. Colour shows $s$. Left: view 1 with its first principal direction (dashed), its first canonical direction, and your direction $w$. Middle: view 2 with its own two directions and the direction that agrees best with $w$, found by least squares of the projection on $w$ against view 2. Right: each item's projections on the two paired directions; their correlation is the agreement. With a nuisance larger than the shared factor, the principal directions follow the nuisance. The canonical direction is the one most correlated across views; it is not the direction of $s$ but the direction that cancels the view's nuisance, so its projection recovers $s$. Drag the handle on view 1 to turn $w$ and watch the agreement peak at the canonical direction.`}
      controls={
        <>
          <NumberField
            label="direction of $w$ (degrees)"
            value={angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={180}
            step={1}
          />
          <NumberField
            label="nuisance standard deviation"
            value={nuisance}
            onChange={(v) => set({ nuisance: v })}
            min={0}
            max={4}
            step={0.1}
            ladder={[0, 0.5, 1, 2, 3]}
          />
          <NumberField
            label="noise standard deviation"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1.5}
            step={0.05}
            ladder={[0, 0.1, 0.3, 0.6, 1]}
          />
          <NumberField
            label="items"
            value={n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={1000}
            step={50}
            integer
            ladder={[100, 300, 1000]}
          />
        </>
      }
      readouts={[
        { label: 'agreement of $w$ with its partner', value: formatNumber(pair.agreement, { digits: 3 }) },
        { label: 'canonical correlation', value: formatNumber(dirs.rho, { digits: 3 }) },
        { label: '$|\\corr(w \\cdot x_1, s)|$', value: formatNumber(pair.shared, { digits: 3 }) },
        { label: '$|\\corr|$ with $s$, canonical', value: formatNumber(dirs.ccaShared, { digits: 3 }) },
        { label: '$|\\corr|$ with $s$, principal', value: formatNumber(dirs.pcaShared, { digits: 3 }) },
        { label: 'canonical direction', value: `${formatNumber(degreesOf(dirs.cca1), { digits: 1 })}°` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          square
          aspect={1}
          build={buildView1}
          overlay={
            <DraggablePoints
              points={[[R * w[0], R * w[1]]]}
              labels={['tip of your direction w']}
              colour={t.tab1}
              constrain={onCircle([0, 0], R)}
              onChange={(pts) => {
                const p = pts[0]
                if (p === undefined) return
                const a = degreesOf(p)
                set({ angle: Math.round(a < 0 ? a + 180 : a) })
              }}
            />
          }
        />
        <ResponsiveChart square aspect={1} build={buildView2} />
        <ResponsiveChart square aspect={1} build={buildPair} />
      </div>
    </FigureFrame>
  )
}
