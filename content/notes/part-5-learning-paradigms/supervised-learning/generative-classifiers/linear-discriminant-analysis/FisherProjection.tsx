import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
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
import { fisherSample, type P2, projectOnto } from '../_shared/fisher'

const LIM = 4
const ARM = 2.4
const deg = (r: number) => (r * 180) / Math.PI

/** Fisher's view of LDA: project two classes onto a draggable direction and watch the projected classes separate. */
export function FisherProjection() {
  const { values: s, set } = useParams({ n: 60, sample: 1, angle: Math.atan2(1, 2) })
  const t = useTokens()
  const sample = useMemo(() => fisherSample(s.n, s.sample), [s.n, s.sample])
  const w: P2 = [Math.cos(s.angle), Math.sin(s.angle)]
  const proj = useMemo(() => projectOnto(sample, [Math.cos(s.angle), Math.sin(s.angle)]), [sample, s.angle])
  const best = useMemo(() => projectOnto(sample, sample.fisher), [sample])
  const [cx, cy] = sample.centre
  const handle: P2 = [cx + ARM * w[0], cy + ARM * w[1]]

  const buildPlane = useCallback(
    (fig: Figure) => {
      const along = (d: P2, r: number) => ({ x: [cx - r * d[0], cx + r * d[0]], y: [cy - r * d[1], cy + r * d[1]] })
      const [m0, m1] = sample.means
      const diff: P2 = [m1[0] - m0[0], m1[1] - m0[1]]
      const dl = Math.hypot(diff[0], diff[1])
      const byClass = [0, 1].map((c) => sample.x.filter((_, i) => sample.y[i] === c))
      return cartesian(
        [
          lines([
            {
              name: 'projection direction w',
              ...along([Math.cos(s.angle), Math.sin(s.angle)], 6),
              colour: t.fg,
              width: 2,
            },
            { name: "Fisher's direction", ...along(sample.fisher, 6), colour: t.tab2, dash: 'dashed' },
            { name: 'difference of means', ...along([diff[0] / dl, diff[1] / dl], 6), colour: t.muted, dash: 'dotted' },
          ]),
          points([
            {
              name: 'class 0',
              x: byClass[0].map((p) => p[0]),
              y: byClass[0].map((p) => p[1]),
              colour: t.tab0,
              size: 5,
            },
            {
              name: 'class 1',
              x: byClass[1].map((p) => p[0]),
              y: byClass[1].map((p) => p[1]),
              colour: t.tab1,
              symbol: 'rect',
              size: 5,
            },
            {
              name: 'class means',
              x: [m0[0], m1[0]],
              y: [m0[1], m1[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 14,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [cx - LIM, cx + LIM] },
          y: { label: 'x₂', limits: [cy - LIM, cy + LIM] },
        },
      )
    },
    [sample, s.angle, cx, cy, t],
  )

  const buildProjection = useCallback(
    (fig: Figure) => {
      const all = [...proj.z0, ...proj.z1]
      const lo = Math.min(...all)
      const hi = Math.max(...all)
      const bins = Array.from({ length: 29 }, (_, i) => lo + ((hi - lo) * i) / 28)
      return cartesian(
        [
          histogram(proj.z0, { bins, name: 'class 0', colour: t.tab0, opacity: 0.6 }),
          histogram(proj.z1, { bins, name: 'class 1', colour: t.tab1, opacity: 0.6 }),
        ],
        { figure: fig, x: { label: 'z = wᵀ(x − centre)' }, y: { label: 'count' } },
      )
    },
    [proj, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fisher's criterion: the direction that separates the projected classes"
      caption="Two Gaussian classes with a shared covariance (the worked example: true means (0, 0) and (2, 1), correlation 0.5). Drag the handle around the circle to turn the direction $\wvec$; the right panel shows the two classes projected onto it. Separation is the distance between the projected class means in units of the projected within-class standard deviation, whose square is Fisher's criterion up to a constant. It peaks at Fisher's direction (dashed), found by omai's linear discriminant, which is not the direction of the difference of means (dotted): the correlation tilts it towards the horizontal."
      controls={
        <>
          <NumberField
            label="points per class"
            value={s.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={500}
            step={1}
            integer
            ladder={[10, 30, 60, 200, 500]}
          />
          <NumberField
            label="sample"
            value={s.sample}
            onChange={(v) => set({ sample: v })}
            min={1}
            max={99}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'angle of w', value: `${formatNumber(deg(s.angle))}°` },
        { label: 'separation along w', value: formatNumber(proj.separation) },
        { label: "separation along Fisher's direction", value: formatNumber(best.separation) },
        { label: 'training error at the midpoint', value: formatNumber(proj.error) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="min-w-0">
          <ResponsiveChart
            square
            build={buildPlane}
            overlay={
              <DraggablePoints
                points={[handle]}
                labels={['direction w']}
                colour={t.tab3}
                constrain={onCircle([cx, cy], ARM)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ angle: Math.atan2(p[1] - cy, p[0] - cx) })
                }}
              />
            }
          />
        </div>
        <div className="min-w-0">
          <ResponsiveChart square build={buildProjection} />
        </div>
      </div>
    </FigureFrame>
  )
}
