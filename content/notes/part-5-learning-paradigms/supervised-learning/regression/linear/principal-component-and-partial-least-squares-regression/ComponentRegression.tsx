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
import { componentStudy, firstDirections } from '../_shared/componentRegression'

const RADIUS = 2
const RANGE: [number, number] = [-3, 3]

/** A segment through the origin along a unit direction, half-length 2.8. */
const through = (v: number[]) => ({ x: [-2.8 * v[0], 2.8 * v[0]], y: [-2.8 * v[1], 2.8 * v[1]] })

/**
 * Left: two collinear features; the first PCR direction is fixed by the inputs, the first PLS direction turns with the
 * true coefficients. Right: fresh-data error against model size for PCR, PLS and ridge on ten collinear features.
 */
export function ComponentRegression() {
  const t = useTokens()
  const { values, set } = useParams({ angle: 100, direction: 5, n: 50, noise: 1 })
  const w = useMemo((): [number, number] => {
    const theta = (values.angle * Math.PI) / 180
    return [RADIUS * Math.cos(theta), RADIUS * Math.sin(theta)]
  }, [values.angle])
  const toy = useMemo(() => firstDirections(w, 60, 0.5, 0), [w])
  const study = useMemo(
    () => componentStudy(values.direction, values.n, values.noise, 0),
    [values.direction, values.n, values.noise],
  )
  const angleBetween = (v: number[]) =>
    (Math.acos(Math.min(1, Math.abs(v[0] * w[0] + v[1] * w[1]) / RADIUS)) * 180) / Math.PI

  const buildToy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'inputs $\\mathbf{x}_i$',
              x: toy.x.map((r) => r[0]),
              y: toy.x.map((r) => r[1]),
              colour: t.muted,
              size: 4,
            },
          ]),
          lines([
            { name: 'first PCR direction', ...through(toy.pcr), colour: t.tab0 },
            { name: 'first PLS direction', ...through(toy.pls), colour: t.tab1 },
            { name: 'true coefficients $\\mathbf{w}$', x: [0, w[0]], y: [0, w[1]], colour: t.fg, dash: 'dashed' },
          ]),
          points([
            {
              x: [w[0]],
              y: [w[1]],
              symbol: 'none',
              labels: ['$\\mathbf{w}$'],
              labelOffset: [8, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: RANGE }, y: { label: '$x_2$', limits: RANGE } },
      ),
    [toy, w, t],
  )

  const buildStudy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'PCR', x: study.components, y: study.pcr, colour: t.tab0 },
            { name: 'PLS', x: study.components, y: study.pls, colour: t.tab1 },
            { name: 'ridge (against its degrees of freedom)', x: study.ridgeDf, y: study.ridge, colour: t.tab2 },
            {
              name: 'noise floor $\\sigma^2$',
              x: [0, 10],
              y: [study.floor, study.floor],
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
          points([
            { x: study.components, y: study.pcr, colour: t.tab0, size: 5 },
            { x: study.components, y: study.pls, colour: t.tab1, size: 5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'components $k$ (ridge: degrees of freedom)', limits: [0, 10] },
          y: { label: 'error on fresh data', scale: 'log' },
        },
      ),
    [study, t],
  )

  const best = (v: number[]) => v.indexOf(Math.min(...v))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Directions of variance against directions of covariance"
      caption="Left: 60 inputs (grey) from two features with variances 1 and 0.15 along their principal axes. Drag the dot $\mathbf{w}$ around its circle to change the true coefficients (dashed ink) of $y = \mathbf{w}^\top \mathbf{x}$ + noise. The first principal-component direction (blue) depends only on the inputs and does not move. The first PLS direction (orange) is proportional to $\mathbf{X}^\top \mathbf{y}$, about $\Sigma \mathbf{w}$, so it turns towards $\mathbf{w}$ but stays pulled towards the axis of large variance. Right: ten features with variances 10, 5, 2.5, …; all the signal lies along one principal direction, chosen by the field. PCR (blue) needs every component up to that direction before its error drops; PLS (orange) finds it with fewer components; ridge (green), plotted against its degrees of freedom, shrinks smoothly instead of cutting. The dashed grey line is the noise floor."
      controls={
        <>
          <NumberField
            label="angle of $\mathbf{w}$ (degrees)"
            integer
            value={values.angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={359}
            step={1}
          />
          <NumberField
            label="signal on principal direction"
            integer
            value={values.direction}
            onChange={(v) => set({ direction: v })}
            min={1}
            max={10}
            step={1}
          />
          <NumberField
            label="training rows $n$"
            integer
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={15}
            max={500}
            step={1}
            ladder={[20, 50, 100, 200, 500]}
          />
          <NumberField
            label="noise $\sigma$"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={3}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'angle PCR–w', value: `${formatNumber(angleBetween(toy.pcr))}°` },
        { label: 'angle PLS–w', value: `${formatNumber(angleBetween(toy.pls))}°` },
        { label: 'PCR best k', value: `${best(study.pcr)} (error ${formatNumber(Math.min(...study.pcr))})` },
        { label: 'PLS best k', value: `${best(study.pls)} (error ${formatNumber(Math.min(...study.pls))})` },
        {
          label: 'ridge best df',
          value: `${formatNumber(study.ridgeDf[best(study.ridge)])} (error ${formatNumber(Math.min(...study.ridge))})`,
        },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)]">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildToy}
          overlay={
            <DraggablePoints
              points={[w]}
              labels={['true coefficients w']}
              colour={t.tab3}
              constrain={onCircle([0, 0], RADIUS)}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ angle: Math.round(((Math.atan2(q[1], q[0]) * 180) / Math.PI + 360) % 360) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={460 / 320} build={buildStudy} />
      </div>
    </FigureFrame>
  )
}
