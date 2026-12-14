import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { circle, TAU } from '../_shared/geometry'

const N = 150
const CLASSES = ['inner ring', 'outer ring']

/**
 * Two concentric rings are not separable by a straight line in (x, y), but in polar coordinates (θ, r) the radius alone
 * separates them, and the circle r = r* becomes a horizontal line.
 */
export function PolarFeatures() {
  const { values, set } = useParams({ noise: 0.2, cut: 1.4 })
  const { noise, cut } = values
  const tokens = useTokens()

  const data = useMemo(() => {
    const s = new Generator(keyFromPath(0, 'polar-rings'))
    const x: number[] = []
    const y: number[] = []
    const r: number[] = []
    const t: number[] = []
    const group: number[] = []
    for (let k = 0; k < 2; k++) {
      for (let i = 0; i < N; i++) {
        const radius = Math.max(0.02, (k === 0 ? 1 : 2) + noise * item(s.normal([])))
        const angle = item(s.uniform([], 0, TAU))
        x.push(radius * Math.cos(angle))
        y.push(radius * Math.sin(angle))
        r.push(radius)
        t.push(angle)
        group.push(k)
      }
    }
    return { x, y, r, t, group }
  }, [noise])

  const accuracy = useMemo(() => {
    let right = 0
    for (let i = 0; i < data.r.length; i++) if ((data.r[i] > cut ? 1 : 0) === data.group[i]) right++
    return right / data.r.length
  }, [data, cut])
  const ring = useMemo(() => circle(cut), [cut])
  // One point set per class, so each keeps its palette slot.
  const classes = useMemo(
    () =>
      CLASSES.map((name, k) => {
        const idx = data.group.flatMap((g, i) => (g === k ? [i] : []))
        return {
          name,
          x: idx.map((i) => data.x[i] ?? 0),
          y: idx.map((i) => data.y[i] ?? 0),
          t: idx.map((i) => data.t[i] ?? 0),
          r: idx.map((i) => data.r[i] ?? 0),
        }
      }),
    [data],
  )
  const colourOf = useCallback((k: number) => (k === 0 ? tokens.tab0 : tokens.tab1), [tokens])

  const buildCartesian = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(classes.map((c, k) => ({ name: c.name, x: c.x, y: c.y, colour: colourOf(k), size: 5 }))),
          lines([{ name: 'r = r*', x: ring.x, y: ring.y, colour: tokens.fg, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          title: 'Cartesian (x, y)',
          aspect: 'equal',
          x: { label: 'x', limits: [-3.2, 3.2] },
          y: { label: 'y', limits: [-3.2, 3.2] },
        },
      ),
    [classes, ring, colourOf, tokens],
  )

  const buildPolar = useCallback(
    (fig: Figure) =>
      cartesian([points(classes.map((c, k) => ({ name: c.name, x: c.t, y: c.r, colour: colourOf(k), size: 5 })))], {
        figure: fig,
        title: 'polar (θ, r)',
        legend: false,
        x: { label: 'θ (rad)', limits: [0, TAU] },
        y: { label: 'r', limits: [0, 3.2] },
      }),
    [classes, colourOf],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Polar features make rings separable"
      caption="Two classes of points lie on concentric rings of radius 1 and 2. Left: in Cartesian coordinates no straight line separates them. Right: the same points in polar coordinates, angle $\theta$ across and radius $r$ up. The classes now occupy two horizontal bands, and the horizontal line $r = r^*$ separates them; drag it. The dashed circle on the left is the same boundary. A linear classifier on the features $(r, \theta)$, or on $r$ alone, solves a problem that a linear classifier on $(x, y)$ cannot. Widen the rings to make them overlap."
      controls={
        <NumberField
          label="ring width (sd of r)"
          value={noise}
          onChange={(v) => set({ noise: v })}
          min={0.05}
          max={0.5}
          step={0.01}
        />
      }
      readouts={[
        { label: 'threshold r*', value: formatNumber(cut) },
        { label: 'accuracy of r > r* ⇒ outer', value: `${formatNumber(100 * accuracy)}%` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildCartesian} />
        <ResponsiveChart
          square
          build={buildPolar}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="y"
              value={cut}
              onChange={(v) => set({ cut: v })}
              min={0.2}
              max={3}
              step={0.01}
              label="r*"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
