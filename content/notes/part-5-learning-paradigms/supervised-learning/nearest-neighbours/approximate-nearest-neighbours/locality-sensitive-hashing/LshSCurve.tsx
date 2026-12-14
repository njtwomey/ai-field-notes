import { useCallback } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const ANGLES = toFlat(linspace(0, 180, 181))
const X_RANGE: [number, number] = [0, 180]
const Y_RANGE: [number, number] = [0, 1]

/** Probability that a pair at angle θ (degrees) shares a bucket in at least one of L tables of k random-hyperplane bits. */
const retrieve = (theta: number, k: number, L: number) => 1 - (1 - (1 - theta / 180) ** k) ** L

/** The S-curve of random-hyperplane LSH: AND over k bits, OR over L tables. */
export function LshSCurve() {
  const t = useTokens()
  const { values, set } = useParams({ k: 10, L: 20, near: 30, far: 90 })
  const { k, L, near, far } = values

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'one hash', x: ANGLES, y: ANGLES.map((a) => 1 - a / 180), colour: t.muted, dash: 'dashed' },
            {
              name: `$k$ = ${k}, $L = 1$`,
              x: ANGLES,
              y: ANGLES.map((a) => retrieve(a, k, 1)),
              colour: t.tab1,
              width: 2,
            },
            {
              name: `$k$ = ${k}, $L$ = ${L}`,
              x: ANGLES,
              y: ANGLES.map((a) => retrieve(a, k, L)),
              colour: t.tab0,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'angle $\\theta$ between query and point (degrees)', limits: X_RANGE },
          y: { label: 'probability of retrieval', limits: Y_RANGE },
        },
      ),
    [k, L, t],
  )
  const p1 = 1 - near / 180
  const p2 = 1 - far / 180
  const rho = p1 > p2 && p2 > 0 && p1 < 1 ? Math.log(1 / p1) / Math.log(1 / p2) : NaN
  // Where p^k = 1/L the retrieval probability is 1 - (1 - 1/L)^L, at least 1 - 1/e: the knee of the S-curve.
  const threshold = 180 * (1 - (1 / L) ** (1 / k))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Locality-sensitive hashing: amplification by AND and OR"
      caption="Random-hyperplane hashing: one bit collides for a pair at angle $\theta$ with probability $1 - \theta/180°$. A key of $k$ bits (AND) collides with probability $(1 - \theta/180°)^k$; $L$ independent tables (OR) retrieve the pair with probability $1 - (1 - (1 - \theta/180°)^k)^L$. Raising $k$ moves the S-curve left and makes it steeper; raising $L$ moves it right. Drag the near and far lines to set the angles a query must separate."
      controls={
        <>
          <NumberField
            label="bits per key $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
          <NumberField
            label="tables $L$"
            value={L}
            onChange={(v) => set({ L: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="near angle (°)"
            value={near}
            onChange={(v) => set({ near: v })}
            min={0}
            max={180}
            step={1}
          />
          <NumberField label="far angle (°)" value={far} onChange={(v) => set({ far: v })} min={0} max={180} step={1} />
        </>
      }
      readouts={[
        { label: 'P(retrieve near)', value: formatNumber(retrieve(near, k, L)) },
        { label: 'P(retrieve far)', value: formatNumber(retrieve(far, k, L)) },
        { label: '$\\rho = \\ln(1/p_1)/\\ln(1/p_2)$', value: Number.isFinite(rho) ? formatNumber(rho) : '–' },
        { label: 'knee where $p^k = 1/L$ (°)', value: formatNumber(threshold) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.3}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={near}
              onChange={(v) => set({ near: v })}
              min={0}
              max={180}
              step={1}
              label="near"
            />
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={far}
              onChange={(v) => set({ far: v })}
              min={0}
              max={180}
              step={1}
              label="far"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
