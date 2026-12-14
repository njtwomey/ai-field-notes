import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { thresholdingCurves } from '../_shared/adaptiveLasso'

const RANGE = 5

/** The one-coefficient estimate of each penalty against the least-squares value z, with a draggable λ. */
export function Thresholding() {
  const t = useTokens()
  const { values, set } = useParams({ lambda: 1, a: 3.7, gamma: 3, nu: 1 })
  const c = useMemo(
    () => thresholdingCurves(values.lambda, values.a, values.gamma, values.nu, RANGE),
    [values.lambda, values.a, values.gamma, values.nu],
  )
  const at = (series: number[], z: number) => series[Math.round(((z + RANGE) / (2 * RANGE)) * (c.z.length - 1))]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'least squares $\\hat{w} = z$',
              x: [-RANGE, RANGE],
              y: [-RANGE, RANGE],
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'lasso (soft)', x: c.z, y: c.lasso, colour: t.tab0 },
            { name: 'adaptive lasso', x: c.z, y: c.adaptive, colour: t.tab1 },
            { name: 'SCAD', x: c.z, y: c.scad, colour: t.tab2 },
            { name: 'MCP', x: c.z, y: c.mcp, colour: t.tab3, dash: 'dashed' },
            { name: 'hard threshold (best subset)', x: c.z, y: c.hard, colour: t.tab4, width: 1 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'least-squares coefficient $z$', limits: [0, RANGE] },
          y: { label: 'penalised estimate $\\hat{w}$', limits: [0, RANGE] },
        },
      ),
    [c, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Thresholding functions"
      caption="With orthonormal columns each coefficient is estimated on its own: the penalised estimate is a function of its least-squares value $z$. Drag the vertical line to move $\lambda$, the point below which the lasso, SCAD and MCP return exactly zero. The lasso subtracts $\lambda$ from every coefficient, however large. SCAD and MCP subtract less as $z$ grows and return $z$ itself beyond $a\lambda$ and $\gamma\lambda$. The adaptive lasso subtracts $\lambda/|z|^\nu$, which vanishes for large $z$. Hard thresholding, the one-coefficient form of best-subset selection, keeps $z$ unchanged or sets it to zero. The curves are odd functions; only $z \ge 0$ is drawn."
      controls={
        <>
          <NumberField
            label="penalty $\lambda$"
            value={values.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.1}
            max={3}
            step={0.05}
          />
          <NumberField
            label="SCAD $a$"
            value={values.a}
            onChange={(v) => set({ a: v })}
            min={2.1}
            max={10}
            step={0.1}
          />
          <NumberField
            label="MCP $\gamma$"
            value={values.gamma}
            onChange={(v) => set({ gamma: v })}
            min={1.1}
            max={10}
            step={0.1}
          />
          <NumberField
            label="adaptive exponent $\nu$"
            value={values.nu}
            onChange={(v) => set({ nu: v })}
            min={0.25}
            max={3}
            step={0.25}
          />
        </>
      }
      readouts={[
        { label: 'at $z = 3$: lasso', value: formatNumber(at(c.lasso, 3)) },
        { label: 'adaptive', value: formatNumber(at(c.adaptive, 3)) },
        { label: 'SCAD', value: formatNumber(at(c.scad, 3)) },
        { label: 'MCP', value: formatNumber(at(c.mcp, 3)) },
        { label: 'adaptive zero below $z$ =', value: formatNumber(values.lambda ** (1 / (1 + values.nu))) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab5}
              axis="x"
              value={values.lambda}
              onChange={(x) => set({ lambda: Math.min(3, Math.max(0.1, Math.round(x / 0.05) * 0.05)) })}
              min={0.1}
              max={3}
              label="$\lambda$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
