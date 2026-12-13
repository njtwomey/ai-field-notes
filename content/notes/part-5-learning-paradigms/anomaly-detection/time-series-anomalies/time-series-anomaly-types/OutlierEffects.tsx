import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { outlierEffect, type OutlierType } from '../_shared/series-anomalies'

const N = 100
const SEED = 0
const Y_BOX: [number, number] = [-10, 15]
const E_BOX: [number, number] = [-10, 12]
const WIDE = 720 / 200
const NARROW = 340 / 200

const TYPES: { value: OutlierType; label: string }[] = [
  { value: 'additive', label: 'additive' },
  { value: 'innovational', label: 'innovational' },
  { value: 'level', label: 'level shift' },
  { value: 'temporary', label: 'temporary change' },
]

/**
 * One intervention of size ω at time t0 on an AR(1) series: the series with and without it (top) and the one-step
 * residuals e_t = y_t − φ y_(t−1) of the true model beside the innovations (bottom).
 */
export function OutlierEffects() {
  const t = useTokens()
  const { values, set } = useParams({ type: 'additive' as OutlierType, phi: 0.8, omega: 5, t0: 40, delta: 0.7 })
  const { type, phi, omega, t0, delta } = values
  const r = useMemo(() => outlierEffect(SEED, N, phi, type, t0, omega, delta), [phi, type, t0, omega, delta])
  const times = useMemo(() => r.x.map((_, i) => i), [r])
  const x0 = r.x[t0] ?? 0

  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'clean series $x$', x: times, y: r.x, colour: t.muted, width: 1 },
            { name: 'observed series $y$', x: times, y: r.y, colour: t.tab0, width: 1.5 },
          ]),
        ],
        {
          figure: fig,
          title: 'the series',
          x: { label: 'time $t$', limits: [0, N - 1] },
          y: { label: 'value', limits: Y_BOX },
        },
      ),
    [r, times, t],
  )
  const buildResidual = useCallback(
    (fig: Figure) => {
      const marks = [t0, t0 + 1].filter((i) => i < N)
      return cartesian(
        [
          lines([
            { name: 'innovations $\\varepsilon$', x: times, y: r.innovations, colour: t.muted, width: 1 },
            { name: 'residuals $e$', x: times, y: r.residuals, colour: t.tab1, width: 1.5 },
          ]),
          points([
            {
              name: '$e$ at $t_0$ and $t_0 + 1$',
              x: marks,
              y: marks.map((i) => r.residuals[i] ?? NaN),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'one-step residuals of the true AR(1) model',
          x: { label: 'time $t$', limits: [0, N - 1] },
          y: { label: 'residual', limits: E_BOX },
        },
      )
    },
    [r, times, t0, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How an intervention shows in the series and in the residuals"
      caption={`An AR(1) series $x_t = \\phi x_{t-1} + \\varepsilon_t$ with unit-variance innovations (grey) and one intervention of size $\\omega$ at $t_0$ (blue). Drag the handle to move the intervention in time and change its size. An additive outlier is one spike in the series and a spike followed by an echo $-\\phi\\omega$ in the residuals. An innovational outlier decays through the series but leaves one spike in the residuals. A level shift leaves a residual $\\omega(1 - \\phi)$ at every later step; a temporary change leaves $\\omega \\delta^{k-1}(\\delta - \\phi)$ at step $t_0 + k$. The readouts give the Yule–Walker estimate of $\\phi$ from the clean and the observed series.`}
      controls={
        <>
          <Choice label="intervention" value={type} options={TYPES} onChange={(v) => set({ type: v })} width="auto" />
          <NumberField
            label="AR coefficient $\phi$"
            value={phi}
            onChange={(v) => set({ phi: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
            ladder={[0.5, 0.8, 0.95]}
          />
          <NumberField
            label="size $\omega$"
            value={omega}
            onChange={(v) => set({ omega: v })}
            min={-10}
            max={10}
            step={0.5}
            ladder={[3, 5, 8]}
          />
          <NumberField
            label="decay $\delta$ (temporary change)"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0}
            max={0.99}
            step={0.05}
            disabled={type !== 'temporary'}
          />
        </>
      }
      readouts={[
        { label: '$e$ at $t_0$', value: formatNumber(r.residuals[t0] ?? NaN) },
        { label: '$e$ at $t_0 + 1$', value: formatNumber(r.residuals[t0 + 1] ?? NaN) },
        { label: '$\\hat{\\phi}$ from the clean series', value: formatNumber(r.phiClean) },
        { label: '$\\hat{\\phi}$ from the observed series', value: formatNumber(r.phiContaminated) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={WIDE}
          narrowAspect={NARROW}
          build={buildSeries}
          overlay={
            <DraggablePoints
              points={[[t0, x0 + omega]]}
              onChange={(ps) => {
                const p = ps[0]
                if (!p) return
                const at = Math.max(5, Math.min(N - 10, Math.round(p[0])))
                set({ t0: at, omega: Math.round((p[1] - (r.x[at] ?? 0)) * 10) / 10 })
              }}
              constrain={inBox([5, N - 10], [Y_BOX[0] + 0.5, Y_BOX[1] - 0.5])}
              colour={t.tab3}
              labels={['intervention at t0']}
            />
          }
        />
        <ResponsiveChart aspect={WIDE} narrowAspect={NARROW} build={buildResidual} />
      </div>
    </FigureFrame>
  )
}
