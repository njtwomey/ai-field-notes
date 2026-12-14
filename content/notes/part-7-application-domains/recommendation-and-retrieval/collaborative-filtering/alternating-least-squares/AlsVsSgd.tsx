import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { history, makeRatings, rmse, type Factors } from '../_shared/mf'

const DATA = makeRatings()
const STEPS = 30
const SWEEPS = Array.from({ length: STEPS + 1 }, (_, t) => t)

/** Regularised objective: squared error on observed ratings plus λ times the squared Frobenius norms. */
function objective(f: Factors, lambda: number) {
  const fit = rmse(DATA, f, DATA.train) ** 2 * DATA.train.length
  const norm = [...f.W, ...f.V].reduce((s, x) => s + x.reduce((a, b) => a + b * b, 0), 0)
  return fit + lambda * norm
}

/** The top of a [0, auto] axis, held: it only grows while the settings change. */
function useHeldTop(values: readonly number[]): number {
  const fit = niceRange([0, Math.max(1e-9, ...values.filter(Number.isFinite)) * 1.04])[1]
  const [held, setHeld] = useState(fit)
  if (fit > held) setHeld(fit)
  return Math.max(held, fit)
}

/** ALS against SGD on the same objective, sweep by sweep. */
export function AlsVsSgd() {
  const t = useTokens()
  const { values, set } = useParams({ lambda: 1, lr: 0.03, sweep: 5 })
  const { lambda, lr, sweep } = values

  const curves = useMemo(
    () => ({
      als: history(DATA, 3, lambda, STEPS, 'als').map((f) => objective(f, lambda)),
      sgd: history(DATA, 3, lambda, STEPS, 'sgd', lr).map((f) => objective(f, lambda)),
    }),
    [lambda, lr],
  )

  const top = useHeldTop([...curves.als, ...curves.sgd])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'ALS', x: SWEEPS, y: curves.als, colour: t.tab0, width: 2 },
            { name: 'SGD', x: SWEEPS, y: curves.sgd, colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sweep (ALS) or epoch (SGD)', limits: [0, STEPS] },
          y: { label: 'regularised objective', limits: [0, top] },
        },
      ),
    [curves, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ALS against SGD"
      caption="Both methods minimise the same regularised squared error for a rank-3 factorisation of a small ratings matrix. An ALS sweep solves every user's and then every item's ridge regression exactly, so the objective never increases. An SGD epoch takes one small step per rating; its progress depends on the step size. A small step converges slowly from the small random start; a large step gets close quickly but a fixed step keeps it bouncing slightly above the minimum. Step through sweeps with the sweep field, or drag the line labelled sweep."
      controls={
        <>
          <NumberField
            label="regularisation $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.05}
            max={4}
            step={0.05}
          />
          <NumberField
            label="SGD step size $\eta$"
            value={lr}
            onChange={(v) => set({ lr: v })}
            min={0.005}
            max={0.3}
            step={0.005}
            format={(v) => v.toFixed(3)}
          />
          <NumberField
            label="sweep"
            value={sweep}
            onChange={(v) => set({ sweep: v })}
            min={0}
            max={STEPS}
            step={1}
            integer
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'ALS objective', value: formatNumber(curves.als[sweep]) },
        { label: 'SGD objective', value: formatNumber(curves.sgd[sweep]) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={sweep}
            onChange={(x) => set({ sweep: Math.min(STEPS, Math.max(0, Math.round(x))) })}
            min={0}
            max={STEPS}
            step={1}
            label="sweep"
          />
        }
      />
    </FigureFrame>
  )
}
