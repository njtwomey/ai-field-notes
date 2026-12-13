import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { history, makeRatings, predict, rmse } from '../_shared/mf'

const DATA = makeRatings()
const STEPS = 20
const USERS = Array.from({ length: DATA.users }, (_, u) => u + 1)
const ITEMS = Array.from({ length: DATA.items }, (_, i) => i + 1)
const TRAIN_X = DATA.train.map((t) => t[1] + 1)
const TRAIN_Y = DATA.train.map((t) => t[0] + 1)
const TEST_X = DATA.test.map((t) => t[1] + 1)
const TEST_Y = DATA.test.map((t) => t[0] + 1)
const SWEEPS = Array.from({ length: STEPS + 1 }, (_, t) => t)

/** The top of a [0, auto] axis, held: it only grows while the settings change. */
function useHeldTop(values: readonly number[]): number {
  const fit = niceRange([0, Math.max(1e-9, ...values.filter(Number.isFinite)) * 1.04])[1]
  const [held, setHeld] = useState(fit)
  if (fit > held) setHeld(fit)
  return Math.max(held, fit)
}

/** Matrix factorisation of a small ratings matrix by ALS: rank, regularisation and the number of sweeps. */
export function MfFigure() {
  const t = useTokens()
  const { values, set } = useParams({ rank: 2, lambda: 1, sweep: STEPS })
  const { rank, lambda, sweep } = values

  const hist = useMemo(() => history(DATA, rank, lambda, STEPS), [rank, lambda])
  const curves = useMemo(
    () => ({
      train: hist.map((f) => rmse(DATA, f, DATA.train)),
      test: hist.map((f) => rmse(DATA, f, DATA.test)),
    }),
    [hist],
  )
  const f = hist[sweep]
  // Rows are users (row 0 at the bottom, user 1), columns items.
  const surface = useMemo(
    () =>
      heatmap(
        USERS.map((_, u) => ITEMS.map((_, i) => predict(DATA, f.W[u], f.V[i]))),
        {
          x: [1, DATA.items],
          y: [1, DATA.users],
          smooth: 'cells',
          ramp: palette.sequential,
          range: [1, 5],
          label: 'predicted rating',
        },
      ),
    [f],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            { name: 'training rating', x: TRAIN_X, y: TRAIN_Y, colour: t.fg, size: 6 },
            { name: 'held-out rating', x: TEST_X, y: TEST_Y, colour: t.fg, symbol: 'triangle', size: 8 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'item', limits: [0.5, DATA.items + 0.5] },
          y: { label: 'user', limits: [0.5, DATA.users + 0.5] },
        },
      ),
    [surface, t],
  )

  const top = useHeldTop([...curves.train, ...curves.test])
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training RMSE', x: SWEEPS, y: curves.train, colour: t.tab0, width: 2 },
            { name: 'held-out RMSE', x: SWEEPS, y: curves.test, colour: t.tab1, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'ALS sweep', limits: [0, STEPS] }, y: { label: 'RMSE', limits: [0, top] } },
      ),
    [curves, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Filling in a ratings matrix"
      caption="Twelve users rate sixteen items on a 1–5 scale. The true ratings come from two hidden taste dimensions plus noise. Markers show which ratings were used for training and which were held out; every other cell is predicted by $\hat{r}$ = mean + $w_u \cdot v_i$. Step through ALS sweeps with the arrows. Rank 1 underfits; a high rank with little regularisation fits the training ratings closely and predicts the held-out ones worse. A large $\lambda$ shrinks every prediction towards the mean."
      controls={
        <>
          <NumberField
            label="latent dimensions $d$"
            value={rank}
            onChange={(v) => set({ rank: v })}
            min={1}
            max={5}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="regularisation $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.05}
            max={4}
            step={0.05}
          />
          <NumberField
            label="ALS sweeps"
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
        { label: 'training RMSE', value: formatNumber(curves.train[sweep]) },
        { label: 'held-out RMSE', value: formatNumber(curves.test[sweep]) },
        { label: 'observed cells', value: `${DATA.train.length + DATA.test.length} of ${DATA.users * DATA.items}` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart aspect={430 / 320} build={buildMatrix} />
        <ResponsiveChart aspect={290 / 320} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
