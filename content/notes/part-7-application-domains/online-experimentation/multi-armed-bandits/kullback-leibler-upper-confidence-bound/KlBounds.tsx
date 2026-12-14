import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { klBernoulli, klUpper } from '../_shared/bandits'
import { linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(0.0005, 0.9995, 400))
const COUNTS = Array.from({ length: 200 }, (_, i) => i + 1)

/** Hoeffding index p + √(ℓ / 2n): the q where the quadratic 2n(q − p)² reaches the level ℓ. */
const hoeffding = (p: number, n: number, level: number) => p + Math.sqrt(level / (2 * n))

/**
 * The two confidence bounds as level sets: n kl(p̂, q) against its Pinsker lower bound 2n(q − p̂)², and the level ℓ that
 * both must stay under. The sample mean and the level are draggable. A second chart shows both indices against n.
 */
export function KlBounds() {
  const t = useTokens()
  const { values, set } = useParams({ p: 0.1, n: 20, level: Math.round(Math.log(1000) * 100) / 100 })
  const { p: pv, n: nv, level: lv } = values
  const kl = klUpper(pv, nv, lv)
  const hf = hoeffding(pv, nv, lv)
  const yTop = 3 * lv

  const divergence = useMemo(
    () => ({
      kl: GRID.map((q) => nv * klBernoulli(pv, q)),
      quad: GRID.map((q) => 2 * nv * (q - pv) ** 2),
    }),
    [pv, nv],
  )
  const buildLevels = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$n\\,\\mathrm{kl}(\\hat{p}, q)$', x: GRID, y: divergence.kl, colour: t.tab2, width: 2 },
            { name: '$2n (q - \\hat{p})^2$, Hoeffding', x: GRID, y: divergence.quad, colour: t.tab0, width: 2 },
          ]),
          points([
            { name: 'indices', x: [kl, Math.min(hf, 1.2)], y: [lv, lv], colour: t.fg, symbol: 'diamond', size: 10 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'candidate mean $q$', limits: [0, 1] },
          y: { label: 'divergence', limits: [0, yTop] },
        },
      ),
    [divergence, kl, hf, lv, yTop, t],
  )

  const byCount = useMemo(
    () => ({
      kl: COUNTS.map((c) => klUpper(pv, c, lv)),
      hoeffding: COUNTS.map((c) => Math.min(hoeffding(pv, c, lv), 2)),
    }),
    [pv, lv],
  )
  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'KL-UCB index', x: COUNTS, y: byCount.kl, colour: t.tab2, width: 2 },
            { name: 'Hoeffding index', x: COUNTS, y: byCount.hoeffding, colour: t.tab0, width: 2 },
            { name: 'sample mean $\\hat{p}$', x: [1, 200], y: [pv, pv], colour: t.muted, width: 1, opacity: 0.7 },
          ]),
        ],
        { figure: fig, x: { label: 'pulls $n$', limits: [1, 200] }, y: { label: 'upper bound', limits: [0, 1.2] } },
      ),
    [byCount, pv, t],
  )

  const snap = (v: number, step: number, lo: number, hi: number) =>
    Math.min(hi, Math.max(lo, Number((Math.round(v / step) * step).toFixed(4))))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hoeffding and KL confidence bounds"
      caption="Left: an arm with sample mean $\hat{p}$ after $n$ pulls. A candidate mean $q$ is kept in the confidence set while the divergence $n\,\mathrm{kl}(\hat{p}, q)$ is below the level $\ell$ (the horizontal line; drag it). The KL-UCB index is where the green curve crosses the line. Hoeffding's interval uses the blue parabola $2n(q - \hat{p})^2$, which lies below the KL curve everywhere (Pinsker's inequality), so it crosses later and gives a wider interval; diamonds mark both crossings. Drag $\hat{p}$ (the vertical line) towards 0 or 1: the KL curve steepens and the KL bound becomes much tighter, while the parabola does not change shape. Right: both indices as the number of pulls grows."
      controls={
        <>
          <NumberField
            label="sample mean $\hat{p}$"
            value={pv}
            onChange={(v) => set({ p: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="pulls $n$"
            value={nv}
            onChange={(v) => set({ n: v })}
            min={1}
            max={200}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="level $\ell$ ($\ln t$: $\ln 1000 \approx 6.91$)"
            value={lv}
            onChange={(v) => set({ level: v })}
            min={0.5}
            max={12}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'KL-UCB index', value: formatNumber(kl) },
        { label: 'Hoeffding index', value: formatNumber(hf) },
        { label: 'width ratio, Hoeffding / KL', value: formatNumber((hf - pv) / Math.max(kl - pv, 1e-9)) },
        { label: 'level as rounds $t = e^{\\ell}$', value: formatNumber(Math.exp(lv)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildLevels}
          overlay={
            <>
              <DraggableLine
                colour={t.tab1}
                axis="x"
                value={pv}
                onChange={(x) => set({ p: snap(x, 0.01, 0.01, 0.99) })}
                min={0.01}
                max={0.99}
                step={0.01}
                label="$\hat{p}$"
              />
              <DraggableLine
                colour={t.tab1}
                axis="y"
                value={lv}
                onChange={(y) => set({ level: snap(y, 0.01, 0.5, 12) })}
                min={0.5}
                max={12}
                step={0.01}
                label="level $\ell$"
              />
            </>
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildCounts} />
      </div>
    </FigureFrame>
  )
}
