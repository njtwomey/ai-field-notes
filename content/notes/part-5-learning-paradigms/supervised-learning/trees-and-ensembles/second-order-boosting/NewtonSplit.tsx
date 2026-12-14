import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { logLossDerivatives, MAX_ROUNDS, moonsMidBoost, newtonLeaf, newtonScan, splitAt } from '../_shared/second-order'

const FEATURES = [
  { value: '0', label: '$x_1$' },
  { value: '1', label: '$x_2$' },
] as const
type Feature = (typeof FEATURES)[number]['value']
const LIMITS: Record<Feature, [number, number]> = { '0': [-1.8, 2.8], '1': [-1.3, 1.8] }

/** One candidate split under the log loss: per-row gradients and Hessians, and the second-order gain of every threshold. */
export function NewtonSplit() {
  const t = useTokens()
  const { values, set } = useParams({
    rounds: 5,
    feature: '0' as Feature,
    lambda: 1,
    gamma: 0,
    minChildWeight: 0,
    exact: true as boolean,
    threshold: 0.5,
  })
  const { rounds, feature, lambda, gamma, minChildWeight, exact, threshold } = values
  const data = useMemo(() => moonsMidBoost(1), [])
  const xs = useMemo(() => data.x.map((r) => r[Number(feature)]), [data, feature])

  const stats = useMemo(() => {
    const d = logLossDerivatives(data.scores[rounds] ?? data.scores[0], data.y)
    // With every Hessian set to 1 the gain is the least-squares fit to the gradients: first-order boosting.
    const h = exact ? d.h : d.h.map(() => 1)
    return { g: d.g, h, scan: newtonScan(xs, d.g, h, lambda, minChildWeight) }
  }, [data, rounds, exact, xs, lambda, minChildWeight])

  const here = useMemo(() => {
    const s = splitAt(stats.scan, xs, threshold)
    return { ...s, gain: s.gain - gamma }
  }, [stats, xs, threshold, gamma])

  const best = useMemo(() => {
    let k = -1
    stats.scan.gains.forEach((v, i) => {
      if (!Number.isNaN(v) && (k < 0 || v > stats.scan.gains[k])) k = i
    })
    return k < 0 ? undefined : { threshold: stats.scan.thresholds[k], gain: stats.scan.gains[k] - gamma }
  }, [stats, gamma])

  const limits = LIMITS[feature]
  const byClass = useMemo(
    () =>
      [0, 1].map((c) => {
        const idx = data.y.flatMap((y, i) => (y === c ? [i] : []))
        return { x: idx.map((i) => xs[i]), y: idx.map((i) => stats.g[i]) }
      }),
    [data, xs, stats],
  )

  const buildRows = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: '$g$, class 0', ...byClass[0], colour: t.tab0, size: 5 },
            { name: '$g$, class 1', ...byClass[1], colour: t.tab1, size: 5 },
            { name: exact ? '$h = p(1 - p)$' : '$h = 1$ (first order)', x: xs, y: stats.h, colour: t.muted, size: 3 },
          ]),
          lines([
            { name: 'threshold', x: [threshold, threshold], y: [-1.1, 1.1], colour: t.fg, width: 1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: `feature ${FEATURES[Number(feature)].label}`, limits },
          y: { label: 'gradient $g$ and Hessian $h$', limits: [-1.1, 1.1] },
        },
      ),
    [byClass, xs, stats, threshold, feature, limits, exact, t],
  )

  const top = useMemo(() => {
    const finite = stats.scan.gains.filter((v) => !Number.isNaN(v))
    return finite.length ? Math.max(...finite) * 1.1 : 1
  }, [stats])
  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'gain $- \\gamma$',
              x: stats.scan.thresholds,
              y: stats.scan.gains.map((v) => v - gamma),
              colour: t.tab2,
              width: 2,
            },
            { name: 'zero', x: limits, y: [0, 0], colour: t.muted, width: 1, dash: 'dashed' },
          ]),
          points([
            {
              name: 'best split',
              x: best ? [best.threshold] : [],
              y: best ? [best.gain] : [],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'threshold', limits },
          y: { label: 'split gain', limits: [Math.min(-gamma * 1.1, -0.05 * top), top] },
        },
      ),
    [stats, gamma, best, limits, top, t],
  )

  const H = here.HL + here.HR
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Second-order split gain on the log loss"
      caption="Two hundred two-moons points, partway through boosting: omai's gradient boosting classifier has fitted the chosen number of depth-2 rounds, and the next tree's root split is being searched on one feature. Left: each row's gradient $g = p - y$ of the log loss (blue for class 0, orange for class 1) and its Hessian $h = p(1 - p)$ (grey), both from automatic differentiation of the loss, with the threshold as a dashed ink line. Right: the gain (green) $\frac{1}{2}[G_L^2/(H_L + \lambda) + G_R^2/(H_R + \lambda) - G^2/(H + \lambda)] - \gamma$ of every threshold, with the best split as an ink diamond. At round 0 every $p$ is the base rate, all Hessians equal 0.25 and the gain ranks splits as least squares on the gradients does. After a few rounds the confidently classified rows have small Hessians, and a split that isolates a few confidently wrong rows gains a large leaf value. Raising $\lambda$ or the minimum Hessian per leaf removes those spikes; $\gamma$ lowers the whole curve, and no split is made where it falls below zero. Untick the exact Hessians to see the first-order ranking. Drag the threshold line."
      controls={
        <>
          <NumberField
            label="rounds already fitted"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={0}
            max={MAX_ROUNDS}
            step={1}
            integer
          />
          <Choice label="feature" value={feature} options={FEATURES} onChange={(v) => set({ feature: v })} />
          <NumberField
            label="L2 penalty $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={10}
            step={0.1}
            ladder={[0, 0.1, 1, 10]}
          />
          <NumberField
            label="leaf penalty $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={5}
            step={0.05}
            ladder={[0, 0.5, 1, 5]}
          />
          <NumberField
            label="minimum Hessian per leaf"
            value={minChildWeight}
            onChange={(v) => set({ minChildWeight: v })}
            min={0}
            max={10}
            step={0.1}
            ladder={[0, 1, 5]}
          />
          <Toggle label="exact Hessians" value={exact} onChange={(v) => set({ exact: v })} />
        </>
      }
      readouts={[
        { label: '$G_L, H_L$', value: `${formatNumber(here.GL)}, ${formatNumber(here.HL)}` },
        { label: '$G_R, H_R$', value: `${formatNumber(here.GR)}, ${formatNumber(here.HR)}` },
        {
          label: 'leaf values $w_L, w_R$',
          value: `${formatNumber(newtonLeaf(here.GL, here.HL, lambda))}, ${formatNumber(newtonLeaf(here.GR, here.HR, lambda))}`,
        },
        { label: 'no split: $w$', value: formatNumber(newtonLeaf(here.GL + here.GR, H, lambda)) },
        { label: 'gain $- \\gamma$ here', value: Number.isNaN(here.gain) ? 'blocked' : formatNumber(here.gain) },
        { label: 'best threshold', value: best ? formatNumber(best.threshold) : 'none' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.2} build={buildRows} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 320}
          narrowAspect={1.2}
          build={buildGain}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={threshold}
              onChange={(v) => set({ threshold: v })}
              min={limits[0]}
              max={limits[1]}
              step={0.01}
              label="threshold"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
