import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Readouts, ResponsiveChart, useTokens, type ReadoutItem } from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from './format'

export type ElboPanelProps = {
  /** The ELBO at each recorded step (noisy for stochastic VI). */
  elbo: ArrayLike<number>
  /** Step number of each value (default 0, 1, …). */
  steps?: ArrayLike<number>
  /** log p(x) when it is known: the ELBO's ceiling, and the gap is KL(q ‖ p). */
  logEvidence?: number
  /** Extra traces over the same steps, e.g. a low-noise ELBO estimate beside the optimiser's noisy one. */
  extra?: readonly { name: string; y: ArrayLike<number> }[]
  /** A marker at this step, e.g. a player's position. */
  at?: number
}

const f4 = (v: number) => formatValue(Number(v.toPrecision(4)))

/**
 * An ELBO trace: the lower bound against the step, with log p(x) as its ceiling when known, so the gap is the reverse
 * divergence KL(q ‖ p). Coordinate ascent rises monotonically; stochastic VI is noisy, so pass a low-noise estimate in
 * `extra`. The readouts sit under the chart.
 */
export function ElboPanel({ elbo, steps, logEvidence, extra, at }: ElboPanelProps) {
  const t = useTokens()
  const { x, y } = useMemo(() => {
    const y = Array.from(elbo)
    return { y, x: steps ? Array.from(steps) : y.map((_, i) => i) }
  }, [elbo, steps])
  const current =
    at === undefined || x.length === 0
      ? -1
      : Math.max(
          0,
          x.findIndex((v) => v >= at),
        )
  const last = y[y.length - 1] ?? Number.NaN
  const build = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'ELBO', x, y, colour: slot(t, 0), width: extra?.length ? 1 : 2 },
        ...(extra ?? []).map((e, i) => ({ name: e.name, x, y: Array.from(e.y), colour: slot(t, i + 1), width: 2 })),
      ]
      if (logEvidence !== undefined && x.length > 0)
        curves.push({
          name: 'log p(x)',
          x: [x[0] ?? 0, x[x.length - 1] ?? 0],
          y: [logEvidence, logEvidence],
          colour: t.fg,
          dash: 'dashed',
        })
      return cartesian(
        [
          lines(curves),
          ...(current >= 0
            ? [points([{ name: 'current', x: [x[current] ?? 0], y: [y[current] ?? 0], colour: t.fg, size: 9 }])]
            : []),
        ],
        { figure: fig, x: { label: 'step' }, y: { label: 'ELBO' } },
      )
    },
    [x, y, extra, logEvidence, current, t],
  )
  const items: ReadoutItem[] = [
    { label: 'final ELBO', value: f4(last) },
    ...(logEvidence !== undefined
      ? [
          { label: 'log p(x)', value: f4(logEvidence) },
          { label: 'KL(q ‖ p) = log p(x) − ELBO', value: f4(logEvidence - last) },
        ]
      : []),
  ]
  return (
    <div className="flex w-full flex-col gap-2">
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
      <Readouts items={items} />
    </div>
  )
}
