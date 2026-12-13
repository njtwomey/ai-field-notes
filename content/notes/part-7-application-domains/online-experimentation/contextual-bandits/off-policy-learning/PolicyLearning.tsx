import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { BEST_VALUE, logData, thresholdValue } from '../_shared/ope'

const THETAS = toFlat(linspace(0, 1, 201))
const SIZES = ['200', '1000', '5000'] as const
type Size = (typeof SIZES)[number]
const SIZE_OPTIONS: { value: Size; label: string }[] = SIZES.map((v) => ({
  value: v,
  label: Number(v).toLocaleString(),
}))

const argmaxOf = (ys: number[]) => ys.reduce((best, y, i) => (y > ys[best] ? i : best), 0)

/**
 * Learning a threshold policy (arm 1 below θ, arm 2 above) from logged bandit data by maximising an estimate of its
 * value over θ: IPS with rewards shifted by c, SNIPS, and IPS minus one standard error (the counterfactual risk
 * minimisation penalty). The true value curve is known in closed form.
 */
export function PolicyLearning() {
  const tk = useTokens()
  const { values: state, set } = useParams({ size: '1000' as Size, eps: 0.2, shift: 0, seed: 1 })
  const n = Number(state.size)

  const rows = useMemo(
    () => logData(n, state.eps, new Generator(keyFromPath(0, state.seed * 7919 + 5))),
    [n, state.eps, state.seed],
  )
  const c = state.shift
  const curves = useMemo(() => {
    const ips: number[] = []
    const snips: number[] = []
    const pessimistic: number[] = []
    for (const theta of THETAS) {
      let sw = 0
      let swr = 0
      let swr2 = 0
      for (const row of rows) {
        const target = row.x < theta ? 0 : 1
        if (row.a !== target) continue
        const w = 1 / row.p
        sw += w
        swr += w * (row.r + c)
        swr2 += (w * (row.r + c)) ** 2
      }
      const mean = swr / n
      const sd = Math.sqrt(Math.max(swr2 / n - mean * mean, 0))
      // Shift back, so every curve is in the original reward units and would coincide without noise.
      ips.push(mean - c)
      pessimistic.push(mean - sd / Math.sqrt(n) - c)
      snips.push(sw > 0 ? swr / sw - c : -c)
    }
    return { ips, snips, pessimistic }
  }, [rows, c, n])

  const truth = useMemo(() => THETAS.map(thresholdValue), [])
  const picks = useMemo(
    () => ({
      ips: THETAS[argmaxOf(curves.ips)],
      snips: THETAS[argmaxOf(curves.snips)],
      pessimistic: THETAS[argmaxOf(curves.pessimistic)],
    }),
    [curves],
  )
  const yRange = useHeldRange(fitRange([...truth, ...curves.ips, ...curves.snips, ...curves.pessimistic], [0, 1], 0.04))
  const build = useCallback(
    (fig: Figure) => {
      const learned = [picks.ips, picks.snips, picks.pessimistic]
      return cartesian(
        [
          lines([
            { name: 'true value $V(\\pi_\\theta)$', x: THETAS, y: truth, colour: tk.fg, width: 2, dash: 'dashed' },
            { name: 'IPS', x: THETAS, y: curves.ips, colour: tk.tab0, width: 2 },
            { name: 'SNIPS', x: THETAS, y: curves.snips, colour: tk.tab1, width: 2 },
            { name: 'IPS − 1 standard error', x: THETAS, y: curves.pessimistic, colour: tk.tab2, width: 2 },
          ]),
          points([
            {
              name: 'learned $\\theta$',
              x: learned,
              y: learned.map(thresholdValue),
              colour: tk.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        { figure: fig, x: { label: 'threshold $\\theta$', limits: [0, 1] }, y: { label: 'value', limits: yRange } },
      )
    },
    [truth, curves, picks, yRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning a policy from logs"
      caption="Policies $\pi_\theta$ play arm 1 for contexts $x$ below $\theta$ and arm 2 above; the best threshold is 0.4375. Logs come from a policy that mostly plays poor arms and explores with probability $\varepsilon$. Each curve estimates $V(\pi_\theta)$ from the same log, and learning picks its maximiser (diamonds on the true curve, dashed). With few rows or small $\varepsilon$ the IPS curve is jagged and its peak is often a spike of luck. Shift the rewards by $c$, which changes nothing about which policy is best: the IPS curve tilts and its maximiser moves, because the average weight differs between policies. SNIPS is unchanged by the shift. The pessimistic curve subtracts one standard error, which steers away from policies whose estimate rests on few heavily weighted rows."
      controls={
        <>
          <Select
            label="logged rows $n$"
            value={state.size}
            options={SIZE_OPTIONS}
            onChange={(v) => set({ size: v })}
          />
          <NumberField
            label="logging exploration $\varepsilon$"
            value={state.eps}
            onChange={(v) => set({ eps: v })}
            min={0.02}
            max={1}
            step={0.01}
          />
          <NumberField
            label="reward shift $c$"
            value={state.shift}
            onChange={(v) => set({ shift: v })}
            min={-1}
            max={1}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'best $\\theta$, value', value: `0.4375, ${formatNumber(BEST_VALUE)}` },
        {
          label: 'IPS: $\\theta$, true value',
          value: `${formatNumber(picks.ips)}, ${formatNumber(thresholdValue(picks.ips))}`,
        },
        {
          label: 'SNIPS: $\\theta$, true value',
          value: `${formatNumber(picks.snips)}, ${formatNumber(thresholdValue(picks.snips))}`,
        },
        {
          label: 'pessimistic: $\\theta$, true value',
          value: `${formatNumber(picks.pessimistic)}, ${formatNumber(thresholdValue(picks.pessimistic))}`,
        },
        { label: 'IPS estimate at its maximiser', value: formatNumber(Math.max(...curves.ips)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
