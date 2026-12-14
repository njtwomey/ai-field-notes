import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { joinPaths } from '../_shared/sde'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const PATHS = 2000
const MAX_SHOWN = 50
const STEPS = 200
const T = 2
const TIMES = toFlat(linspace(0, T, STEPS + 1))

type F = 'square' | 'exp' | 'cos'
const FUNCS: Record<
  F,
  { f: (w: number) => number; ito: (t: number) => number; label: string; range: [number, number] }
> = {
  square: { f: (w) => w * w, ito: (t) => t, label: '$W^2$', range: [0, 6] },
  exp: { f: (w) => Math.exp(w), ito: (t) => Math.exp(t / 2), label: '$e^W$', range: [0, 6] },
  cos: { f: (w) => Math.cos(w), ito: (t) => Math.exp(-t / 2), label: '$\\cos W$', range: [-1, 1] },
}

const OPTIONS: { value: F; label: string }[] = (Object.keys(FUNCS) as F[]).map((key) => ({
  value: key,
  label: FUNCS[key].label,
}))
const snapT = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

/**
 * Simulated paths of f(W_t) and their average over 2,000 paths, against two predictions of the mean: the ordinary
 * chain rule (the mean stays at f(0)) and Itô's lemma (the mean moves by ½ E f''(W) dt).
 */
export function ItoMeans() {
  const tk = useTokens()
  const { values: state, set } = useParams({ which: 'exp' as F, t: 1, count: 12 })

  const paths = useMemo(() => {
    const rs = new Generator(21)
    const sd = Math.sqrt(T / STEPS)
    return Array.from({ length: PATHS }, () => {
      const w = new Float64Array(STEPS + 1)
      for (let k = 1; k <= STEPS; k++) w[k] = w[k - 1] + sd * item(rs.normal([]))
      return w
    })
  }, [])

  // The average always uses all 2,000 paths; the paths slider only sets how many are drawn.
  const mean = useMemo(() => {
    const { f } = FUNCS[state.which]
    return TIMES.map((_, k) => paths.reduce((s, w) => s + f(w[k]), 0) / PATHS)
  }, [state.which, paths])

  const curves = useMemo(() => {
    const { f, ito } = FUNCS[state.which]
    const shown = joinPaths(paths.slice(0, state.count).map((w) => ({ x: TIMES, y: TIMES.map((_, k) => f(w[k])) })))
    return [
      { name: 'paths of $f(W_t)$', ...shown, colour: tk.tab3, ...(state.count > 1 ? { width: 1, opacity: 0.45 } : {}) },
      { name: 'average of 2,000 paths', x: TIMES, y: mean, colour: tk.tab0 },
      { name: "Itô's lemma", x: TIMES, y: TIMES.map(ito), colour: tk.tab1, dash: 'dashed' as const },
      { name: 'ordinary chain rule', x: TIMES, y: TIMES.map(() => f(0)), colour: tk.tab2, dash: 'dashed' as const },
    ]
  }, [state.which, paths, mean, state.count, tk])

  const k = Math.round((state.t / T) * STEPS)
  const { f, ito, label, range } = FUNCS[state.which]
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: '$t$', limits: [0, T] },
        y: { label: `$f(W_t)$ = ${label}`, limits: range },
      }),
    [curves, label, range],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Itô's lemma predicts the mean; the ordinary chain rule does not"
      caption="The light lines are simulated paths of $f(W_t)$; the paths field sets how many are drawn. The solid line averages 2,000 such paths. The ordinary chain rule, $df = f'(W)\,dW$, has mean zero and predicts that the average stays at $f(0)$. Itô's lemma adds $\frac{1}{2} f''(W)\,dt$ and predicts $t$ for $W^2$, $e^{t/2}$ for $e^W$ and $e^{-t/2}$ for $\cos W$; the simulated average follows it. Drag the vertical line to read the values at another time."
      controls={
        <>
          <Choice label="$f(W)$" value={state.which} options={OPTIONS} onChange={(v) => set({ which: v })} />
          <NumberField
            label="time $t$"
            value={state.t}
            onChange={(v) => set({ t: snapT(v) })}
            min={0}
            max={T}
            step={0.05}
          />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_SHOWN}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: `average of ${label}`, value: formatNumber(mean[k]) },
        { label: 'Itô prediction', value: formatNumber(ito(state.t)) },
        { label: 'chain-rule prediction', value: formatNumber(f(0)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab4}
            axis="x"
            value={state.t}
            onChange={(v) => set({ t: snapT(v) })}
            min={0}
            max={T}
            step={0.05}
            label="$t$"
          />
        }
      />
    </FigureFrame>
  )
}
