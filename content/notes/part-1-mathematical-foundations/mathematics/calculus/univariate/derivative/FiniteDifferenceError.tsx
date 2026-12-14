import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, Toggle, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Fn = { label: string; f: (x: number) => number; df: (x: number) => number }

const FUNCTIONS = {
  exp: { label: 'eˣ at a = 1', f: Math.exp, df: Math.exp },
  sin: { label: 'sin x at a = 1', f: Math.sin, df: Math.cos },
  sqrt: { label: '√x at a = 1', f: Math.sqrt, df: (x) => 0.5 / Math.sqrt(x) },
} satisfies Record<string, Fn>

type Name = keyof typeof FUNCTIONS

const A = 1
const LOG_H = Array.from({ length: 321 }, (_, i) => -16 + i * 0.05)
const HS = LOG_H.map((l) => 10 ** l)
/** Errors below this are drawn at it, so an exact hit does not fall off the log axis. */
const FLOOR = 1e-14

const SUPERSCRIPT: Record<string, string> = {
  '-': '⁻',
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
  '.': '·',
}

/** Tick label for log₁₀ h = v: the power of ten it stands for. */
const powerOfTen = (v: number) => {
  const r = Math.round(v * 10) / 10
  return r === 0 ? '1' : `10${[...String(r)].map((c) => SUPERSCRIPT[c] ?? c).join('')}`
}

/** Every arithmetic step rounded to the chosen precision: float32 via Math.fround, float64 as JavaScript computes. */
const rounder = (single: boolean) => (single ? Math.fround : (v: number) => v)

function differences(fn: Fn, h: number, single: boolean) {
  const r = rounder(single)
  const f = (x: number) => r(fn.f(r(x)))
  const a = r(A)
  const step = r(h)
  const forward = r(r(f(r(a + step)) - f(a)) / step)
  const central = r(r(f(r(a + step)) - f(r(a - step))) / r(2 * step))
  return { forward, central }
}

/**
 * The error of the forward and central difference quotients against h, on log–log axes. Truncation error falls as h
 * shrinks (slope 1 for forward, 2 for central); rounding error grows like ε/h; the sum is a V with its floor near
 * h ≈ √ε (forward) or ε^(1/3) (central).
 */
export function FiniteDifferenceError() {
  const tokens = useTokens()
  // log₁₀ h is set on the chart only, by dragging the vertical line.
  const { values: state, set } = useParams({ name: 'exp' as Name, single: false as boolean, logH: -5 })
  const fn: Fn = FUNCTIONS[state.name]
  const exact = fn.df(A)

  const errors = useMemo(() => {
    const fwd: number[] = []
    const ctr: number[] = []
    for (const h of HS) {
      const d = differences(fn, h, state.single)
      fwd.push(Math.max(FLOOR, Math.abs(d.forward - exact)))
      ctr.push(Math.max(FLOOR, Math.abs(d.central - exact)))
    }
    const best = (e: number[]) => HS[e.indexOf(Math.min(...e))]
    return { fwd, ctr, bestFwd: best(fwd), bestCtr: best(ctr) }
  }, [fn, state.single, exact])

  const h = 10 ** state.logH
  const now = differences(fn, h, state.single)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'forward difference error', x: LOG_H, y: errors.fwd, colour: tokens.tab0 },
            { name: 'central difference error', x: LOG_H, y: errors.ctr, colour: tokens.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step h (log scale)', limits: [-16, 0], format: powerOfTen },
          y: { label: 'absolute error', scale: 'log', limits: [1e-14, 100] },
        },
      ),
    [errors, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing the step of a finite difference"
      caption="The error of the forward quotient $(f(a + h) - f(a))/h$ and the central quotient $(f(a + h) - f(a - h))/2h$ against the exact derivative, on log–log axes. Read from the right: for large $h$ the truncation error falls with slope 1 (forward) and 2 (central). Below the best $h$, rounding takes over: $f(a + h)$ and $f(a)$ agree in most of their digits, the subtraction leaves only noise, and dividing by a tiny $h$ magnifies it, so the error grows like $1/h$. At the far left, $h$ is below the spacing of floating-point numbers near $a$, so $a + h$ rounds to $a$ and the step is lost entirely. Drag the vertical line to choose $h$. Single precision moves the best steps to much larger $h$."
      controls={
        <>
          <Select
            label="function"
            value={state.name}
            onChange={(v) => set({ name: v })}
            options={(Object.keys(FUNCTIONS) as Name[]).map((value) => ({ value, label: FUNCTIONS[value].label }))}
          />
          <Toggle label="single precision (float32)" value={state.single} onChange={(v) => set({ single: v })} />
        </>
      }
      readouts={[
        { label: 'h', value: formatNumber(h) },
        { label: "exact f'(a)", value: exact.toPrecision(12) },
        { label: 'forward', value: now.forward.toPrecision(12) },
        { label: 'central', value: now.central.toPrecision(12) },
        {
          label: 'best h (forward, central)',
          value: `${formatNumber(errors.bestFwd)}, ${formatNumber(errors.bestCtr)}`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2.1}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab2}
            axis="x"
            value={state.logH}
            onChange={(v) => set({ logH: v })}
            min={-16}
            max={0}
            step={0.05}
            label="h"
          />
        }
      />
    </FigureFrame>
  )
}
