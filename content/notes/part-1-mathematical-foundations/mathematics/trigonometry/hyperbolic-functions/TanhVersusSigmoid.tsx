import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { expit } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { grid, slotColour } from '../_shared/geometry'

const X = grid(-6, 6, 481)
const TANH = X.map(Math.tanh)
const SIG = X.map((x) => item(expit(x)))
const RESCALED = X.map((x) => 2 * item(expit(2 * x)) - 1)
const SOFTSIGN = X.map((x) => x / (1 + Math.abs(x)))
const dTanh = (x: number) => 1 - Math.tanh(x) ** 2
const dSig = (x: number) => item(expit(x)) * (1 - item(expit(x)))
const dSoft = (x: number) => 1 / (1 + Math.abs(x)) ** 2
const D_TANH = X.map(dTanh)
const D_SIG = X.map(dSig)
const D_SOFT = X.map(dSoft)
const SLOT = { tanh: 0, sigmoid: 1, softsign: 2 } as const
const PANEL_ASPECT = 2.6

/**
 * tanh against the logistic sigmoid σ, with their derivatives below. tanh is σ stretched to (−1, 1) and squeezed
 * horizontally by 2; its slope at 0 is 1, four times σ's, and both slopes decay exponentially away from 0.
 */
export function TanhVersusSigmoid() {
  const { values, set } = useParams({ x0: 2, depth: 10, softsign: false as boolean })
  const { x0, depth, softsign } = values
  const tokens = useTokens()
  const tanhColour = slotColour(tokens, SLOT.tanh)
  const sigColour = slotColour(tokens, SLOT.sigmoid)
  const softColour = slotColour(tokens, SLOT.softsign)

  const at = useMemo(
    () => ({
      tanh: Math.tanh(x0),
      sig: item(expit(x0)),
      soft: x0 / (1 + Math.abs(x0)),
      dTanh: dTanh(x0),
      dSig: dSig(x0),
      dSoft: dSoft(x0),
    }),
    [x0],
  )

  const buildValues = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'tanh x', x: X, y: TANH, colour: tanhColour },
        { name: 'σ(x)', x: X, y: SIG, colour: sigColour },
        { name: '2σ(2x) − 1', x: X, y: RESCALED, colour: tokens.fg, dash: 'dashed', width: 1.5 },
      ]
      if (softsign) curves.push({ name: 'softsign', x: X, y: SOFTSIGN, colour: softColour })
      return cartesian(
        [
          lines(curves),
          points([
            {
              name: 'values at x',
              x: softsign ? [x0, x0, x0] : [x0, x0],
              y: softsign ? [at.tanh, at.sig, at.soft] : [at.tanh, at.sig],
              colour: tokens.fg,
              size: 7,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-6, 6] }, y: { label: 'f(x)', limits: [-1.1, 1.1] } },
      )
    },
    [x0, at, softsign, tanhColour, sigColour, softColour, tokens],
  )

  const buildSlopes = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'tanh′', x: X, y: D_TANH, colour: tanhColour },
        { name: 'σ′', x: X, y: D_SIG, colour: sigColour },
      ]
      if (softsign) curves.push({ name: 'softsign′', x: X, y: D_SOFT, colour: softColour })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'x', limits: [-6, 6] },
        y: { label: 'f′(x)', limits: [0, 1.05] },
      })
    },
    [softsign, tanhColour, sigColour, softColour],
  )

  const sci = (v: number) => (v < 1e-3 ? v.toExponential(2) : formatNumber(v))
  const groups = [
    {
      title: `at x = ${formatNumber(x0)}`,
      items: [
        { label: 'tanh x', value: formatNumber(at.tanh) },
        { label: 'σ(x)', value: formatNumber(at.sig) },
        { label: 'tanh′(x) = 1 − tanh²x', value: formatNumber(at.dTanh) },
        { label: 'σ′(x) = σ(1 − σ)', value: formatNumber(at.dSig) },
        ...(softsign ? [{ label: 'softsign′(x)', value: formatNumber(at.dSoft) }] : []),
      ],
    },
    {
      title: `gradient factor over ${depth} layers`,
      items: [
        { label: 'tanh′(x)ᴸ', value: sci(at.dTanh ** depth) },
        { label: 'σ′(x)ᴸ', value: sci(at.dSig ** depth) },
        ...(softsign ? [{ label: 'softsign′(x)ᴸ', value: sci(at.dSoft ** depth) }] : []),
      ],
    },
  ]

  const handle = (
    <DraggableLine
      colour={tokens.tab3}
      axis="x"
      value={x0}
      onChange={(v) => set({ x0: v })}
      min={-6}
      max={6}
      step={0.05}
      label="x"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="$\tanh$, the sigmoid and saturation"
      caption="Top: $\tanh x$ (blue), the logistic sigmoid $\sigma(x)$ (orange), and $2\sigma(2x) - 1$ (dashed), which lies exactly on $\tanh$. Bottom: the derivatives. $\tanh'(0) = 1$ and $\sigma'(0) = 1/4$, and both fall off exponentially: at $|x| = 3$, $\tanh'$ is below 0.01. Drag the amber vertical line to a pre-activation $x$. Backpropagation through $L$ units all at that input multiplies the gradient by $f'(x)$ once per unit; the readouts give that factor. Away from 0 it vanishes quickly for both functions, faster for the sigmoid. Softsign (green) saturates polynomially, so its derivative decays more slowly."
      controls={
        <>
          <NumberField
            label="layers L"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <Toggle label="show softsign x / (1 + |x|)" value={softsign} onChange={(v) => set({ softsign: v })} />
        </>
      }
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={PANEL_ASPECT} narrowAspect={1.6} build={buildValues} overlay={handle} />
        <ResponsiveChart aspect={PANEL_ASPECT} narrowAspect={1.6} build={buildSlopes} overlay={handle} />
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        {groups.map((group) => (
          <div key={group.title}>
            <p className="mb-1 text-xs font-medium text-muted-foreground">{group.title}</p>
            <Readouts items={group.items} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
