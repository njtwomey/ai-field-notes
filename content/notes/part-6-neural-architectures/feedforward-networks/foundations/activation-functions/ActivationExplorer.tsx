import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grad } from 'omai-engine/autodiff'
import { elu, gelu, leakyRelu, mish, relu, silu } from 'omai-engine/nn'
import { linspace, sigmoid, sum, tanh, tensor, toFlat, type TensorLike, type Value } from 'omai-engine/tensor'
import { slotColour } from '../../../_shared/axis-helpers'

type ActivationId = 'sigmoid' | 'tanh' | 'relu' | 'leaky' | 'elu' | 'gelu' | 'silu' | 'mish'
type Activation = { id: ActivationId; name: string; shown: boolean; f: (x: TensorLike) => Value }

const LEAK = 0.1

/** Fixed order, so each activation keeps its colour slot when others are toggled. */
const ACTIVATIONS: Activation[] = [
  { id: 'sigmoid', name: 'sigmoid', shown: true, f: sigmoid },
  { id: 'tanh', name: 'tanh', shown: true, f: tanh },
  { id: 'relu', name: 'ReLU', shown: true, f: relu },
  { id: 'leaky', name: `leaky ReLU ($\\alpha = ${LEAK}$)`, shown: false, f: (x) => leakyRelu(x, LEAK) },
  { id: 'elu', name: 'ELU', shown: false, f: (x) => elu(x) },
  { id: 'gelu', name: 'GELU', shown: true, f: (x) => gelu(x) },
  { id: 'silu', name: 'SiLU', shown: false, f: silu },
  { id: 'mish', name: 'Mish', shown: false, f: mish },
]

/** φ and φ′ at the points, φ′ by automatic differentiation of Σ φ(x). */
function evaluate(a: Activation, xs: readonly number[]): { f: number[]; df: number[] } {
  const x = tensor([...xs])
  return { f: toFlat(a.f(x)), df: toFlat(grad((v: Value) => sum(a.f(v)))(x) as Value) }
}

const XS = toFlat(linspace(-5, 5, 401))
const CURVES = ACTIVATIONS.map((a) => evaluate(a, XS))
const X_RANGE: [number, number] = [-5, 5]
const F_RANGE: [number, number] = [-1.5, 3]
const DF_RANGE: [number, number] = [-0.25, 1.25]
const snap = (v: number) => Math.min(5, Math.max(-5, Number((Math.round(v / 0.05) * 0.05).toFixed(2))))
const DEFAULT_SHOWN = Object.fromEntries(ACTIVATIONS.map((a) => [a.id, a.shown])) as Record<ActivationId, boolean>

export function ActivationExplorer() {
  const tk = useTokens()
  const { values: show, set: setShow } = useParams<Record<ActivationId, boolean>>(DEFAULT_SHOWN)
  const { values, set } = useParams({ at: -2 })
  const x = values.at

  const shown = useMemo(() => ACTIVATIONS.map((a) => show[a.id]), [show])
  const at = useMemo(() => ACTIVATIONS.map((a) => evaluate(a, [x])), [x])

  const build = useCallback(
    (which: 'f' | 'df') => (fig: Figure) => {
      const curves = ACTIVATIONS.flatMap((a, slot) =>
        shown[slot] ? [{ name: a.name, x: XS, y: CURVES[slot][which], colour: slotColour(tk, slot) }] : [],
      )
      return cartesian(curves.length > 0 ? [lines(curves)] : [], {
        figure: fig,
        x: { label: '$x$', limits: X_RANGE },
        y: which === 'f' ? { label: '$\\phi(x)$', limits: F_RANGE } : { label: "$\\phi'(x)$", limits: DF_RANGE },
      })
    },
    [shown, tk],
  )
  const buildValues = useMemo(() => build('f'), [build])
  const buildSlopes = useMemo(() => build('df'), [build])

  const handle = (
    <DraggableLine
      colour={tk.tab3}
      axis="x"
      value={x}
      onChange={(v) => set({ at: snap(v) })}
      min={-5}
      max={5}
      step={0.05}
      label="x"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Activation functions and their derivatives"
      caption="Left: the activation $\phi(x)$. Right: its derivative $\phi'(x)$, the factor by which the activation passes a gradient back. Drag the amber vertical line on either chart, or use the slider, to read both at a point. Sigmoid and tanh have derivatives near 0 once $|x|$ exceeds about 3; ReLU passes gradient 1 for $x > 0$ and nothing for $x < 0$; GELU, SiLU and Mish are smooth versions of ReLU that dip slightly below zero."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="show" columns={4} collapsible={false}>
            {ACTIVATIONS.map((a) => (
              <Toggle key={a.id} label={a.name} value={show[a.id]} onChange={(v) => setShow({ [a.id]: v })} />
            ))}
          </ControlPanel>
          <NumberField label="input $x$" value={x} onChange={(v) => set({ at: v })} min={-5} max={5} step={0.05} />
        </div>
      }
      readouts={ACTIVATIONS.flatMap((a, i) =>
        shown[i]
          ? [
              {
                label: `${a.name}: $\\phi$, $\\phi'$ =`,
                value: `${formatNumber(at[i].f[0])}, ${formatNumber(at[i].df[0])}`,
              },
            ]
          : [],
      )}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildValues} overlay={handle} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildSlopes} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
