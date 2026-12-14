import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { partialDerivative } from 'omai-engine/dynamics/pde'
import { GELU, Lambda, ReLU, Softplus, Tanh, type Module } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, mul, sin, toFlat, type Value } from 'omai-engine/tensor'
import { xavierMlp } from '../_shared/network'

const xs = Array.from({ length: 401 }, (_, i) => -1 + i / 200)
const X = fromStorage(Float64Array.from(xs), [xs.length, 1], 'float64')

type Activation = 'tanh' | 'sine' | 'softplus' | 'gelu' | 'relu'
const ACTIVATIONS: { value: Activation; label: string }[] = [
  { value: 'tanh', label: 'tanh' },
  { value: 'sine', label: 'sine' },
  { value: 'softplus', label: 'softplus' },
  { value: 'gelu', label: 'GELU' },
  { value: 'relu', label: 'ReLU' },
]

/**
 * The hidden activation of each choice. The sine network takes its input scaled up, as SIREN-style networks do, so it
 * shows a few oscillations.
 */
const MODULES: Record<Activation, () => Module> = {
  tanh: () => new Tanh(),
  sine: () => new Lambda((x: Value) => sin(mul(x, 3))),
  softplus: () => new Softplus(),
  gelu: () => new GELU(),
  relu: () => new ReLU(),
}

/** A panel whose vertical range fits its curve symmetrically, so a curve that is zero stays a flat line at 0. */
function Panel({ title, y, colour }: { title: string; y: number[]; colour: string }) {
  const build = useCallback(
    (fig: Figure) => {
      const top = Math.max(1e-6, ...y.map(Math.abs)) * 1.1
      return cartesian([lines([{ name: title, x: xs, y, colour }])], {
        figure: fig,
        title,
        legend: false,
        x: { label: '$x$', limits: [-1, 1] },
        y: { limits: [-top, top] },
      })
    },
    [title, y, colour],
  )
  return <ResponsiveChart className="min-w-0" aspect={240 / 220} narrowAspect={240 / 220} build={build} />
}

/** A freshly initialised network u(x) and the first two derivatives that autodiff takes of it. */
export function NetworkDerivatives() {
  const { values, set } = useParams({ activation: 'tanh' as Activation, width: 32, seed: 1 })
  const { activation, width, seed } = values
  const t = useTokens()
  const view = useMemo(() => {
    const net = xavierMlp([1, width, width, 1], MODULES[activation], keyFromPath(0, 'network-derivatives', seed))
    const field = (x: Value) => net.apply(net.params, mul(x, 2))
    const u = toFlat(field(X))
    const ux = toFlat(partialDerivative(field, 0, 1)(X))
    const uxx = toFlat(partialDerivative(field, 0, 2)(X))
    const flat = uxx.filter((v) => Math.abs(v) < 1e-9).length / uxx.length
    return { u, ux, uxx, flat }
  }, [activation, width, seed])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a network's derivatives look like"
      caption="A multilayer perceptron with two hidden layers, at its random initial weights, on $[-1, 1]$: the function $u$ (left) and its first and second derivatives (middle, right), taken by forward-mode automatic differentiation. Each panel has its own vertical scale. Smooth activations give smooth derivatives of every order. With ReLU the network is piecewise linear: $u'$ is a step function and $u''$ is zero everywhere except at the kinks, where it is undefined. A residual that contains $u''$ cannot see a ReLU network's curvature at all."
      controls={
        <>
          <Select
            label="activation"
            value={activation}
            options={ACTIVATIONS}
            onChange={(v) => set({ activation: v })}
          />
          <NumberField
            label="hidden width"
            value={width}
            onChange={(v) => set({ width: v })}
            min={2}
            max={256}
            step={1}
            integer
            ladder={[8, 32, 128]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: "share of points with $u'' = 0$", value: `${(100 * view.flat).toFixed(0)}%` },
        { label: "largest $|u''|$", value: formatNumber(Math.max(...view.uxx.map(Math.abs))) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <Panel title="$u$" y={view.u} colour={t.tab0} />
        <Panel title="$u'$" y={view.ux} colour={t.tab1} />
        <Panel title="$u''$" y={view.uxx} colour={t.tab2} />
      </div>
    </FigureFrame>
  )
}
