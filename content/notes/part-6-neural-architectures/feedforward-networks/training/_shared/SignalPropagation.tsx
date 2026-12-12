import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import {
  BATCH,
  INIT_LABEL,
  MAX_DEPTH,
  WIDTH,
  draws,
  propagate,
  type Activation,
  type InitScheme,
  type Profile,
} from './deepnet'
import { decades } from './heldAxes'

const ACTIVATIONS: { value: Activation; label: string }[] = [
  { value: 'linear', label: 'linear' },
  { value: 'tanh', label: 'tanh' },
  { value: 'sigmoid', label: 'sigmoid' },
  { value: 'relu', label: 'ReLU' },
]

const SCHEMES: InitScheme[] = ['small', 'xavier', 'he']
const SCHEME_OPTIONS: { value: InitScheme; label: string }[] = SCHEMES.map((s) => ({ value: s, label: INIT_LABEL[s] }))

type Line = { name: string; slot: number; profile: Profile }

type Props = {
  /** `init` compares the three initialisations; `residual` compares a plain and a residual stack. */
  variant?: 'init' | 'residual'
  defaultActivation?: Activation
  defaultInit?: InitScheme
}

const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg

export function SignalPropagation({ variant = 'init', defaultActivation = 'tanh', defaultInit = 'he' }: Props) {
  const tokens = useTokens()
  const { values, set } = useParams({
    activation: defaultActivation as Activation,
    init: defaultInit as InitScheme,
    depth: 30,
    alpha: 1,
    seed: 1,
  })

  const d = useMemo(() => draws(values.seed), [values.seed])

  const profiles = useMemo((): Line[] => {
    if (variant === 'init') {
      return SCHEMES.map((s, slot) => ({
        name: INIT_LABEL[s],
        slot,
        profile: propagate(d, { activation: values.activation, init: s, depth: values.depth }),
      }))
    }
    return [
      {
        name: 'plain',
        slot: 0,
        profile: propagate(d, { activation: values.activation, init: values.init, depth: values.depth }),
      },
      {
        name: `residual, α = ${formatNumber(values.alpha)}`,
        slot: 1,
        profile: propagate(d, {
          activation: values.activation,
          init: values.init,
          depth: values.depth,
          alpha: values.alpha,
        }),
      },
    ]
  }, [variant, d, values.activation, values.init, values.depth, values.alpha])

  const layerRange = useHeldRange([0, values.depth])
  const activationRange = useHeldRange(decades(profiles.flatMap((l) => l.profile.activation)))
  const gradientRange = useHeldRange(decades(profiles.flatMap((l) => l.profile.gradient)))

  const panel = useCallback(
    (key: keyof Profile, label: string, range: readonly [number, number]) => (fig: Figure) => {
      const layers = Array.from({ length: values.depth + 1 }, (_, l) => l)
      return cartesian(
        [
          lines(
            profiles.map((line) => ({
              name: line.name,
              x: layers,
              y: line.profile[key],
              colour: slotColour(tokens, line.slot),
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'layer l', limits: layerRange },
          y: { label, scale: 'log', limits: range },
        },
      )
    },
    [profiles, values.depth, layerRange, tokens],
  )
  const buildActivation = useMemo(() => panel('activation', 'RMS of hₗ', activationRange), [panel, activationRange])
  const buildGradient = useMemo(() => panel('gradient', 'RMS of ∂ℓ/∂hₗ', gradientRange), [panel, gradientRange])

  const caption =
    variant === 'init'
      ? `A ${values.depth}-layer network of width ${WIDTH}, evaluated on a batch of ${BATCH} standard-normal inputs, with weights drawn from each initialisation. Left: the root mean square of the activations hₗ at each layer. Right: the root mean square of the gradient ∂ℓ/∂hₗ, started from a standard-normal gradient at the top. The vertical axes are logarithmic. Xavier keeps a linear network at scale 1; He keeps a ReLU network near 1; the small fixed variance shrinks both signals by orders of magnitude.`
      : `The same ${values.depth}-layer network of width ${WIDTH}, with plain layers hₗ = φ(Wₗhₗ₋₁) and with residual layers hₗ = hₗ₋₁ + α Wₗφ(hₗ₋₁). Left: activation RMS per layer. Right: gradient RMS per layer, started from a standard-normal gradient at the top; the vertical axes are logarithmic. With He initialisation and α = 1 the residual stack's mean square doubles at every layer. With α = 1/√L = ${formatNumber(1 / Math.sqrt(values.depth))} it grows by a factor of about e ≈ 2.7 over the whole stack. With a tiny branch initialisation the residual stack is close to the identity, while the plain stack's signals vanish.`

  const ratio = (p: Profile) => ({
    act: p.activation[values.depth] / p.activation[0],
    grad: p.gradient[0] / p.gradient[values.depth],
  })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={
        variant === 'init' ? 'Signal propagation at initialisation' : 'Signal propagation with residual connections'
      }
      caption={caption}
      controls={
        <>
          <Select
            label="activation φ"
            value={values.activation}
            options={ACTIVATIONS}
            onChange={(v) => set({ activation: v })}
          />
          {variant === 'residual' && (
            <Select
              label="initialisation"
              value={values.init}
              options={SCHEME_OPTIONS}
              onChange={(v) => set({ init: v })}
            />
          )}
          <NumberField
            label="depth L"
            value={values.depth}
            onChange={(v) => set({ depth: v })}
            min={2}
            max={MAX_DEPTH}
            step={1}
            integer
          />
          {variant === 'residual' && (
            <NumberField
              label="branch scale α"
              value={values.alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.05}
              max={1}
              step={0.01}
            />
          )}
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={profiles.map((line) => {
        const r = ratio(line.profile)
        return {
          label: `${line.name}: RMS(h_L)/RMS(h_0), RMS(∂ℓ/∂h_0)/RMS(∂ℓ/∂h_L) =`,
          value: `${formatNumber(r.act)}, ${formatNumber(r.grad)}`,
        }
      })}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildActivation} />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildGradient} />
      </div>
    </FigureFrame>
  )
}
