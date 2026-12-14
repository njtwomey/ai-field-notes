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
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slotColour } from '../../../_shared/figure-helpers'

const MAX_N = 128
const NS = Array.from({ length: MAX_N }, (_, i) => i + 1)
const DEVICE_GB = 80

/** Bytes per parameter on one device for mixed-precision Adam (2 + 2 + 12) under each ZeRO stage, with N devices. */
const STAGES = [
  { name: 'data parallel ($16\\Psi$)', bytes: () => 16 },
  { name: 'stage 1: optimiser states', bytes: (n: number) => 4 + 12 / n },
  { name: 'stage 2: + gradients', bytes: (n: number) => 2 + 14 / n },
  { name: 'stage 3: + parameters', bytes: (n: number) => 16 / n },
]

/** Whole decades around the positive values, for a log axis. */
const decades = (values: number[]): [number, number] => {
  const pos = values.filter((v) => v > 0)
  return [10 ** Math.floor(Math.log10(Math.min(...pos))), 10 ** Math.ceil(Math.log10(Math.max(...pos)))]
}

export function ZeroMemory() {
  const t = useTokens()
  const { values, set } = useParams({ billions: 7.5, n: 64 })

  const stages = useMemo(
    () => STAGES.map((s, slot) => ({ name: s.name, x: NS, y: NS.map((k) => values.billions * s.bytes(k)), slot })),
    [values.billions],
  )
  const memoryRange = useHeldRange(decades([...stages.flatMap((s) => s.y), DEVICE_GB]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...stages.map((s) => ({ name: s.name, x: s.x, y: s.y, colour: slotColour(t, s.slot) })),
            {
              name: `${DEVICE_GB} GB device`,
              x: [1, MAX_N],
              y: [DEVICE_GB, DEVICE_GB],
              colour: t.muted,
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'data-parallel devices $N$', limits: [1, MAX_N] },
          y: { label: 'GB per device', scale: 'log', limits: memoryRange },
        },
      ),
    [stages, memoryRange, t],
  )

  const at = (i: number) => `${formatNumber(values.billions * STAGES[i].bytes(values.n))} GB`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Model-state memory per device under ZeRO"
      purpose="Change the parameter count and the number of devices to compare model-state memory per device under each ZeRO stage."
      controls={
        <>
          <NumberField
            label="parameters $\Psi$ (billions)"
            value={values.billions}
            onChange={(v) => set({ billions: v })}
            min={0.5}
            max={200}
            step={0.5}
          />
          <NumberField
            label="data-parallel devices $N$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={MAX_N}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'data parallel', value: at(0) },
        { label: 'stage 1', value: at(1) },
        { label: 'stage 2', value: at(2) },
        { label: 'stage 3', value: at(3) },
      ]}
      caption="Mixed-precision Adam keeps 16 bytes per parameter: 2 for 16-bit weights, 2 for 16-bit gradients and 12 for the 32-bit master weights and two moments. Each ZeRO stage shards one more of these across the $N$ data-parallel devices. Only stage 3 keeps falling as $1/N$. Activations are not included. Drag the pink vertical line to change $N$."
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.5}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab4}
            axis="x"
            value={values.n}
            onChange={(v) => set({ n: Math.round(v) })}
            min={1}
            max={MAX_N}
            step={1}
            label="N"
          />
        }
      />
    </FigureFrame>
  )
}
