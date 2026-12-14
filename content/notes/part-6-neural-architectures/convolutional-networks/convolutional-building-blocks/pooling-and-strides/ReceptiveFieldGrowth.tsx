import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { receptiveField } from 'omai-engine/nn'

type Layer = { kernel: number; stride: number; pool: boolean }

/** Stages of `perStage` k × k stride-1 convolutions, each stage followed by a 2 × 2 stride-2 pool if `pool`. */
function network(stages: number, perStage: number, k: number, pool: boolean): Layer[] {
  const layers: Layer[] = []
  for (let st = 0; st < stages; st++) {
    for (let c = 0; c < perStage; c++) layers.push({ kernel: k, stride: 1, pool: false })
    if (pool) layers.push({ kernel: 2, stride: 2, pool: true })
  }
  return layers
}

/** The receptive field and jump after each layer (r_l = r_{l−1} + (k_l − 1) j_{l−1}, j_l = j_{l−1} s_l), from r_0 = j_0 = 1. */
function receptiveFields(layers: Layer[]): { r: number[]; j: number[] } {
  const levels = receptiveField(layers, 1)
  return { r: levels.map((l) => l.size[0] ?? 1), j: levels.map((l) => l.jump[0] ?? 1) }
}

/** Plot against the number of convolution layers so both networks share the x axis. */
function convIndex(layers: Layer[]): number[] {
  const xs = [0]
  let n = 0
  for (const l of layers) xs.push(l.pool ? n : ++n)
  return xs
}

const last = (a: number[]) => a[a.length - 1] ?? 1

/** Receptive-field size after each layer, with and without downsampling between stages. */
export function ReceptiveFieldGrowth() {
  const t = useTokens()
  const { values, set } = useParams({ stages: 5, perStage: 2, kernel: '3' as '3' | '5' })
  const k = Number(values.kernel)

  const { pooled, plain, withPool, withoutPool } = useMemo(() => {
    const withPool = network(values.stages, values.perStage, k, true)
    // The same convolutions with the pooling layers removed.
    const withoutPool = network(values.stages, values.perStage, k, false)
    return { withPool, withoutPool, pooled: receptiveFields(withPool), plain: receptiveFields(withoutPool) }
  }, [values.stages, values.perStage, k])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'with 2 × 2 pooling after each stage', x: convIndex(withPool), y: pooled.r, colour: t.tab0 },
            { name: 'no pooling', x: convIndex(withoutPool), y: plain.r, colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'convolution layers' },
          y: { label: 'receptive field (pixels per side)' },
        },
      ),
    [withPool, withoutPool, pooled, plain, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Receptive-field growth"
      caption="Each convolution adds $(k - 1) \times$ jump to the receptive field, where the jump is the product of all earlier strides. Without pooling the field grows linearly with depth. With a stride-2 pool after each stage the jump doubles per stage, so later layers add more pixels per layer and the growth is geometric. The vertical steps of the blue curve are the pooling layers."
      controls={
        <>
          <NumberField
            label="stages"
            value={values.stages}
            onChange={(v) => set({ stages: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <NumberField
            label="convolutions per stage"
            value={values.perStage}
            onChange={(v) => set({ perStage: v })}
            min={1}
            max={3}
            step={1}
            integer
          />
          <Choice
            label="kernel $k$"
            value={values.kernel}
            options={[
              { value: '3' as const, label: '3 × 3' },
              { value: '5' as const, label: '5 × 5' },
            ]}
            onChange={(v) => set({ kernel: v })}
          />
        </>
      }
      readouts={[
        { label: 'receptive field, pooled', value: `${last(pooled.r)} × ${last(pooled.r)}` },
        { label: 'receptive field, no pooling', value: `${last(plain.r)} × ${last(plain.r)}` },
        { label: 'final jump', value: last(pooled.j) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={350 / 300} build={build} />
    </FigureFrame>
  )
}
