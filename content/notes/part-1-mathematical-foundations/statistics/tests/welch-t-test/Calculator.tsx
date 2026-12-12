import { useMemo } from 'react'
import { FigureFrame, NumberField, Readouts, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { stdtr } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

type Result = { t: number; df: number; p: number }

const twoSided = (t: number, df: number) => 2 * (1 - item(stdtr(df, Math.abs(t))))

/** Both tests from summary statistics, updated live. */
export function Calculator() {
  const { values, set } = useParams({ diff: 1, sd1: 1, sd2: 3, n1: 40, n2: 10 })

  const { pooled, welch } = useMemo(() => {
    const v1 = values.sd1 * values.sd1
    const v2 = values.sd2 * values.sd2
    const sp = ((values.n1 - 1) * v1 + (values.n2 - 1) * v2) / (values.n1 + values.n2 - 2)
    const tp = values.diff / Math.sqrt(sp * (1 / values.n1 + 1 / values.n2))
    const a = v1 / values.n1
    const b = v2 / values.n2
    const tw = values.diff / Math.sqrt(a + b)
    const dfw = (a + b) ** 2 / ((a * a) / (values.n1 - 1) + (b * b) / (values.n2 - 1))
    const pooled: Result = { t: tp, df: values.n1 + values.n2 - 2, p: twoSided(tp, values.n1 + values.n2 - 2) }
    const welch: Result = { t: tw, df: dfw, p: twoSided(tw, dfw) }
    return { pooled, welch }
  }, [values.diff, values.sd1, values.sd2, values.n1, values.n2])

  const row = (label: string, r: Result) => (
    <div className="flex flex-wrap items-baseline gap-x-6 gap-y-1 rounded-md border px-4 py-3">
      <span className="w-32 text-sm font-medium">{label}</span>
      <Readouts
        items={[
          { label: 't', value: formatNumber(r.t) },
          { label: 'df', value: formatNumber(r.df) },
          { label: 'p', value: formatNumber(r.p) },
        ]}
      />
      <span className={r.p < 0.05 ? 'text-xs font-medium' : 'text-xs text-muted-foreground'}>
        {r.p < 0.05 ? 'reject at α = 0.05' : 'do not reject'}
      </span>
    </div>
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Same summary statistics, two tests"
      caption="Enter each group's size and standard deviation and the observed difference in means. When the smaller group has the larger spread, the pooled test understates the standard error and reports a p-value that is too small."
      controls={
        <>
          <NumberField
            label="difference in means"
            value={values.diff}
            onChange={(v) => set({ diff: v })}
            min={0}
            max={3}
            step={0.05}
          />
          <NumberField
            label="sd, group 1"
            value={values.sd1}
            onChange={(v) => set({ sd1: v })}
            min={0.2}
            max={5}
            step={0.1}
          />
          <NumberField
            label="sd, group 2"
            value={values.sd2}
            onChange={(v) => set({ sd2: v })}
            min={0.2}
            max={5}
            step={0.1}
          />
          <NumberField
            label="n, group 1"
            value={values.n1}
            onChange={(v) => set({ n1: v })}
            min={2}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="n, group 2"
            value={values.n2}
            onChange={(v) => set({ n2: v })}
            min={2}
            max={100}
            step={1}
            integer
          />
        </>
      }
    >
      <div className="space-y-2">
        {row("Pooled (Student's)", pooled)}
        {row("Welch's", welch)}
      </div>
    </FigureFrame>
  )
}
