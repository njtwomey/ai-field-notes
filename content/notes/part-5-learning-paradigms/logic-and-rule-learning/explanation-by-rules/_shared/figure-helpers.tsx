import { type ReactNode, useState } from 'react'
import { Readouts, type ReadoutItem } from 'omai-render/react'

/** Readouts in titled groups, drawn under the charts. */
export function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex w-full flex-col gap-3">
      {groups.map((g, k) => (
        <div key={k} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** The last finished result of a job, kept on screen while a new one runs. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** The index of the entry of `values` nearest to `target`. */
export function nearestIndex(values: readonly number[], target: number): number {
  let best = 0
  values.forEach((v, k) => {
    if (Math.abs(v - target) < Math.abs(values[best] - target)) best = k
  })
  return best
}
