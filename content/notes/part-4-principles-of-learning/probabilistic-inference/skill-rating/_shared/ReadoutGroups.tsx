import { Readouts, type ReadoutItem } from 'omai-render/react'

/** Readouts in titled groups: a muted heading over each group's readouts. */
export function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-3">
      {groups.map((g) => (
        <div key={g.title} className="min-w-0">
          <p className="mb-1 text-xs text-muted-foreground">{g.title}</p>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}
