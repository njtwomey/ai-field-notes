import { Dices } from 'lucide-react'
import { useLocation, useNavigate } from 'react-router'
import { Button } from '@/components/ui/button'
import { notes } from '@/lib/content'

/** Written notes only: a stub is a placeholder with nothing to read yet. */
const written = notes.filter((n) => n.status !== 'stub').map((n) => n.slug)

/** A uniform index below `n` from the browser's random source (navigation, not a figure, so no seeded key). */
function randomIndex(n: number): number {
  const word = new Uint32Array(1)
  crypto.getRandomValues(word)
  return Math.floor((word[0] / 2 ** 32) * n)
}

/** Opens a random written note, never the one already open. */
export function RandomNote() {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const current = /^\/n\/([^/]+)/.exec(pathname)?.[1]
  const pool = written.filter((s) => s !== current)
  return (
    <Button
      variant="ghost"
      size="icon"
      disabled={pool.length === 0}
      onClick={() => navigate(`/n/${pool[randomIndex(pool.length)]}`)}
      aria-label="Open a random note"
      title="Open a random note"
    >
      <Dices />
    </Button>
  )
}
