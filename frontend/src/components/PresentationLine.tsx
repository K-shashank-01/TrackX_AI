import { useEffect, useRef } from "react";
import type { Point } from "../services/cleanRoute";

/** Animate along the wall-aware route itself, never diagonally between turns. */
export function PresentationLine({ points }: { points: Point[] }) {
  const line = useRef<SVGPolylineElement>(null);
  const shownLength = useRef(0);
  const routeKey = points.map((point) => `${point.x},${point.y}`).join(" ");
  useEffect(() => {
    const lengths = points.slice(1).map((point, index) => Math.hypot(point.x - points[index].x, point.y - points[index].y));
    const total = lengths.reduce((sum, length) => sum + length, 0);
    const from = Math.min(shownLength.current, total);
    const started = performance.now();
    let frame = 0;
    const animate = (now: number) => {
      const fraction = Math.min((now - started) / 600, 1);
      let remaining = from + (total - from) * fraction;
      shownLength.current = remaining;
      const visible: Point[] = [points[0]];
      for (let i = 0; i < lengths.length; i++) {
        if (remaining >= lengths[i]) { visible.push(points[i + 1]); remaining -= lengths[i]; }
        else {
          const part = lengths[i] ? remaining / lengths[i] : 0;
          visible.push({ x: points[i].x + (points[i + 1].x - points[i].x) * part, y: points[i].y + (points[i + 1].y - points[i].y) * part });
          break;
        }
      }
      line.current?.setAttribute("points", visible.map((point) => `${point.x},${point.y}`).join(" "));
      if (fraction < 1) frame = requestAnimationFrame(animate);
    };
    frame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frame);
  }, [routeKey]);
  return <polyline ref={line} className="presentation-route" points={`${points[0].x},${points[0].y}`} />;
}
