
import { useEffect, useRef } from "react";

interface Landmark {
  x: number;
  y: number;
  z: number;
}

interface DetectedHand {
  handedness: string;
  landmarks: Landmark[];
}

interface HandOverlayProps {
  hands: DetectedHand[];
  width: number;
  height: number;
}

const CONNECTIONS: [number, number][] = [
  // Thumb
  [0, 1], [1, 2], [2, 3], [3, 4],

  // Index finger
  [0, 5], [5, 6], [6, 7], [7, 8],

  // Middle finger
  [5, 9], [9, 10], [10, 11], [11, 12],

  // Ring finger
  [9, 13], [13, 14], [14, 15], [15, 16],

  // Little finger
  [13, 17], [17, 18], [18, 19], [19, 20],

  // Palm
  [0, 17]
];

function HandOverlay({
  hands,
  width,
  height
}: HandOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;

    if (!canvas) return;

    const context = canvas.getContext("2d");

    if (!context) return;

    context.clearRect(0, 0, width, height);

    const colors = ["#00ff88", "#00cfff"];

    hands.forEach((hand, handIndex) => {
      const color = colors[handIndex % colors.length];

      // Convert normalized coordinates to mirrored screen coordinates
      const points = hand.landmarks.map((landmark) => ({
        x: (1 - landmark.x) * width,
        y: landmark.y * height
      }));

      // Draw connections
      context.strokeStyle = color;
      context.lineWidth = 3;
      context.lineCap = "round";

      CONNECTIONS.forEach(([start, end]) => {
        const pointA = points[start];
        const pointB = points[end];

        if (!pointA || !pointB) return;

        context.beginPath();
        context.moveTo(pointA.x, pointA.y);
        context.lineTo(pointB.x, pointB.y);
        context.stroke();
      });

      // Draw landmarks
      points.forEach((point, index) => {
        context.beginPath();
        context.arc(
          point.x,
          point.y,
          index === 0 ? 6 : 4,
          0,
          Math.PI * 2
        );

        context.fillStyle = color;
        context.fill();

        context.strokeStyle = "#ffffff";
        context.lineWidth = 1.5;
        context.stroke();
      });

      // Draw hand label near wrist
      const wrist = points[0];

      if (wrist) {
        context.font = "bold 16px Arial";
        context.fillStyle = color;
        context.fillText(
          hand.handedness,
          Math.max(5, Math.min(wrist.x, width - 80)),
          Math.max(20, wrist.y - 15)
        );
      }
    });
  }, [hands, width, height]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      style={{
        position: "absolute",
        top: 0,
        left: 0,
        width: "100%",
        height: "100%",
        pointerEvents: "none"
      }}
    />
  );
}

export default HandOverlay;
