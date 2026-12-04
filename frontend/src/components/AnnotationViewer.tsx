
interface Landmark {
    x: number;
    y: number;
    z: number;
}

interface AnnotationViewerProps {
    landmarks: Landmark[][];
}

const CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17]
];

function AnnotationViewer({ landmarks }: AnnotationViewerProps) {
    return (
        <div>
            <h4>Hand Landmark Visualization</h4>

            <svg
                viewBox="0 0 640 480"
                width="100%"
                style={{
                    maxWidth: "640px",
                    background: "#151515",
                    borderRadius: "8px"
                }}
            >
                {landmarks.map((hand, handIndex) => (
                    <g key={handIndex}>
                        {CONNECTIONS.map(([start, end], index) => (
                            <line
                                key={index}
                                x1={hand[start].x * 640}
                                y1={hand[start].y * 480}
                                x2={hand[end].x * 640}
                                y2={hand[end].y * 480}
                                stroke="#00d4ff"
                                strokeWidth="3"
                            />
                        ))}

                        {hand.map((point, index) => (
                            <circle
                                key={index}
                                cx={point.x * 640}
                                cy={point.y * 480}
                                r="5"
                                fill="#ffffff"
                            />
                        ))}
                    </g>
                ))}
            </svg>
        </div>
    );
}

export default AnnotationViewer;
