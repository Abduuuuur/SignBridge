
interface Landmark {
    x: number;
    y: number;
    z: number;
}

interface DetectedHand {
    handedness: string;
    landmarks: Landmark[];
    features: number[];
    distances: number[];
    angles: number[];
}

export function buildFrameFeatures(
    hands: DetectedHand[]
): number[] {

    // Sort hands by wrist X-coordinate,
    // just like prepare_temporal_dataset.py
    const sortedHands = [...hands].sort(
        (a, b) => a.landmarks[0].x - b.landmarks[0].x
    );

    const hand1 = new Array(137).fill(0);
    const hand2 = new Array(137).fill(0);

    let hand1Present = 0;
    let hand2Present = 0;

    if (sortedHands.length >= 1) {
        hand1.splice(
            0,
            137,
            ...sortedHands[0].features
        );

        hand1Present = 1;
    }

    if (sortedHands.length >= 2) {
        hand2.splice(
            0,
            137,
            ...sortedHands[1].features
        );

        hand2Present = 1;
    }

    return [
        ...hand1,
        ...hand2,
        hand1Present,
        hand2Present
    ];
}
