
interface Landmark {
    x: number;
    y: number;
    z: number;
}

interface DetectedHand {
    landmarks: Landmark[];
    features: number[];
}

export type MovementState = "idle" | "started" | "recording" | "ended";

export class MovementDetector {
    private previousPosition: Landmark | null = null;
    private previousHandShape: number[] | null = null;
    private movementHistory: number[] = [];
    private isRecording = false;
    private movementStartCount = 0;
    private lastMovementTime = 0;

    private readonly MOVEMENT_THRESHOLD = 0.008;
    private readonly HANDSHAPE_THRESHOLD = 0.12;    
    private readonly HISTORY_SIZE = 5;
    private readonly STOP_DELAY = 400;

    update(hands: DetectedHand[]): MovementState {
        const now = Date.now();

        if (hands.length === 0 || hands[0].landmarks.length === 0) {
            this.previousPosition = null;
            this.previousHandShape = null;
            return this.checkStop(now);
        }

        const wrist = hands[0].landmarks[0];
        const currentHandShape = hands[0].features.slice(126, 137);

let handShapeChange = 0;

if (this.previousHandShape) {
    handShapeChange = Math.sqrt(
        currentHandShape.reduce(
            (sum, value, index) =>
                sum + Math.pow(value - this.previousHandShape![index], 2),
            0
        ) / currentHandShape.length
    );
}

this.previousHandShape = currentHandShape;

        if (!this.previousPosition) {
            this.previousPosition = wrist;
            return this.isRecording ? "recording" : "idle";
        }

        const dx = wrist.x - this.previousPosition.x;
        const dy = wrist.y - this.previousPosition.y;
        const dz = wrist.z - this.previousPosition.z;

        const distance = Math.sqrt(dx * dx + dy * dy + dz * dz);

        this.previousPosition = wrist;
        this.movementHistory.push(distance);

        if (this.movementHistory.length > this.HISTORY_SIZE) {
            this.movementHistory.shift();
        }

        const averageMovement =
            this.movementHistory.reduce((sum, value) => sum + value, 0)
            / this.movementHistory.length;

if (
    averageMovement > this.MOVEMENT_THRESHOLD ||
    handShapeChange > this.HANDSHAPE_THRESHOLD
) {
        this.lastMovementTime = now;

    if (!this.isRecording) {
        this.movementStartCount++;

        if (this.movementStartCount >= 3) {
            this.isRecording = true;
            this.movementStartCount = 0;
            return "started";
        }

        return "idle";
    }

    return "recording";
}

if (!this.isRecording) {
    this.movementStartCount = 0;
}

return this.checkStop(now);
    }

    private checkStop(now: number): MovementState {
        if (
            this.isRecording &&
            now - this.lastMovementTime >= this.STOP_DELAY
        ) {
            this.isRecording = false;
            this.previousPosition = null;
            this.movementHistory = [];
            this.movementStartCount = 0;
            this.previousHandShape = null;

            return "ended";
        }

        return this.isRecording ? "recording" : "idle";
    }

    reset(): void {
    this.previousPosition = null;
    this.movementHistory = [];
    this.isRecording = false;
    this.movementStartCount = 0;
    this.lastMovementTime = 0;
    this.previousHandShape = null;
}
}
