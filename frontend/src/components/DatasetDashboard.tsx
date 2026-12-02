
import { useEffect, useState } from "react";

interface SignSummary {
    label: string;
    meaning: string;
    count: number;
    target: number;
    progress_percent: number;
    average_detection_rate: number;
}

interface DatasetSummary {
    total_records: number;
    vocabulary_recordings: number;
    unclassified_recordings: number;
    signs: SignSummary[];
}

function DatasetDashboard() {
    const [summary, setSummary] = useState<DatasetSummary | null>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");

    const fetchSummary = async () => {
        try {
            setLoading(true);
            setError("");

            const response = await fetch(
                "http://127.0.0.1:8000/api/dataset/summary"
            );

            if (!response.ok) {
                throw new Error("Could not load dataset summary.");
            }

            const data: DatasetSummary = await response.json();
            setSummary(data);

        } catch (err) {
            setError(
                err instanceof Error ? err.message : "Something went wrong."
            );
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        fetchSummary();
    }, []);

    if (loading) {
        return <p>Loading dataset dashboard...</p>;
    }

    if (error) {
        return (
            <section>
                <p>{error}</p>
                <button onClick={fetchSummary}>Try again</button>
            </section>
        );
    }

    if (!summary) {
        return null;
    }

    return (
        <section style={{
            maxWidth: "900px",
            margin: "30px auto",
            padding: "20px",
            fontFamily: "Arial, sans-serif"
        }}>
            <h2>Dataset Collection Dashboard</h2>

            <div style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
                gap: "15px",
                marginBottom: "30px"
            }}>
                <div>
                    <h3>{summary.total_records}</h3>
                    <p>Total recordings</p>
                </div>

                <div>
                    <h3>{summary.vocabulary_recordings}/50</h3>
                    <p>Vocabulary recordings</p>
                </div>

                <div>
                    <h3>{summary.unclassified_recordings}</h3>
                    <p>Unclassified recordings</p>
                </div>
            </div>

            <h3>Vocabulary Progress</h3>

            {summary.signs.map((sign) => (
                <div key={sign.label} style={{ marginBottom: "22px" }}>
                    <div style={{
                        display: "flex",
                        justifyContent: "space-between"
                    }}>
                        <strong>{sign.label}</strong>
                        <span>{sign.count}/{sign.target}</span>
                    </div>

                    <div style={{
                        width: "100%",
                        height: "12px",
                        backgroundColor: "#e5e7eb",
                        borderRadius: "10px",
                        overflow: "hidden",
                        marginTop: "8px"
                    }}>
                        <div style={{
                            width: `${sign.progress_percent}%`,
                            height: "100%",
                            backgroundColor: "#16a34a",
                            transition: "width 0.3s ease"
                        }} />
                    </div>

                    <p style={{ fontSize: "14px", color: "#666" }}>
                        {sign.meaning} · Average detection rate:{" "}
                        {sign.average_detection_rate}%
                    </p>
                </div>
            ))}

            <button
                onClick={fetchSummary}
                style={{
                    padding: "10px 18px",
                    cursor: "pointer",
                    borderRadius: "6px",
                    border: "1px solid #ccc"
                }}
            >
                Refresh Dashboard
            </button>
        </section>
    );
}

export default DatasetDashboard;
